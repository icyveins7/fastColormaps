#include "pipeline.h"
#include "timer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

namespace {

constexpr size_t lut_size = 256;
constexpr int32_t lower_level = -1'000'000'000;
constexpr int32_t upper_level = 1'000'000'000;

constexpr double minimum_window_us = 50'000;
constexpr size_t maximum_iterations = 1'000'000;

/**
 * @brief Average microseconds per call for one pixel count.
 */
struct SizeTiming {
  double div_lut_us;
  double recip_lut_us;
  double div_gen_us;
  double recip_gen_us;
  double recip_gather_us;
  double recip_avx_gen_us;
  double avx_lut_us;
  double avx_gen_scalar_us;
  double gather_us;
  double avx_gen_us;
  double avx_example_us;
  double memcpy_us;
};

/**
 * @brief One runtime gradient checked against its LUT.
 */
struct PaletteCheck {
  const char* name;
  LinearGradient gradient;
};

/**
 * @brief Pixel counts for the default sweep.
 *
 * The counts grow by four, from a few thousand pixels to tens of millions.
 * At 8 bytes of input plus output per pixel, the range starts inside a
 * typical L1 cache and ends far beyond the last-level cache.
 *
 * @return Pixel counts in ascending order.
 */
constexpr std::array<size_t, 8> sweep_pixel_counts() {
  return {
    4'096,
    16'384,
    65'536,
    262'144,
    1'048'576,
    4'194'304,
    16'777'216,
    67'108'864
  };
}

/**
 * @brief Print the command-line usage.
 *
 * @param program Program name from argv[0].
 */
void print_usage(const char* program) {
  std::cerr << "Usage: " << program << " [number_of_pixels]\n"
    << "  With no argument, sweep pixel counts from a few thousand\n"
    << "  to tens of millions.\n"
    << "  With a pixel count, time that size only.\n";
}

/**
 * @brief Parse a positive pixel count from one command-line argument.
 *
 * @param text Argument text.
 * @param count Receives the parsed count when parsing succeeds.
 *
 * @return True when text is a positive integer with no extra characters.
 */
bool parse_pixel_count(std::string_view text, size_t& count) {
  count = 0;
  const auto [end, error] =
    std::from_chars(text.data(), text.data() + text.size(), count);
  return error == std::errc{} && end == text.data() + text.size() && count > 0;
}

/**
 * @brief Convert an average call time to gigapixels per second.
 *
 * @param count Pixels processed by one call.
 * @param average_us Average time per call in microseconds.
 *
 * @return Throughput in billions of pixels per second. Zero when the time is not positive.
 */
double gigapixels_per_second(size_t count, double average_us) {
  if (average_us <= 0) {
    return 0;
  }
  const double seconds = average_us * 1e-6;
  return static_cast<double>(count) / seconds / 1e9;
}

/**
 * @brief Measure the total time of repeated kernel calls.
 *
 * @tparam Tkernel Callable invoked with no arguments.
 *
 * @param kernel Work to measure.
 * @param iterations Number of timed calls. Must be at least 1.
 *
 * @return Total elapsed time in microseconds.
 */
template <typename Tkernel>
double time_total_us(Tkernel&& kernel, size_t iterations) {
  HighResolutionTimer<std::chrono::microseconds> timer;
  timer.start("start", true);
  for (size_t i = 0; i < iterations; ++i) {
    kernel();
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
  timer.event("end", true);
  return timer.elapsed();
}

/**
 * @brief Time a kernel over a window long enough for small pixel counts.
 *
 * A short first measurement picks how many calls are needed to cover about
 * 50 milliseconds. One untimed call runs first so page faults and the
 * instruction cache sit outside the measurement. A compiler fence between
 * calls keeps every iteration.
 *
 * @tparam Tkernel Callable invoked with no arguments.
 *
 * @param kernel Work to measure.
 * @param count Pixels per call, used to choose the first iteration count.
 *
 * @return Average time per call in microseconds.
 */
template <typename Tkernel>
double time_average_us(Tkernel&& kernel, size_t count) {
  kernel();

  size_t iterations = std::max<size_t>(1, 2'000'000 / std::max<size_t>(count, 1));
  if (iterations > maximum_iterations) {
    iterations = maximum_iterations;
  }

  double total_us = 0;
  while (true) {
    total_us = time_total_us(kernel, iterations);
    if (total_us >= minimum_window_us || iterations >= maximum_iterations) {
      break;
    }
    if (total_us <= 0) {
      iterations = std::min(maximum_iterations, iterations * 2);
      continue;
    }

    double scaled =
      static_cast<double>(iterations) * (minimum_window_us / total_us);
    const double doubled = static_cast<double>(iterations) * 2;
    if (scaled < doubled) {
      scaled = doubled;
    }
    if (scaled > static_cast<double>(maximum_iterations)) {
      scaled = static_cast<double>(maximum_iterations);
    }
    const size_t next = static_cast<size_t>(scaled);
    if (next == iterations) {
      break;
    }
    iterations = next;
  }

  return total_us / static_cast<double>(iterations);
}

/**
 * @brief Print the column headings for the sweep table.
 */
void print_sweep_header() {
  std::printf(
    "Average time per call (us) and throughput (Gpix/s).\n"
    "divlut/reclut: scalar index (divide or reciprocal) into a scalar LUT.\n"
    "divgen/recgen: those indexes into the scalar general gradient.\n"
    "recgat/recvgn: reciprocal scalar index into AVX2 gather or AVX2 general.\n"
    "vidxlt/vidxgn: AVX2 index into scalar LUT or scalar general.\n"
    "gather/genavx/exavx: AVX2 index into gather, general, or example colour.\n"
    "Timed gradient: R 16 to 240, G 220 to 10, B 80 flat, A 255 to 32.\n"
    "Also checked: grey 30,30,30,255 to 200,200,200,255;\n"
    "swing R 0 to 255, G 255 to 0, B 0 to 255, A 255 to 0; example palette.\n"
    "Each pixel reads 4 input bytes and writes 4 output bytes"
    " (Gpix/s * 8 = GB/s).\n");
  std::printf(
    "%8s %12s %12s %12s %12s %12s %12s %12s %12s %12s %12s %12s %12s"
    " %12s %12s %12s %12s %12s %12s %12s %12s %12s %12s %12s %12s\n",
    "pixels",
    "divlut_us", "divlut_Gp/s",
    "reclut_us", "reclut_Gp/s",
    "divgen_us", "divgen_Gp/s",
    "recgen_us", "recgen_Gp/s",
    "recgat_us", "recgat_Gp/s",
    "recvgn_us", "recvgn_Gp/s",
    "vidxlt_us", "vidxlt_Gp/s",
    "vidxgn_us", "vidxgn_Gp/s",
    "gather_us", "gather_Gp/s",
    "genavx_us", "genavx_Gp/s",
    "exavx_us", "exavx_Gp/s",
    "memcpy_us", "memcpy_Gp/s");
  std::fflush(stdout);
}

/**
 * @brief Print one sweep row.
 *
 * @param count Pixel count for this row.
 * @param timing Average times in microseconds.
 */
void print_size_row(size_t count, const SizeTiming& timing) {
  std::printf(
    "%8zu %12.2f %12.3f %12.2f %12.3f %12.2f %12.3f %12.2f %12.3f %12.2f %12.3f"
    " %12.2f %12.3f %12.2f %12.3f %12.2f %12.3f %12.2f %12.3f %12.2f %12.3f"
    " %12.2f %12.3f %12.2f %12.3f\n",
    count,
    timing.div_lut_us, gigapixels_per_second(count, timing.div_lut_us),
    timing.recip_lut_us, gigapixels_per_second(count, timing.recip_lut_us),
    timing.div_gen_us, gigapixels_per_second(count, timing.div_gen_us),
    timing.recip_gen_us, gigapixels_per_second(count, timing.recip_gen_us),
    timing.recip_gather_us, gigapixels_per_second(count, timing.recip_gather_us),
    timing.recip_avx_gen_us, gigapixels_per_second(count, timing.recip_avx_gen_us),
    timing.avx_lut_us, gigapixels_per_second(count, timing.avx_lut_us),
    timing.avx_gen_scalar_us, gigapixels_per_second(count, timing.avx_gen_scalar_us),
    timing.gather_us, gigapixels_per_second(count, timing.gather_us),
    timing.avx_gen_us, gigapixels_per_second(count, timing.avx_gen_us),
    timing.avx_example_us, gigapixels_per_second(count, timing.avx_example_us),
    timing.memcpy_us, gigapixels_per_second(count, timing.memcpy_us));
  std::fflush(stdout);
}

/**
 * @brief Report a colour mismatch.
 *
 * @param what Path and palette that failed.
 * @param count Pixel count that failed.
 *
 * @return False.
 */
bool report_mismatch(const char* what, size_t count) {
  std::fflush(stdout);
  std::cerr << what << " verification failed at " << count << " pixels\n";
  return false;
}

/**
 * @brief Run one pipeline and compare it with the reference colours.
 *
 * @tparam Tindex Index stage type.
 * @tparam Tcolour Colour stage type.
 *
 * @param index_stage Index stage.
 * @param colour_stage Colour stage.
 * @param input Source pixels.
 * @param reference Scalar dividing-LUT colours.
 * @param trial Buffer for this combination.
 * @param count Number of pixels.
 * @param what Name printed if the colours differ.
 *
 * @return True when the combination matches the reference.
 */
template <typename Tindex, typename Tcolour>
bool check_pipeline(const Tindex& index_stage, const Tcolour& colour_stage,
  const int32_t* input, const uint32_t* reference, uint32_t* trial, size_t count,
  const char* what) {
  pipeline<Tindex, Tcolour>{index_stage, colour_stage}(
    input, trial, count, lower_level, upper_level);
  if (std::memcmp(reference, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch(what, count);
  }
  return true;
}

/**
 * @brief Time one pipeline.
 *
 * @tparam Tindex Index stage type.
 * @tparam Tcolour Colour stage type.
 *
 * @param index_stage Index stage.
 * @param colour_stage Colour stage.
 * @param input Source pixels.
 * @param output Destination colours.
 * @param count Number of pixels.
 *
 * @return Average microseconds per call.
 */
template <typename Tindex, typename Tcolour>
double time_pipeline(const Tindex& index_stage, const Tcolour& colour_stage,
  const int32_t* input, uint32_t* output, size_t count) {
  return time_average_us([&]() {
    pipeline<Tindex, Tcolour>{index_stage, colour_stage}(
      input, output, count, lower_level, upper_level);
  }, count);
}

/**
 * @brief Hide a byte from constant folding.
 *
 * @param value Byte to return.
 *
 * @return The same byte, loaded through volatile storage.
 */
uint8_t runtime_byte(uint8_t value) {
  volatile uint8_t hidden = value;
  return hidden;
}

/**
 * @brief Build a gradient whose channel bytes are runtime values.
 *
 * @param r0 Red at index 0.
 * @param g0 Green at index 0.
 * @param b0 Blue at index 0.
 * @param a0 Alpha at index 0.
 * @param r1 Red at index 255.
 * @param g1 Green at index 255.
 * @param b1 Blue at index 255.
 * @param a1 Alpha at index 255.
 *
 * @return Gradient with runtime slopes and intercepts.
 */
LinearGradient runtime_gradient(uint8_t r0, uint8_t g0, uint8_t b0, uint8_t a0,
  uint8_t r1, uint8_t g1, uint8_t b1, uint8_t a1) {
  const Rgba8 start{
    runtime_byte(r0), runtime_byte(g0), runtime_byte(b0), runtime_byte(a0)};
  const Rgba8 end{
    runtime_byte(r1), runtime_byte(g1), runtime_byte(b1), runtime_byte(a1)};
  return make_linear_gradient(start, end);
}

using DivIndex = DividingScalarIndex<lut_size>;
using RecipIndex = ReciprocalScalarIndex<lut_size>;
#if defined(__AVX2__)
using SimdIndex = Avx2Index<lut_size>;
#endif

/**
 * @brief Check every index stage against LUT and direct colours for one palette.
 *
 * The reference is the dividing scalar index followed by the scalar LUT.
 *
 * @param input Source pixels.
 * @param reference Buffer for the reference colours.
 * @param trial Scratch buffer.
 * @param count Number of pixels.
 * @param name Palette name used in failure messages.
 * @param lut Packed colours for this palette.
 * @param general Runtime gradient. Ignored when general_direct is false.
 * @param general_direct When true, direct stages use the general gradient.
 *
 * @return True when every combination matches the reference.
 */
bool verify_palette(const int32_t* input, uint32_t* reference, uint32_t* trial,
  size_t count, const char* name, const uint32_t* lut,
  const LinearGradient& general, bool general_direct) {
  const DivIndex div_index{};
  const RecipIndex recip_index{};
  const ScalarLutColour scalar_lut{lut};
  pipeline<DivIndex, ScalarLutColour>{div_index, scalar_lut}(
    input, reference, count, lower_level, upper_level);

  if (!check_pipeline(recip_index, scalar_lut, input, reference, trial, count,
      name)) {
    return false;
  }
#if defined(__AVX2__)
  const SimdIndex simd_index{};
  const Avx2GatherColour gather{lut};
  if (!check_pipeline(div_index, gather, input, reference, trial, count, name)
      || !check_pipeline(recip_index, gather, input, reference, trial, count, name)
      || !check_pipeline(simd_index, scalar_lut, input, reference, trial, count, name)
      || !check_pipeline(simd_index, gather, input, reference, trial, count, name)) {
    return false;
  }
#endif
  if (general_direct) {
    const ScalarGeneralColour scalar_general{general};
    if (!check_pipeline(div_index, scalar_general, input, reference, trial, count, name)
        || !check_pipeline(recip_index, scalar_general, input, reference, trial, count,
          name)) {
      return false;
    }
#if defined(__AVX2__)
    const Avx2GeneralColour avx_general{general};
    if (!check_pipeline(div_index, avx_general, input, reference, trial, count, name)
        || !check_pipeline(recip_index, avx_general, input, reference, trial, count, name)
        || !check_pipeline(simd_index, scalar_general, input, reference, trial, count, name)
        || !check_pipeline(simd_index, avx_general, input, reference, trial, count, name)) {
      return false;
    }
#endif
  } else {
    const ScalarExampleColour scalar_example{};
    if (!check_pipeline(div_index, scalar_example, input, reference, trial, count, name)
        || !check_pipeline(recip_index, scalar_example, input, reference, trial, count,
          name)) {
      return false;
    }
#if defined(__AVX2__)
    const Avx2ExampleColour avx_example{};
    if (!check_pipeline(div_index, avx_example, input, reference, trial, count, name)
        || !check_pipeline(recip_index, avx_example, input, reference, trial, count, name)
        || !check_pipeline(simd_index, scalar_example, input, reference, trial, count, name)
        || !check_pipeline(simd_index, avx_example, input, reference, trial, count, name)) {
      return false;
    }
#endif
  }
  return true;
}

/**
 * @brief Time the pure and crossed pipelines for one pixel count.
 *
 * @param input Source pixels.
 * @param output Reference and memcpy buffer.
 * @param trial Scratch buffer.
 * @param count Number of pixels.
 * @param timed Timed general gradient.
 * @param timed_lut LUT filled from the timed gradient.
 * @param example_lut Example palette LUT.
 * @param timing Receives average times in microseconds.
 *
 * @return True when the timed colours match the reference.
 */
bool benchmark_size(const int32_t* input, uint32_t* output, uint32_t* trial,
  size_t count, const LinearGradient& timed, const uint32_t* timed_lut,
  const uint32_t* example_lut, SizeTiming& timing) {
  const DivIndex div_index{};
  const RecipIndex recip_index{};
  const ScalarLutColour scalar_lut{timed_lut};
  const ScalarGeneralColour scalar_general{timed};
#if defined(__AVX2__)
  const SimdIndex simd_index{};
  const Avx2GatherColour gather{timed_lut};
  const Avx2GeneralColour avx_general{timed};
  const Avx2ExampleColour avx_example{};
  const ScalarLutColour example_scalar_lut{example_lut};
#endif

  timing.div_lut_us = time_pipeline(div_index, scalar_lut, input, output, count);

  timing.recip_lut_us = time_pipeline(recip_index, scalar_lut, input, trial, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("reciprocal scalar lut", count);
  }

  timing.div_gen_us = time_pipeline(div_index, scalar_general, input, trial, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("dividing scalar general", count);
  }

  timing.recip_gen_us = time_pipeline(recip_index, scalar_general, input, trial, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("reciprocal scalar general", count);
  }

#if defined(__AVX2__)
  timing.recip_gather_us = time_pipeline(recip_index, gather, input, trial, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("reciprocal index gather", count);
  }

  timing.recip_avx_gen_us = time_pipeline(recip_index, avx_general, input, trial, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("reciprocal index avx general", count);
  }

  timing.avx_lut_us = time_pipeline(simd_index, scalar_lut, input, trial, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("avx index scalar lut", count);
  }

  timing.avx_gen_scalar_us = time_pipeline(
    simd_index, scalar_general, input, trial, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("avx index scalar general", count);
  }

  timing.gather_us = time_pipeline(simd_index, gather, input, trial, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("avx gather", count);
  }

  timing.avx_gen_us = time_pipeline(simd_index, avx_general, input, trial, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("avx general", count);
  }

  timing.avx_example_us = time_pipeline(simd_index, avx_example, input, trial, count);
  if (!check_pipeline(div_index, example_scalar_lut, input, trial, output, count,
      "example avx2")) {
    return false;
  }
#else
  (void)example_lut;
  timing.recip_gather_us = 0;
  timing.recip_avx_gen_us = 0;
  timing.avx_lut_us = 0;
  timing.avx_gen_scalar_us = 0;
  timing.gather_us = 0;
  timing.avx_gen_us = 0;
  timing.avx_example_us = 0;
#endif

  const size_t bytes = count * sizeof(int32_t);
  timing.memcpy_us = time_average_us([&]() {
    std::memcpy(output, input, bytes);
  }, count);
  if (std::memcmp(output, input, bytes) != 0) {
    return report_mismatch("memcpy", count);
  }
  return true;
}

/**
 * @brief Allocate buffers, fill inputs, and time each requested pixel count.
 *
 * @param counts Pixel counts to measure, in the order to print.
 * @param ncounts Number of entries in counts.
 *
 * @return Zero when every count verifies, nonzero otherwise.
 */
int run_sweep(const size_t* counts, size_t ncounts) {
  if (!general_linear_formula_holds()) {
    std::cerr << "general gradient formula verification failed\n";
    return 1;
  }

  const PaletteCheck palettes[] = {
    {"mixed", runtime_gradient(16, 220, 80, 255, 240, 10, 80, 32)},
    {"grey", runtime_gradient(30, 30, 30, 255, 200, 200, 200, 255)},
    {"swing", runtime_gradient(0, 255, 0, 255, 255, 0, 255, 0)}
  };

  size_t max_count = 0;
  for (size_t i = 0; i < ncounts; ++i) {
    max_count = std::max(max_count, counts[i]);
  }

  std::vector<int32_t> input(max_count);
  std::vector<uint32_t> output(max_count);
  std::vector<uint32_t> trial(max_count);
  std::array<uint32_t, lut_size> example_lut{};
  fill_example_linear_lut<lut_size>(example_lut.data());
  std::array<uint32_t, lut_size> timed_lut{};
  fill_general_linear_lut(timed_lut.data(), palettes[0].gradient);

  std::mt19937 rng(42);
  std::uniform_int_distribution<int32_t> distribution(
    std::numeric_limits<int32_t>::min(),
    std::numeric_limits<int32_t>::max());
  for (auto& value : input) {
    value = distribution(rng);
  }

  int32_t tail_input[32];
  tail_input[0] = std::numeric_limits<int32_t>::min();
  tail_input[1] = lower_level;
  tail_input[2] = lower_level + 1;
  tail_input[3] = 0;
  tail_input[4] = upper_level - 1;
  tail_input[5] = upper_level;
  tail_input[6] = std::numeric_limits<int32_t>::max();
  for (size_t i = 7; i < 32; ++i) {
    tail_input[i] = static_cast<int32_t>(i * 1000003);
  }
  uint32_t tail_reference[32];
  uint32_t tail_trial[32];
  const size_t tail_counts[] = {1, 7, 8, 9, 17, 31};
  std::array<uint32_t, lut_size> palette_lut{};
  for (size_t count : tail_counts) {
    for (const PaletteCheck& palette : palettes) {
      fill_general_linear_lut(palette_lut.data(), palette.gradient);
      if (!verify_palette(tail_input, tail_reference, tail_trial, count,
          palette.name, palette_lut.data(), palette.gradient, true)) {
        return 1;
      }
    }
    if (!verify_palette(tail_input, tail_reference, tail_trial, count,
        "example", example_lut.data(), palettes[0].gradient, false)) {
      return 1;
    }
  }

  print_sweep_header();
  for (size_t i = 0; i < ncounts; ++i) {
    SizeTiming timing{};
    if (!benchmark_size(input.data(), output.data(), trial.data(), counts[i],
        palettes[0].gradient, timed_lut.data(), example_lut.data(), timing)) {
      return 1;
    }
    for (size_t p = 1; p < 3; ++p) {
      fill_general_linear_lut(palette_lut.data(), palettes[p].gradient);
      if (!verify_palette(input.data(), output.data(), trial.data(), counts[i],
          palettes[p].name, palette_lut.data(), palettes[p].gradient, true)) {
        return 1;
      }
    }
    if (!verify_palette(input.data(), output.data(), trial.data(), counts[i],
        "example", example_lut.data(), palettes[0].gradient, false)) {
      return 1;
    }
    print_size_row(counts[i], timing);
  }

  std::printf("general formula verified\n");
  std::printf("mixed palette verified\n");
  std::printf("grey palette verified\n");
  std::printf("swing palette verified\n");
  std::printf("example palette verified\n");
  std::printf("memcpy verified\n");
  return 0;
}

}

/**
 * @brief Run the staged index and colour sweep, or one requested count.
 *
 * With no argument, times every index stage into every colour stage from a
 * few thousand pixels up to tens of millions, plus memcpy. With one argument,
 * times that pixel count only. Every combination is checked against the
 * scalar dividing LUT for the mixed, grey, swing, and example palettes.
 *
 * @param argc Number of command-line arguments.
 * @param argv Command-line arguments. argv[1], when present, is the pixel count.
 *
 * @return Zero on success, nonzero for invalid input or failed verification.
 */
int main(int argc, char* argv[]) {
  const std::array<size_t, 8> defaults = sweep_pixel_counts();
  const size_t* counts = defaults.data();
  size_t ncounts = defaults.size();
  size_t single_count = 0;

  if (argc == 2) {
    if (!parse_pixel_count(argv[1], single_count)) {
      print_usage(argv[0]);
      return 1;
    }
    counts = &single_count;
    ncounts = 1;
  } else if (argc != 1) {
    print_usage(argv[0]);
    return 1;
  }

  return run_sweep(counts, ncounts);
}
