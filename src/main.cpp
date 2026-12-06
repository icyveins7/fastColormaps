#include "linear_avx2.h"
#include "linear_general.h"
#include "lut.h"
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

// Small counts finish in a few microseconds, so each measurement is repeated
// until it covers this window or hits the iteration cap.
constexpr double minimum_window_us = 50'000;
constexpr size_t maximum_iterations = 1'000'000;

/**
 * @brief Average microseconds per call for one pixel count.
 */
struct SizeTiming {
  double lut_div_us;
  double lut_recip_us;
  double gather_us;
  double general_div_us;
  double general_recip_us;
  double general_avx2_us;
  double example_avx2_us;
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
 * typical L1 cache and ends far beyond a last-level cache.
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
    "lutdiv: scalar lookup, 64-bit index division, one pixel at a time.\n"
    "lutrec: scalar lookup, reciprocal index, one pixel at a time.\n"
    "gather: AVX2 gather lookup, reciprocal index.\n"
    "gendiv: scalar general gradient, 64-bit index division.\n"
    "genrec: scalar general gradient, reciprocal index.\n"
    "genavx: AVX2 general gradient. exavx: example-palette AVX2.\n"
    "Timed gradient: R 16 to 240, G 220 to 10, B 80 flat, A 255 to 32.\n"
    "Also checked: grey 30,30,30,255 to 200,200,200,255;\n"
    "swing R 0 to 255, G 255 to 0, B 0 to 255, A 255 to 0.\n"
    "Each pixel reads 4 input bytes and writes 4 output bytes"
    " (Gpix/s * 8 = GB/s).\n");
  std::printf(
    "%10s %14s %14s %14s %14s %14s %14s %14s %14s %14s %14s"
    " %14s %14s %14s %14s %14s %14s\n",
    "pixels",
    "lutdiv_us", "lutdiv_Gpix/s",
    "lutrec_us", "lutrec_Gpix/s",
    "gather_us", "gather_Gpix/s",
    "gendiv_us", "gendiv_Gpix/s",
    "genrec_us", "genrec_Gpix/s",
    "genavx_us", "genavx_Gpix/s",
    "exavx_us", "exavx_Gpix/s",
    "memcpy_us", "memcpy_Gpix/s");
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
    "%10zu %14.2f %14.3f %14.2f %14.3f %14.2f %14.3f %14.2f %14.3f %14.2f %14.3f"
    " %14.2f %14.3f %14.2f %14.3f %14.2f %14.3f\n",
    count,
    timing.lut_div_us, gigapixels_per_second(count, timing.lut_div_us),
    timing.lut_recip_us, gigapixels_per_second(count, timing.lut_recip_us),
    timing.gather_us, gigapixels_per_second(count, timing.gather_us),
    timing.general_div_us, gigapixels_per_second(count, timing.general_div_us),
    timing.general_recip_us, gigapixels_per_second(count, timing.general_recip_us),
    timing.general_avx2_us, gigapixels_per_second(count, timing.general_avx2_us),
    timing.example_avx2_us, gigapixels_per_second(count, timing.example_avx2_us),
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
 * @brief Compare one gradient's lookup, gather, and direct paths to the LUT.
 *
 * @param input Source pixels.
 * @param reference Buffer that receives the scalar LUT result.
 * @param trial Buffer reused by the paths under test.
 * @param count Number of pixels.
 * @param palette Gradient and its name.
 *
 * @return True when every lookup and direct path matches the dividing LUT.
 */
bool verify_gradient(const int32_t* input, uint32_t* reference, uint32_t* trial,
  size_t count, const PaletteCheck& palette) {
  std::array<uint32_t, lut_size> lut{};
  fill_general_linear_lut(lut.data(), palette.gradient);
  apply_lut<lut_size>(input, reference, count, lut.data(),
    lower_level, upper_level);

  apply_lut_scalar_reciprocal<lut_size>(input, trial, count, lut.data(),
    lower_level, upper_level);
  if (std::memcmp(reference, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch(palette.name, count);
  }

  calculate_general_linear_pixels<lut_size>(
    input, trial, count, palette.gradient, lower_level, upper_level);
  if (std::memcmp(reference, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch(palette.name, count);
  }

  calculate_general_linear_pixels_reciprocal<lut_size>(
    input, trial, count, palette.gradient, lower_level, upper_level);
  if (std::memcmp(reference, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch(palette.name, count);
  }

  apply_lut_avx2<lut_size>(input, trial, count, lut.data(),
    lower_level, upper_level);
  if (std::memcmp(reference, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch(palette.name, count);
  }

  calculate_general_linear_pixels_avx2<lut_size>(
    input, trial, count, palette.gradient, lower_level, upper_level);
  if (std::memcmp(reference, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch(palette.name, count);
  }
  return true;
}

/**
 * @brief Time one pixel count and verify every colour path.
 *
 * The timed gradient is palettes[0]. Every palette is checked against its
 * LUT. The example-palette AVX2 path is checked against the example LUT.
 *
 * @param input Source pixels, at least count elements.
 * @param output Working buffer and memcpy destination.
 * @param trial Second colour buffer.
 * @param example_lut Packed example palette.
 * @param count Pixels to read and write.
 * @param palettes Gradients to verify. The first one is timed.
 * @param npalettes Number of gradients.
 * @param timing Receives average times in microseconds.
 *
 * @return True when every check matches.
 */
bool benchmark_size(const int32_t* input, uint32_t* output, uint32_t* trial,
  const uint32_t* example_lut, size_t count, const PaletteCheck* palettes,
  size_t npalettes, SizeTiming& timing) {
  const size_t bytes = count * sizeof(int32_t);
  const LinearGradient& timed = palettes[0].gradient;
  std::array<uint32_t, lut_size> timed_lut{};
  fill_general_linear_lut(timed_lut.data(), timed);

  timing.lut_div_us = time_average_us([&]() {
    apply_lut_scalar<lut_size>(input, output, count, timed_lut.data(),
      lower_level, upper_level);
  }, count);

  timing.lut_recip_us = time_average_us([&]() {
    apply_lut_scalar_reciprocal<lut_size>(input, trial, count, timed_lut.data(),
      lower_level, upper_level);
  }, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("scalar reciprocal lookup", count);
  }

  timing.gather_us = time_average_us([&]() {
    apply_lut_avx2<lut_size>(input, trial, count, timed_lut.data(),
      lower_level, upper_level);
  }, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("gather", count);
  }

  timing.general_div_us = time_average_us([&]() {
    calculate_general_linear_pixels<lut_size>(
      input, trial, count, timed, lower_level, upper_level);
  }, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("general scalar division", count);
  }

  timing.general_recip_us = time_average_us([&]() {
    calculate_general_linear_pixels_reciprocal<lut_size>(
      input, trial, count, timed, lower_level, upper_level);
  }, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("general scalar reciprocal", count);
  }

  timing.general_avx2_us = time_average_us([&]() {
    calculate_general_linear_pixels_avx2<lut_size>(
      input, trial, count, timed, lower_level, upper_level);
  }, count);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("general avx2", count);
  }

  for (size_t p = 1; p < npalettes; ++p) {
    if (!verify_gradient(input, output, trial, count, palettes[p])) {
      return false;
    }
  }

  timing.example_avx2_us = time_average_us([&]() {
    calculate_example_linear_pixels_avx2<lut_size>(
      input, trial, count, lower_level, upper_level);
  }, count);
  apply_lut<lut_size>(input, output, count, example_lut,
    lower_level, upper_level);
  if (std::memcmp(output, trial, count * sizeof(uint32_t)) != 0) {
    return report_mismatch("example avx2", count);
  }

  timing.memcpy_us = time_average_us([&]() {
    std::memcpy(output, input, bytes);
  }, count);
  if (std::memcmp(output, input, bytes) != 0) {
    return report_mismatch("memcpy", count);
  }
  return true;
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

/**
 * @brief Allocate buffers, fill inputs, and time each requested pixel count.
 *
 * Input values are generated once, up to the largest count, with a fixed
 * seed. Smaller counts use a prefix of that buffer. The timed gradient is
 * the mixed one. Grey and full-swing gradients are checked at every size.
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
  constexpr size_t npalettes = sizeof(palettes) / sizeof(palettes[0]);

  size_t max_count = 0;
  for (size_t i = 0; i < ncounts; ++i) {
    max_count = std::max(max_count, counts[i]);
  }

  std::vector<int32_t> input(max_count);
  std::vector<uint32_t> output(max_count);
  std::vector<uint32_t> trial(max_count);
  std::array<uint32_t, lut_size> example_lut{};
  make_example_linear_lut<lut_size>(example_lut.data());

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
  for (size_t count : tail_counts) {
    for (size_t p = 0; p < npalettes; ++p) {
      if (!verify_gradient(tail_input, tail_reference, tail_trial, count,
          palettes[p])) {
        return 1;
      }
    }
  }

  print_sweep_header();
  for (size_t i = 0; i < ncounts; ++i) {
    SizeTiming timing{};
    if (!benchmark_size(input.data(), output.data(), trial.data(),
        example_lut.data(), counts[i], palettes, npalettes, timing)) {
      return 1;
    }
    print_size_row(counts[i], timing);
  }

  std::printf("general formula verified\n");
  std::printf("mixed palette verified\n");
  std::printf("grey palette verified\n");
  std::printf("swing palette verified\n");
  std::printf("example avx2 colours verified\n");
  std::printf("memcpy verified\n");
  return 0;
}

}

/**
 * @brief Run the pixel-count sweep, or one requested count.
 *
 * With no argument, times dividing and reciprocal scalar lookups, an AVX2
 * gather, dividing and reciprocal scalar gradients, general AVX2, the
 * example-palette AVX2 path, and memcpy from a few thousand pixels up to
 * tens of millions. With one argument, times that pixel count only. Each
 * colour path is checked against the LUT for a mixed gradient, a grey
 * gradient, and a full-swing gradient.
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
