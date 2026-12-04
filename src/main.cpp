#include "linear_avx2.h"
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
  double lut_us;
  double direct_us;
  double recip_us;
  double avx2_us;
  double memcpy_us;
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
    "recip: scalar loop, level-span division replaced by a reciprocal multiply.\n"
#if defined(__AVX2__)
    "avx2: explicit AVX2 direct colours, 8 pixels at a time.\n"
#else
    "avx2: scalar fallback, AVX2 was not enabled at compile time.\n"
#endif
    "Each pixel reads 4 input bytes and writes 4 output bytes"
    " (Gpix/s * 8 = GB/s).\n");
  std::printf("%10s %14s %14s %14s %14s %14s %14s %14s %14s %14s %14s\n",
    "pixels",
    "lut_us", "lut_Gpix/s",
    "direct_us", "direct_Gpix/s",
    "recip_us", "recip_Gpix/s",
    "avx2_us", "avx2_Gpix/s",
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
    "%10zu %14.2f %14.3f %14.2f %14.3f %14.2f %14.3f %14.2f %14.3f %14.2f %14.3f\n",
    count,
    timing.lut_us, gigapixels_per_second(count, timing.lut_us),
    timing.direct_us, gigapixels_per_second(count, timing.direct_us),
    timing.recip_us, gigapixels_per_second(count, timing.recip_us),
    timing.avx2_us, gigapixels_per_second(count, timing.avx2_us),
    timing.memcpy_us, gigapixels_per_second(count, timing.memcpy_us));
  std::fflush(stdout);
}

/**
 * @brief Time one pixel count and verify the colour and copy results.
 *
 * Lookup, direct calculation, the scalar reciprocal, explicit AVX2, and
 * memcpy are timed. Direct colours must match the lookup table. Reciprocal
 * and AVX2 colours must match the direct result. The copy must match the
 * source bytes.
 *
 * @param input Source pixels, at least count elements.
 * @param output Buffer for lookup colours and the memcpy destination.
 * @param direct_output Buffer for directly calculated colours.
 * @param lut Packed example palette.
 * @param count Pixels to read and write.
 * @param timing Receives average times in microseconds.
 *
 * @return True when every colour path matches and the copy matches.
 */
bool benchmark_size(const int32_t* input, uint32_t* output,
  uint32_t* direct_output, const uint32_t* lut, size_t count,
  SizeTiming& timing) {
  const size_t bytes = count * sizeof(int32_t);

  timing.lut_us = time_average_us([&]() {
    apply_lut<lut_size>(input, output, count, lut, lower_level, upper_level);
  }, count);

  timing.direct_us = time_average_us([&]() {
    calculate_example_linear_pixels<lut_size>(
      input, direct_output, count, lower_level, upper_level);
  }, count);

  if (std::memcmp(output, direct_output, count * sizeof(uint32_t)) != 0) {
    std::fflush(stdout);
    std::cerr << "direct colour verification failed at " << count
      << " pixels\n";
    return false;
  }

  timing.recip_us = time_average_us([&]() {
    calculate_example_linear_pixels_reciprocal<lut_size>(
      input, output, count, lower_level, upper_level);
  }, count);
  if (std::memcmp(output, direct_output, count * sizeof(uint32_t)) != 0) {
    std::fflush(stdout);
    std::cerr << "reciprocal colour verification failed at " << count
      << " pixels\n";
    return false;
  }

  timing.avx2_us = time_average_us([&]() {
    calculate_example_linear_pixels_avx2<lut_size>(
      input, output, count, lower_level, upper_level);
  }, count);
  if (std::memcmp(output, direct_output, count * sizeof(uint32_t)) != 0) {
    std::fflush(stdout);
    std::cerr << "avx2 colour verification failed at " << count
      << " pixels\n";
    return false;
  }

  timing.memcpy_us = time_average_us([&]() {
    std::memcpy(output, input, bytes);
  }, count);

  if (std::memcmp(output, input, bytes) != 0) {
    std::fflush(stdout);
    std::cerr << "memcpy verification failed at " << count << " pixels\n";
    return false;
  }
  return true;
}

/**
 * @brief Allocate buffers, fill inputs, and time each requested pixel count.
 *
 * Input values are generated once, up to the largest count, with a fixed
 * seed. Smaller counts use a prefix of that buffer.
 *
 * @param counts Pixel counts to measure, in the order to print.
 * @param ncounts Number of entries in counts.
 *
 * @return Zero when every count verifies, nonzero otherwise.
 */
int run_sweep(const size_t* counts, size_t ncounts) {
  size_t max_count = 0;
  for (size_t i = 0; i < ncounts; ++i) {
    max_count = std::max(max_count, counts[i]);
  }

  std::vector<int32_t> input(max_count);
  std::vector<uint32_t> output(max_count);
  std::vector<uint32_t> direct_output(max_count);
  std::array<uint32_t, lut_size> lut;
  make_example_linear_lut<lut_size>(lut.data());

  std::mt19937 rng(42);
  std::uniform_int_distribution<int32_t> distribution(
    std::numeric_limits<int32_t>::min(),
    std::numeric_limits<int32_t>::max());
  for (auto& value : input) {
    value = distribution(rng);
  }

  print_sweep_header();
  for (size_t i = 0; i < ncounts; ++i) {
    SizeTiming timing{};
    if (!benchmark_size(input.data(), output.data(), direct_output.data(),
        lut.data(), counts[i], timing)) {
      return 1;
    }
    print_size_row(counts[i], timing);
  }

  std::printf("direct colours verified\n");
  std::printf("reciprocal colours verified\n");
  std::printf("avx2 colours verified\n");
  std::printf("memcpy verified\n");
  return 0;
}

}

/**
 * @brief Run the pixel-count sweep, or one requested count.
 *
 * With no argument, times lookup, direct calculation, the scalar reciprocal,
 * explicit AVX2, and memcpy from a few thousand pixels up to tens of
 * millions. With one argument, times that pixel count only. Direct colours
 * are checked against the lookup table, and the reciprocal and AVX2 colours
 * are checked against the direct result.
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
