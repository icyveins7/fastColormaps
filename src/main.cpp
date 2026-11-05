#include "lut.h"
#include "timer.h"

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

/**
 * @brief Run and verify the LUT, direct-colour, and memcpy benchmarks.
 *
 * @param argc Number of command-line arguments.
 * @param argv Command-line arguments; argv[1] is the pixel count.
 *
 * @return Zero on success, nonzero for invalid input or failed verification.
 */
int main(int argc, char* argv[]) {
  size_t count = 0;
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <number_of_pixels>\n";
    return 1;
  }

  const std::string_view argument(argv[1]);
  const auto [end, error] =
    std::from_chars(argument.data(), argument.data() + argument.size(), count);
  if (error != std::errc{} || end != argument.data() + argument.size() || count == 0) {
    std::cerr << "Usage: " << argv[0] << " <number_of_pixels>\n";
    return 1;
  }

  // Prepare buffers and the example palette.
  std::vector<int32_t> input(count);
  std::vector<uint32_t> output(count);
  std::vector<uint32_t> direct_output(count);
  constexpr size_t lut_size = 256;
  std::array<uint32_t, lut_size> lut;
  make_example_linear_lut<lut_size>(lut.data());

  // Generate input outside the timed sections.
  std::mt19937 rng(42);
  std::uniform_int_distribution<int32_t> distribution(
    std::numeric_limits<int32_t>::min(),
    std::numeric_limits<int32_t>::max());
  for (auto& value : input) {
    value = distribution(rng);
  }

  std::cout << "pixels: " << count << '\n';
  HighResolutionTimer<std::chrono::seconds> timer;
  constexpr int32_t lower_level = -1'000'000'000;
  constexpr int32_t upper_level = 1'000'000'000;
  const size_t bytes = count * sizeof(input[0]);
  constexpr std::array<const char*, 3> run_labels{"run 1", "run 2", "run 3"};

  // Time three consecutive LUT passes.
  std::cout << "LUT:\n";
  timer.start("start", true);
  for (const char* label : run_labels) {
    apply_lut<lut_size>(input.data(), output.data(), count, lut.data(),
      lower_level, upper_level);
    timer.event(label, true);
  }
  timer.report();

  // Time direct calculation and verify it matches the LUT.
  std::cout << "direct:\n";
  timer.start("start", true);
  for (const char* label : run_labels) {
    calculate_example_linear_pixels<lut_size>(
      input.data(), direct_output.data(), count, lower_level, upper_level);
    timer.event(label, true);
  }
  timer.report();
  if (output != direct_output) {
    std::cerr << "direct colour verification failed\n";
    return 1;
  }
  std::cout << "direct colours verified\n";

  uint64_t checksum = 0;
  for (const auto pixel : output) {
    checksum += pixel;
  }
  std::cout << "checksum: " << checksum << '\n';

  // Time three consecutive copies as a memory-throughput reference.
  std::cout << "memcpy:\n";
  timer.start("start", true);
  for (const char* label : run_labels) {
    std::memcpy(output.data(), input.data(), bytes);
    timer.event(label, true);
  }
  timer.report();
  if (std::memcmp(output.data(), input.data(), bytes) != 0) {
    std::cerr << "memcpy verification failed\n";
    return 1;
  }
  std::cout << "memcpy verified\n";
}
