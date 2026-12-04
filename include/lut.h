#pragma once

#include <cstddef>
#include <cstdint>

namespace detail {

/**
 * @brief Calculate a packed colour from the example linear palette.
 *
 * @tparam LutSize Number of colours in the palette, at least 2.
 *
 * @param index Position in the palette.
 *
 * @return Packed RGBA colour at the given position.
 */
template <size_t LutSize>
uint32_t example_linear_color(size_t index) {
  static_assert(LutSize >= 2);

  // TODO: 255 * index can overflow for very large LUTs.
  const uint32_t red = static_cast<uint32_t>(255 * index / (LutSize - 1));
  const uint32_t green = 255 - red;
  const uint32_t blue = red / 2;
  const uint32_t alpha = 255;

  uint32_t color = red;
  color |= green << 8;
  color |= blue << 16;
  color |= alpha << 24;
  return color;
}

// Benchmark display bounds. Their difference is divisible by LutSize 256.
constexpr int32_t benchmark_lower_level = -1'000'000'000;
constexpr int32_t benchmark_upper_level = 1'000'000'000;
constexpr uint32_t benchmark_level_span = 2'000'000'000u;
constexpr uint32_t benchmark_index_divisor = 7'812'500u;

// ceil(2^53 / 7_812_500). For every offset in [0, 2_000_000_000],
// (offset * reciprocal) >> 53 equals offset / 7_812_500.
constexpr uint32_t benchmark_index_reciprocal = 1'152'921'505u;
constexpr int benchmark_index_shift = 53;

/**
 * @brief Divide a benchmark level offset by 7812500.
 *
 * The benchmark span is 2,000,000,000 and the palette has 256 colours, so
 * 2,000,000,000 / 256 = 7,812,500. For an offset n in [0, 2,000,000,000],
 * write n = q * 7,812,500 + r with r < 7,812,500. Then
 * (n * 256) / 2,000,000,000 = q, because r * 256 is still smaller than the
 * span and does not add another quotient. That is the scalar index
 * expression, (value - lower_level) * LutSize / level_span.
 *
 * AVX2 has no packed integer divide, so the quotient is a multiply by
 * ceil(2^53 / 7,812,500) = 1,152,921,505 and a shift of 53. The product fits
 * in 64 bits. The static assert below checks both ends of every step of
 * 7,812,500. That covers the whole range because the shifted product never
 * decreases as the offset grows. At the full span the quotient is 256, one
 * past the last colour.
 *
 * @param offset Distance above the lower level, from 0 through 2,000,000,000.
 *
 * @return offset / 7,812,500. The full span returns 256, which the caller caps at 255.
 */
constexpr uint32_t benchmark_index(uint32_t offset) {
  return static_cast<uint32_t>(
    (static_cast<uint64_t>(offset) * benchmark_index_reciprocal)
      >> benchmark_index_shift);
}

static_assert(benchmark_level_span / 256u == benchmark_index_divisor);
static_assert(benchmark_index_divisor * 256u == benchmark_level_span);
static_assert(benchmark_index_reciprocal == 1152921505u);
static_assert(benchmark_index_shift == 53);

/**
 * @brief Check the reciprocal against integer division on this span.
 *
 * @return True when every step of 7812500 matches, including the full span.
 */
constexpr bool benchmark_index_matches_division() {
  constexpr uint32_t divisor = benchmark_index_divisor;
  constexpr uint32_t span = benchmark_level_span;
  constexpr uint32_t quotients = span / divisor;
  for (uint32_t q = 0; q <= quotients; ++q) {
    const uint32_t start = q * divisor;
    const uint32_t end = (q == quotients) ? span : start + divisor - 1;
    if (benchmark_index(start) != start / divisor) {
      return false;
    }
    if (benchmark_index(end) != end / divisor) {
      return false;
    }
    const uint32_t divided = static_cast<uint32_t>(
      (static_cast<uint64_t>(start) * 256u) / span);
    if (divided != start / divisor) {
      return false;
    }
  }
  return true;
}

static_assert(benchmark_index_matches_division());

}

/**
 * @brief Fill the benchmark's example linear RGB lookup table.
 *
 * This fixed palette is an example, not a general-purpose linear colormap
 * generator. Red rises from 0 to 255, green falls from 255 to 0, blue is
 * half of red, and alpha is 255. Each uint32_t stores R, G, B, A from the
 * least to the most significant byte, respectively.
 *
 * @tparam LutSize Number of colours, at least 2.
 *
 * @param lut Output buffer with space for LutSize colours.
 */
template <size_t LutSize>
void make_example_linear_lut(uint32_t* lut) {
  static_assert(LutSize >= 2);

  for (size_t i = 0; i < LutSize; ++i) {
    lut[i] = detail::example_linear_color<LutSize>(i);
  }
}

/**
 * @brief Scale integer pixels to indices and gather packed LUT colours.
 *
 * Values at or below the lower level use the first colour; values at or above
 * the upper level use the last. The lower level must be less than the upper.
 *
 * @tparam LutSize Number of colours in the LUT, at least 1.
 * @tparam Tpixel Input integer type, defaulting to int32_t.
 * @tparam Tspan Signed integer type used for pixel values and level differences,
 *   defaulting to int64_t. It must represent every Tpixel value, both display
 *   bounds, and their difference without overflow.
 *
 * @param input Source pixels.
 * @param output Destination pixels with space for count colours.
 * @param count Number of pixels.
 * @param lut Lookup table containing LutSize packed colours.
 * @param lower_level Lower display bound.
 * @param upper_level Upper display bound.
 */
template <size_t LutSize, typename Tpixel = int32_t, typename Tspan = int64_t>
void apply_lut(const Tpixel* input, uint32_t* output,
  size_t count, const uint32_t* lut,
  int32_t lower_level, int32_t upper_level) {
  static_assert(LutSize >= 1);

  const Tspan level_span = static_cast<Tspan>(upper_level) - lower_level;

  for (size_t i = 0; i < count; ++i) {
    const Tspan value = input[i];
    size_t index;
    if (value <= lower_level) {
      index = 0;
    } else if (value >= upper_level) {
      index = LutSize - 1;
    } else {
      // TODO: Index calculation can overflow for very large LUTs.
      index = static_cast<size_t>(
        (value - lower_level) * LutSize / level_span);
    }
    output[i] = lut[index];
  }
}

/**
 * @brief Calculate example linear colours directly for each input pixel.
 *
 * Uses the same index scaling and palette as make_example_linear_lut without
 * looking up a colour. The lower level must be less than the upper level.
 *
 * @tparam LutSize Number of colours in the example palette, at least 2.
 * @tparam Tpixel Input integer type, defaulting to int32_t.
 * @tparam Tspan Signed integer type used for pixel values and level differences,
 *   defaulting to int64_t. It must represent every Tpixel value, both display
 *   bounds, and their difference without overflow.
 *
 * @param input Source pixels.
 * @param output Destination pixels with space for count colours.
 * @param count Number of pixels.
 * @param lower_level Lower display bound.
 * @param upper_level Upper display bound.
 */
template <size_t LutSize, typename Tpixel = int32_t, typename Tspan = int64_t>
void calculate_example_linear_pixels(const Tpixel* input, uint32_t* output,
  size_t count, int32_t lower_level, int32_t upper_level) {
  static_assert(LutSize >= 2);

  const Tspan level_span = static_cast<Tspan>(upper_level) - lower_level;

  for (size_t i = 0; i < count; ++i) {
    const Tspan value = input[i];
    size_t index;
    if (value <= lower_level) {
      index = 0;
    } else if (value >= upper_level) {
      index = LutSize - 1;
    } else {
      // TODO: Index calculation can overflow for very large LUTs.
      index = static_cast<size_t>(
        (value - lower_level) * LutSize / level_span);
    }
    output[i] = detail::example_linear_color<LutSize>(index);
  }
}

/**
 * @brief Calculate example linear colours, replacing the span division.
 *
 * Same loop and clamp branches as calculate_example_linear_pixels. Inside
 * the range, the division by the level span is a multiply by the precomputed
 * reciprocal in detail::benchmark_index. For any other palette size or
 * display bounds, this calls the dividing implementation so the colours stay
 * identical.
 *
 * @tparam LutSize Number of colours in the example palette, at least 2.
 * @tparam Tpixel Input integer type, defaulting to int32_t.
 * @tparam Tspan Signed integer type used for pixel values and level differences,
 *   defaulting to int64_t. It must represent every Tpixel value, both display
 *   bounds, and their difference without overflow.
 *
 * @param input Source pixels.
 * @param output Destination pixels with space for count colours.
 * @param count Number of pixels.
 * @param lower_level Lower display bound.
 * @param upper_level Upper display bound.
 */
// Keep this loop scalar. The explicit AVX2 path is timed separately, so
// autovectorising here would mix removing the divide with processing
// several pixels at once.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize")
#endif
template <size_t LutSize, typename Tpixel = int32_t, typename Tspan = int64_t>
void calculate_example_linear_pixels_reciprocal(const Tpixel* input,
  uint32_t* output, size_t count, int32_t lower_level, int32_t upper_level) {
  static_assert(LutSize >= 2);

  const bool benchmark_levels = LutSize == 256
    && lower_level == detail::benchmark_lower_level
    && upper_level == detail::benchmark_upper_level;
  if (!benchmark_levels) {
    calculate_example_linear_pixels<LutSize, Tpixel, Tspan>(
      input, output, count, lower_level, upper_level);
    return;
  }

#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#elif defined(_MSC_VER)
#pragma loop(no_vector)
#endif
  for (size_t i = 0; i < count; ++i) {
    const Tspan value = input[i];
    size_t index;
    if (value <= lower_level) {
      index = 0;
    } else if (value >= upper_level) {
      index = LutSize - 1;
    } else {
      const uint32_t offset = static_cast<uint32_t>(value - lower_level);
      index = detail::benchmark_index(offset);
    }
    output[i] = detail::example_linear_color<LutSize>(index);
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
