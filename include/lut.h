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
