#pragma once

#include "index.h"

#include <cstddef>
#include <cstdint>

/**
 * @brief One RGBA colour as four independent bytes.
 */
struct Rgba8 {
  uint8_t red;
  uint8_t green;
  uint8_t blue;
  uint8_t alpha;
};

/**
 * @brief One channel of a 256-entry linear gradient, as m * i + c.
 *
 * slope is C1 - C0. intercept is 255 * C0. Both come from runtime colours.
 */
struct ChannelLine {
  int32_t slope;
  int32_t intercept;
};

/**
 * @brief Four runtime channel lines from a start colour to an end colour.
 */
struct LinearGradient {
  ChannelLine red;
  ChannelLine green;
  ChannelLine blue;
  ChannelLine alpha;
};

namespace detail {

// ceil(2^23 / 255) = 32897. For every numerator in [0, 65535],
// (numerator * 32897) >> 23 equals numerator / 255, and the product fits
// in 32 bits (65535 * 32897 = 2155904895 < 2^32).
constexpr uint32_t divide_255_reciprocal = 32897u;
constexpr int divide_255_shift = 23;

/**
 * @brief Divide a numerator below 65536 by 255 with a reciprocal multiply.
 *
 * @param numerator Value in 0 .. 65535.
 *
 * @return numerator / 255.
 */
constexpr uint32_t divide_by_255(uint32_t numerator) {
  return static_cast<uint32_t>(
    (static_cast<uint64_t>(numerator) * divide_255_reciprocal)
      >> divide_255_shift);
}

/**
 * @brief Check divide_by_255 against integer division for every numerator.
 *
 * @return True when every value below 65536 matches.
 */
constexpr bool divide_by_255_matches_division() {
  for (uint32_t numerator = 0; numerator < 65536u; ++numerator) {
    if (divide_by_255(numerator) != numerator / 255u) {
      return false;
    }
  }
  return true;
}

static_assert(divide_255_reciprocal == 32897u);
static_assert(divide_255_shift == 23);
static_assert(divide_by_255_matches_division());

/**
 * @brief Build one channel line from its start and end bytes.
 *
 * @param start Channel value at index 0.
 * @param end Channel value at index 255.
 *
 * @return Slope and intercept for floor((255 * start + (end - start) * i) / 255).
 */
inline ChannelLine make_channel_line(uint8_t start, uint8_t end) {
  return ChannelLine{
    static_cast<int32_t>(end) - static_cast<int32_t>(start),
    255 * static_cast<int32_t>(start)
  };
}

/**
 * @brief Evaluate one general-gradient channel at an index.
 *
 * The numerator 255 * C0 + (C1 - C0) * i equals C0 * (255 - i) + C1 * i, and
 * it stays in 0 .. 65025 for every byte pair and every index in 0 .. 255.
 * Integer division of that non-negative numerator truncates toward zero, so a
 * falling channel rounds the same way as a rising one.
 *
 * @param line Precomputed slope and intercept.
 * @param index Palette position in 0 .. 255.
 *
 * @return Channel byte at that position.
 */
inline uint32_t general_channel(ChannelLine line, uint32_t index) {
  const int32_t numerator =
    line.intercept + line.slope * static_cast<int32_t>(index);
  return static_cast<uint32_t>(numerator) / 255u;
}

/**
 * @brief Calculate a packed colour from the example linear palette.
 *
 * Red is the index, green is 255 - red, blue is red / 2, and alpha is 255.
 * For a 256-colour palette, 255 * index / 255 is the index.
 *
 * @tparam LutSize Number of colours in the palette. The body assumes 256.
 *
 * @param index Position in the palette, in 0 .. LutSize-1.
 *
 * @return Packed R, G, B, A from the least significant byte upward.
 */
template <size_t LutSize>
uint32_t example_linear_color(size_t index) {
  static_assert(LutSize == 256);
  const uint32_t red = static_cast<uint32_t>(index);
  const uint32_t green = 255u - red;
  const uint32_t blue = red / 2u;
  const uint32_t alpha = 255u;

  uint32_t color = red;
  color |= green << 8;
  color |= blue << 16;
  color |= alpha << 24;
  return color;
}

}

/**
 * @brief Precompute the four channel lines of a runtime gradient.
 *
 * @param start Colour at index 0.
 * @param end Colour at index 255.
 *
 * @return Gradient used by the direct colour stages.
 */
inline LinearGradient make_linear_gradient(Rgba8 start, Rgba8 end) {
  return LinearGradient{
    detail::make_channel_line(start.red, end.red),
    detail::make_channel_line(start.green, end.green),
    detail::make_channel_line(start.blue, end.blue),
    detail::make_channel_line(start.alpha, end.alpha)
  };
}

/**
 * @brief Pack one general-gradient colour at a palette index.
 *
 * @param gradient Runtime channel lines.
 * @param index Palette position in 0 .. 255.
 *
 * @return Packed R, G, B, A from the least significant byte upward.
 */
inline uint32_t general_linear_color(const LinearGradient& gradient,
  uint32_t index) {
  const uint32_t red = detail::general_channel(gradient.red, index);
  const uint32_t green = detail::general_channel(gradient.green, index);
  const uint32_t blue = detail::general_channel(gradient.blue, index);
  const uint32_t alpha = detail::general_channel(gradient.alpha, index);

  uint32_t color = red;
  color |= green << 8;
  color |= blue << 16;
  color |= alpha << 24;
  return color;
}

/**
 * @brief Fill a 256-entry LUT from the scalar general-gradient formula.
 *
 * @param lut Output buffer with space for 256 colours.
 * @param gradient Runtime channel lines.
 */
inline void fill_general_linear_lut(uint32_t* lut, const LinearGradient& gradient) {
  for (uint32_t index = 0; index < 256u; ++index) {
    lut[index] = general_linear_color(gradient, index);
  }
}

/**
 * @brief Fill the benchmark example palette.
 *
 * @tparam LutSize Number of colours. Must be 256.
 *
 * @param lut Output buffer with space for LutSize colours.
 */
template <size_t LutSize>
void fill_example_linear_lut(uint32_t* lut) {
  static_assert(LutSize == 256);
  for (size_t index = 0; index < LutSize; ++index) {
    lut[index] = detail::example_linear_color<LutSize>(index);
  }
}

/**
 * @brief Check the channel formula for every byte pair and every index.
 *
 * @return True when the slope form, the weighted form, and the range all match.
 */
inline bool general_linear_formula_holds() {
  for (int32_t start = 0; start < 256; ++start) {
    for (int32_t end = 0; end < 256; ++end) {
      const ChannelLine line = detail::make_channel_line(
        static_cast<uint8_t>(start), static_cast<uint8_t>(end));
      for (int32_t index = 0; index < 256; ++index) {
        const int32_t weighted = start * (255 - index) + end * index;
        const int32_t sloped = 255 * start + (end - start) * index;
        if (weighted != sloped || sloped < 0 || sloped >= 65536) {
          return false;
        }
        if (line.intercept + line.slope * index != sloped) {
          return false;
        }
        if (detail::general_channel(line, static_cast<uint32_t>(index))
            != static_cast<uint32_t>(sloped) / 255u) {
          return false;
        }
      }
    }
  }
  return true;
}

/**
 * @brief Scalar colour stage that loads packed colours from a LUT.
 *
 * One lane is one scalar load, output[lane] = lut[index].
 */
struct ScalarLutColour {
  using index_type = ScalarIndexBlock;

  const uint32_t* lut;

  /**
   * @brief Write eight looked-up colours.
   *
   * @param indices Palette indices for this block.
   * @param output Destination for eight packed colours.
   */
  FASTCOLORMAPS_FORCE_INLINE void operator()(ScalarIndexBlock indices,
    uint32_t* output) const {
    for (size_t lane = 0; lane < detail::index_lanes; ++lane) {
      output[lane] = lut[indices[lane]];
    }
  }

  /**
   * @brief Look up a tail that is shorter than one block.
   *
   * @tparam Tpixel Input integer type, defaulting to int32_t.
   *
   * @param input Source pixels.
   * @param output Destination colours.
   * @param count Number of tail pixels.
   * @param lower_level Lower display bound.
   * @param upper_level Upper display bound.
   */
  template <typename Tpixel = int32_t>
  void tail(const Tpixel* input, uint32_t* output, size_t count,
    int32_t lower_level, int32_t upper_level) const {
    for (size_t i = 0; i < count; ++i) {
      const uint32_t index = scalar_dividing_index<256, Tpixel>(
        input[i], lower_level, upper_level);
      output[i] = lut[index];
    }
  }
};

/**
 * @brief Scalar colour stage for a runtime linear gradient.
 *
 * Each lane uses floor((intercept + slope * index) / 255) per channel and
 * packs R, G, B, A from the least significant byte upward.
 */
struct ScalarGeneralColour {
  using index_type = ScalarIndexBlock;

  LinearGradient gradient;

  /**
   * @brief Write eight directly calculated colours.
   *
   * @param indices Palette indices for this block.
   * @param output Destination for eight packed colours.
   */
  FASTCOLORMAPS_FORCE_INLINE void operator()(ScalarIndexBlock indices,
    uint32_t* output) const {
    for (size_t lane = 0; lane < detail::index_lanes; ++lane) {
      output[lane] = general_linear_color(gradient, indices[lane]);
    }
  }

  /**
   * @brief Colour a tail that is shorter than one block.
   *
   * @tparam Tpixel Input integer type, defaulting to int32_t.
   *
   * @param input Source pixels.
   * @param output Destination colours.
   * @param count Number of tail pixels.
   * @param lower_level Lower display bound.
   * @param upper_level Upper display bound.
   */
  template <typename Tpixel = int32_t>
  void tail(const Tpixel* input, uint32_t* output, size_t count,
    int32_t lower_level, int32_t upper_level) const {
    for (size_t i = 0; i < count; ++i) {
      const uint32_t index = scalar_dividing_index<256, Tpixel>(
        input[i], lower_level, upper_level);
      output[i] = general_linear_color(gradient, index);
    }
  }
};

/**
 * @brief Scalar colour stage for the example linear palette.
 *
 * Red is the index, green falls from 255, blue is half of red, and alpha
 * is 255.
 */
struct ScalarExampleColour {
  using index_type = ScalarIndexBlock;

  /**
   * @brief Write eight example-palette colours.
   *
   * @param indices Palette indices for this block.
   * @param output Destination for eight packed colours.
   */
  FASTCOLORMAPS_FORCE_INLINE void operator()(ScalarIndexBlock indices,
    uint32_t* output) const {
    for (size_t lane = 0; lane < detail::index_lanes; ++lane) {
      output[lane] = detail::example_linear_color<256>(indices[lane]);
    }
  }

  /**
   * @brief Colour a tail that is shorter than one block.
   *
   * @tparam Tpixel Input integer type, defaulting to int32_t.
   *
   * @param input Source pixels.
   * @param output Destination colours.
   * @param count Number of tail pixels.
   * @param lower_level Lower display bound.
   * @param upper_level Upper display bound.
   */
  template <typename Tpixel = int32_t>
  void tail(const Tpixel* input, uint32_t* output, size_t count,
    int32_t lower_level, int32_t upper_level) const {
    for (size_t i = 0; i < count; ++i) {
      const uint32_t index = scalar_dividing_index<256, Tpixel>(
        input[i], lower_level, upper_level);
      output[i] = detail::example_linear_color<256>(index);
    }
  }
};
