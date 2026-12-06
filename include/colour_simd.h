#pragma once

#include "colour.h"

#if defined(__AVX2__)
#include <immintrin.h>

namespace detail {

/**
 * @brief Evaluate one general-gradient channel for eight indices.
 *
 * Scalar form is floor((intercept + slope * index) / 255). The numerator is
 * below 65536, so the multiply by 32897 and the shift of 23 are that division.
 *
 * @param index Eight palette indices in 0 .. 255.
 * @param line Runtime slope and intercept. They are broadcast, not constants.
 *
 * @return Eight channel bytes in the low 8 bits of each lane.
 */
FASTCOLORMAPS_FORCE_INLINE __m256i general_avx2_channel(__m256i index,
  ChannelLine line) {
  // numerator = intercept + slope * index. A negative slope still yields a
  // non-negative numerator for indices in 0 .. 255.
  const __m256i slope = _mm256_set1_epi32(line.slope);
  const __m256i intercept = _mm256_set1_epi32(line.intercept);
  const __m256i numerator = _mm256_add_epi32(
    _mm256_mullo_epi32(index, slope), intercept);

  // (numerator * ceil(2^23 / 255)) >> 23. mullo keeps the low 32 bits, which
  // is the whole product for every numerator below 65536.
  const __m256i product = _mm256_mullo_epi32(
    numerator, _mm256_set1_epi32(static_cast<int32_t>(divide_255_reciprocal)));
  return _mm256_srli_epi32(product, divide_255_shift);
}

}

/**
 * @brief AVX2 colour stage that gathers packed colours from a LUT.
 *
 * Each lane loads lut[index], the scalar assignment output[i] = lut[index].
 * The scale is 4 because each colour is a uint32_t.
 */
struct Avx2GatherColour {
  using index_type = __m256i;

  const uint32_t* lut;

  /**
   * @brief Gather eight colours.
   *
   * @param indices Packed palette indices.
   * @param output Destination for eight packed colours.
   */
  FASTCOLORMAPS_FORCE_INLINE void operator()(__m256i indices,
    uint32_t* output) const {
    // Scale 4 is sizeof(uint32_t): lane k loads lut[index_k].
    const __m256i color = _mm256_i32gather_epi32(
      reinterpret_cast<const int*>(lut), indices, 4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(output), color);
  }

  /**
   * @brief Look up a tail with the scalar LUT stage.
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
    ScalarLutColour{lut}.tail(input, output, count, lower_level, upper_level);
  }
};

/**
 * @brief AVX2 colour stage for a runtime linear gradient.
 *
 * Each channel is the scalar floor((intercept + slope * index) / 255), then
 * the four bytes are packed from least to most significant.
 */
struct Avx2GeneralColour {
  using index_type = __m256i;

  LinearGradient gradient;

  /**
   * @brief Calculate eight general-gradient colours.
   *
   * @param indices Packed palette indices.
   * @param output Destination for eight packed colours.
   */
  FASTCOLORMAPS_FORCE_INLINE void operator()(__m256i indices,
    uint32_t* output) const {
    // Alpha uses the same steps even when its slope is zero, so a flat
    // channel is not a special case.
    const __m256i red = detail::general_avx2_channel(indices, gradient.red);
    const __m256i green = detail::general_avx2_channel(indices, gradient.green);
    const __m256i blue = detail::general_avx2_channel(indices, gradient.blue);
    const __m256i alpha = detail::general_avx2_channel(indices, gradient.alpha);

    // Pack R, G, B, A from the least significant byte upward. The channel
    // values fit in one byte, so the shifts do not overlap and OR matches
    // the scalar "color |= channel << k".
    __m256i color = red;
    color = _mm256_or_si256(color, _mm256_slli_epi32(green, 8));
    color = _mm256_or_si256(color, _mm256_slli_epi32(blue, 16));
    color = _mm256_or_si256(color, _mm256_slli_epi32(alpha, 24));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(output), color);
  }

  /**
   * @brief Colour a tail with the scalar general stage.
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
    ScalarGeneralColour{gradient}.tail(
      input, output, count, lower_level, upper_level);
  }
};

/**
 * @brief AVX2 colour stage for the example linear palette.
 *
 * For LutSize 256, red = 255 * index / 255 = index, green = 255 - red,
 * blue = red / 2, and alpha = 255.
 */
struct Avx2ExampleColour {
  using index_type = __m256i;

  /**
   * @brief Calculate eight example-palette colours.
   *
   * @param indices Packed palette indices in 0 .. 255.
   * @param output Destination for eight packed colours.
   */
  FASTCOLORMAPS_FORCE_INLINE void operator()(__m256i indices,
    uint32_t* output) const {
    const __m256i full_byte = _mm256_set1_epi32(255);
    const __m256i red = indices;
    const __m256i green = _mm256_sub_epi32(full_byte, red);
    const __m256i blue = _mm256_srli_epi32(red, 1);

    // Pack R, G, B, A. Each field occupies a different byte, so OR is the
    // scalar "color |= channel << k".
    __m256i color = red;
    color = _mm256_or_si256(color, _mm256_slli_epi32(green, 8));
    color = _mm256_or_si256(color, _mm256_slli_epi32(blue, 16));
    color = _mm256_or_si256(color, _mm256_slli_epi32(full_byte, 24));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(output), color);
  }

  /**
   * @brief Colour a tail with the scalar example stage.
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
    ScalarExampleColour{}.tail(input, output, count, lower_level, upper_level);
  }
};
#endif
