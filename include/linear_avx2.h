#pragma once

#include "lut.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

/**
 * @brief Calculate example linear colours with explicit AVX2.
 *
 * Eight int32 pixels are clamped, indexed, and packed per instruction.
 * Pixels left over after the groups of eight use the scalar direct path.
 * Without AVX2 at compile time, or for any other pixel type, palette size,
 * or display bounds, the whole call uses that scalar path. The colours match
 * calculate_example_linear_pixels for the benchmark levels.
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
void calculate_example_linear_pixels_avx2(const Tpixel* input, uint32_t* output,
  size_t count, int32_t lower_level, int32_t upper_level) {
  static_assert(LutSize >= 2);

#if !defined(__AVX2__)
  calculate_example_linear_pixels<LutSize, Tpixel, Tspan>(
    input, output, count, lower_level, upper_level);
#else
  // The packed steps below are the benchmark's 256-colour int32 path.
  // Anything else keeps the scalar direct colours.
  if constexpr (!std::is_same<Tpixel, int32_t>::value || LutSize != 256) {
    calculate_example_linear_pixels<LutSize, Tpixel, Tspan>(
      input, output, count, lower_level, upper_level);
    return;
  } else {
    const Tspan level_span = static_cast<Tspan>(upper_level) - lower_level;
    if (lower_level != detail::benchmark_lower_level
        || level_span != static_cast<Tspan>(detail::benchmark_level_span)) {
      calculate_example_linear_pixels<LutSize, Tpixel, Tspan>(
        input, output, count, lower_level, upper_level);
      return;
    }

    // One register holds eight int32 pixels, the same type as the input.
    constexpr size_t lanes = 8;
    constexpr int32_t last_index = static_cast<int32_t>(LutSize - 1);
    const __m256i lower_v = _mm256_set1_epi32(lower_level);
    const __m256i upper_v = _mm256_set1_epi32(upper_level);
    const __m256i index_cap = _mm256_set1_epi32(last_index);
    // 255 is both the last palette index and the palette's full-scale byte.
    const __m256i full_byte = _mm256_set1_epi32(last_index);
    const __m256i reciprocal = _mm256_set1_epi32(
      static_cast<int32_t>(detail::benchmark_index_reciprocal));

    const size_t vector_count = count - count % lanes;
    for (size_t i = 0; i < vector_count; i += lanes) {
      // Unaligned load: the benchmark buffers are not 32-byte aligned.
      // Scalar equivalent: read input[i + 0] .. input[i + 7].
      __m256i value = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(input + i));

      // Scalar code branches: value <= lower_level selects index 0, and
      // value >= upper_level selects LutSize - 1. Signed min and max do that
      // clamp with no branch. Every lane is then inside
      // [lower_level, upper_level].
      value = _mm256_max_epi32(value, lower_v);
      value = _mm256_min_epi32(value, upper_v);

      // offset = value - lower_level, in [0, 2_000_000_000]. That difference
      // fits in a signed int32 lane (2_000_000_000 < 2^31 - 1), and its bits
      // match the unsigned offset used by the reciprocal.
      //
      // Because 256 divides the span, for n in this range
      //   (n * 256) / 2_000_000_000 == n / 7_812_500.
      // Write n = q * 7_812_500 + r with r < 7_812_500. Then r * 256 is still
      // smaller than the span, so it adds nothing to the quotient. This is
      // the scalar index expression (value - lower_level) * LutSize / level_span.
      const __m256i offset = _mm256_sub_epi32(value, lower_v);

      // AVX2 has no packed integer divide. detail::benchmark_index does
      //   (offset * ceil(2^53 / 7_812_500)) >> 53
      // with ceil(2^53 / 7_812_500) = 1_152_921_505. For every offset from 0
      // through 2_000_000_000 that equals offset / 7_812_500, and the product
      // fits in 64 bits.
      //
      // _mm256_mul_epu32 multiplies unsigned 32-bit lanes and writes a 64-bit
      // product, but only the even lanes (0, 2, 4, 6). The odd lanes are
      // shifted into those even positions, multiplied the same way, then the
      // two groups are interleaved.
      const __m256i even_product = _mm256_mul_epu32(offset, reciprocal);
      const __m256i odd_offset = _mm256_srli_epi64(offset, 32);
      const __m256i odd_product = _mm256_mul_epu32(odd_offset, reciprocal);

      // The quotient is at most 256, so after the shift it sits in the low
      // 32 bits of each 64-bit slot: [q0, 0, q2, 0, q4, 0, q6, 0].
      __m256i even_index = _mm256_srli_epi64(
        even_product, detail::benchmark_index_shift);
      __m256i odd_index = _mm256_srli_epi64(
        odd_product, detail::benchmark_index_shift);
      // Slide q1, q3, q5, q7 up by 32 bits and OR them into the gaps.
      odd_index = _mm256_slli_epi64(odd_index, 32);
      __m256i index = _mm256_or_si256(even_index, odd_index);

      // At the upper level the offset is the whole span and the quotient is
      // 256, which is LutSize, one past the last colour. The scalar code
      // never divides in that case: value >= upper_level selects
      // LutSize - 1. Capping the index at 255 is that branch.
      index = _mm256_min_epi32(index, index_cap);

      // Palette for LutSize 256, the same arithmetic as example_linear_color.
      // red = 255 * index / (LutSize - 1) = 255 * index / 255 = index.
      // green = 255 - red, blue = red / 2, alpha = 255.
      const __m256i red = index;
      const __m256i green = _mm256_sub_epi32(full_byte, red);
      const __m256i blue = _mm256_srli_epi32(red, 1);

      // Pack R, G, B, A from the least significant byte upward. Each field
      // occupies a different byte, so OR is the scalar "color |= channel << k".
      __m256i color = red;
      color = _mm256_or_si256(color, _mm256_slli_epi32(green, 8));
      color = _mm256_or_si256(color, _mm256_slli_epi32(blue, 16));
      const __m256i alpha = _mm256_slli_epi32(full_byte, 24);
      color = _mm256_or_si256(color, alpha);

      _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + i), color);
    }

    // Fewer than eight pixels have no full register. The scalar direct path
    // is already checked against the lookup table, so the tail matches it.
    if (vector_count < count) {
      calculate_example_linear_pixels<LutSize, Tpixel, Tspan>(
        input + vector_count, output + vector_count, count - vector_count,
        lower_level, upper_level);
    }
  }
#endif
}
