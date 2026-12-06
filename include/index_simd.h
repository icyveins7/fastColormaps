#pragma once

#include "index.h"

#if defined(__AVX2__)
#include <immintrin.h>

/**
 * @brief Keep an AVX2 index register unchanged.
 *
 * @param block Eight indices already packed in a vector.
 *
 * @return The same register.
 */
template <>
FASTCOLORMAPS_FORCE_INLINE __m256i convert<__m256i, __m256i>(__m256i block) {
  return block;
}

/**
 * @brief Store eight SIMD indices into the scalar block.
 *
 * This is the interconnect from an AVX2 index stage to a scalar colour stage.
 * The scalar block is 32-byte aligned, so the store is aligned.
 *
 * @param block Eight indices in a vector.
 *
 * @return The same indices in lane order.
 */
template <>
FASTCOLORMAPS_FORCE_INLINE ScalarIndexBlock
convert<__m256i, ScalarIndexBlock>(__m256i block) {
  ScalarIndexBlock out{};
  _mm256_store_si256(reinterpret_cast<__m256i*>(out.data()), block);
  return out;
}

/**
 * @brief Load eight scalar indices into an AVX2 register.
 *
 * This is the interconnect from a scalar index stage to an AVX2 colour stage.
 *
 * @param block Eight indices in lane order.
 *
 * @return The same indices in a vector.
 */
template <>
FASTCOLORMAPS_FORCE_INLINE __m256i
convert<ScalarIndexBlock, __m256i>(ScalarIndexBlock block) {
  return _mm256_load_si256(reinterpret_cast<const __m256i*>(block.data()));
}

/**
 * @brief AVX2 index stage for the benchmark span.
 *
 * Eight pixels are clamped with min and max, then converted with the same
 * reciprocal multiply as detail::benchmark_index. The upper level produces
 * 256, which is capped at 255 to match the scalar upper-level branch. Other
 * bounds use the dividing scalar stage and load that block into a register.
 *
 * @tparam LutSize Number of palette entries. The fast path requires 256.
 */
template <size_t LutSize>
struct Avx2Index {
  using block_type = __m256i;

  /**
   * @brief Map eight pixels to packed palette indices.
   *
   * @param pixels Pointer to eight int32 source pixels.
   * @param lower_level Lower display bound.
   * @param upper_level Upper display bound.
   *
   * @return Eight indices in 0 .. 255.
   */
  FASTCOLORMAPS_FORCE_INLINE __m256i operator()(const int32_t* pixels,
    int32_t lower_level, int32_t upper_level) const {
    if (!detail::benchmark_index_applies<LutSize>(lower_level, upper_level)) {
      const ScalarIndexBlock scalar =
        DividingScalarIndex<LutSize>{}(pixels, lower_level, upper_level);
      return convert<ScalarIndexBlock, __m256i>(scalar);
    }

    // Unaligned load of the eight scalar inputs.
    __m256i value = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(pixels));

    // Scalar branches value <= lower_level and value >= upper_level. Signed
    // min and max clamp every lane into [lower_level, upper_level].
    value = _mm256_max_epi32(value, _mm256_set1_epi32(lower_level));
    value = _mm256_min_epi32(value, _mm256_set1_epi32(upper_level));

    // offset = value - lower_level, in [0, 2000000000]. At the upper level
    // the reciprocal quotient is 256, one past the last colour. The scalar
    // code takes the upper branch instead of dividing, so the index is then
    // capped at 255.
    const __m256i offset = _mm256_sub_epi32(
      value, _mm256_set1_epi32(lower_level));

    // (offset * ceil(2^53 / 7812500)) >> 53, multiplied in 64-bit pairs
    // because _mm256_mul_epu32 only covers even lanes. Odd lanes are shifted
    // down, multiplied, shifted back up, and ORed into the gaps.
    const __m256i reciprocal = _mm256_set1_epi32(
      static_cast<int32_t>(detail::benchmark_index_reciprocal));
    const __m256i even_product = _mm256_mul_epu32(offset, reciprocal);
    const __m256i odd_product = _mm256_mul_epu32(
      _mm256_srli_epi64(offset, 32), reciprocal);
    __m256i even_index = _mm256_srli_epi64(
      even_product, detail::benchmark_index_shift);
    __m256i odd_index = _mm256_srli_epi64(
      odd_product, detail::benchmark_index_shift);
    odd_index = _mm256_slli_epi64(odd_index, 32);
    const __m256i index = _mm256_or_si256(even_index, odd_index);
    return _mm256_min_epi32(index, _mm256_set1_epi32(
      static_cast<int32_t>(LutSize - 1)));
  }
};
#endif
