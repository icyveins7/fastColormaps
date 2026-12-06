#pragma once

#include "lut.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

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
 * @brief Evaluate one channel at an index with integer division.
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

}

/**
 * @brief Precompute the four channel lines of a runtime gradient.
 *
 * @param start Colour at index 0.
 * @param end Colour at index 255.
 *
 * @return Gradient used by the LUT fill and the direct colour paths.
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
 * @brief Calculate general-gradient colours with the scalar index path.
 *
 * Uses the same clamp and integer index as calculate_example_linear_pixels,
 * then the per-channel formula. This is the exact reference for a runtime
 * gradient. The level span must be positive.
 *
 * @tparam LutSize Number of palette entries. The gradient is defined for 256.
 * @tparam Tpixel Input integer type, defaulting to int32_t.
 * @tparam Tspan Signed integer type used for pixel values and level differences,
 *   defaulting to int64_t. It must represent every Tpixel value, both display
 *   bounds, and their difference without overflow.
 *
 * @param input Source pixels.
 * @param output Destination pixels with space for count colours.
 * @param count Number of pixels.
 * @param gradient Runtime channel lines.
 * @param lower_level Lower display bound.
 * @param upper_level Upper display bound.
 */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize")
#endif
template <size_t LutSize, typename Tpixel = int32_t, typename Tspan = int64_t>
void calculate_general_linear_pixels(const Tpixel* input, uint32_t* output,
  size_t count, const LinearGradient& gradient, int32_t lower_level,
  int32_t upper_level) {
  static_assert(LutSize == 256);

  const Tspan level_span = static_cast<Tspan>(upper_level) - lower_level;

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
      index = static_cast<size_t>(
        (value - lower_level) * LutSize / level_span);
    }
    output[i] = general_linear_color(gradient, static_cast<uint32_t>(index));
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

/**
 * @brief Scalar LUT lookup kept scalar for the sweep.
 *
 * apply_lut is the lookup. This wrapper only stops the compiler from turning
 * that loop into a gather, so the scalar column stays scalar.
 *
 * @tparam LutSize Number of colours in the LUT, at least 1.
 * @tparam Tpixel Input integer type, defaulting to int32_t.
 * @tparam Tspan Signed integer type used for pixel values and level differences,
 *   defaulting to int64_t.
 *
 * @param input Source pixels.
 * @param output Destination pixels with space for count colours.
 * @param count Number of pixels.
 * @param lut Lookup table containing LutSize packed colours.
 * @param lower_level Lower display bound.
 * @param upper_level Upper display bound.
 */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize")
#endif
template <size_t LutSize, typename Tpixel = int32_t, typename Tspan = int64_t>
void apply_lut_scalar(const Tpixel* input, uint32_t* output, size_t count,
  const uint32_t* lut, int32_t lower_level, int32_t upper_level) {
  apply_lut<LutSize, Tpixel, Tspan>(
    input, output, count, lut, lower_level, upper_level);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

/**
 * @brief Scalar LUT lookup whose index uses the benchmark reciprocal.
 *
 * Same clamp branches as apply_lut. Inside the range the index is
 * detail::benchmark_index, the multiply-shift that matches the integer
 * division for this span. Other palette sizes or display bounds call
 * apply_lut. The loop stays scalar so the timing is one table load at a time.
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
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize")
#endif
template <size_t LutSize, typename Tpixel = int32_t, typename Tspan = int64_t>
void apply_lut_scalar_reciprocal(const Tpixel* input, uint32_t* output,
  size_t count, const uint32_t* lut, int32_t lower_level, int32_t upper_level) {
  static_assert(LutSize >= 1);

  const bool benchmark_levels = LutSize == 256
    && lower_level == detail::benchmark_lower_level
    && upper_level == detail::benchmark_upper_level;
  if (!benchmark_levels) {
    apply_lut<LutSize, Tpixel, Tspan>(
      input, output, count, lut, lower_level, upper_level);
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
    output[i] = lut[index];
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

/**
 * @brief Calculate general-gradient colours with the reciprocal index.
 *
 * Same clamp and channel formula as calculate_general_linear_pixels. Inside
 * the range the index is detail::benchmark_index instead of a 64-bit divide.
 * Other palette sizes or display bounds use the dividing implementation.
 * The loop stays scalar.
 *
 * @tparam LutSize Number of palette entries. The gradient is defined for 256.
 * @tparam Tpixel Input integer type, defaulting to int32_t.
 * @tparam Tspan Signed integer type used for pixel values and level differences,
 *   defaulting to int64_t. It must represent every Tpixel value, both display
 *   bounds, and their difference without overflow.
 *
 * @param input Source pixels.
 * @param output Destination pixels with space for count colours.
 * @param count Number of pixels.
 * @param gradient Runtime channel lines.
 * @param lower_level Lower display bound.
 * @param upper_level Upper display bound.
 */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize")
#endif
template <size_t LutSize, typename Tpixel = int32_t, typename Tspan = int64_t>
void calculate_general_linear_pixels_reciprocal(const Tpixel* input,
  uint32_t* output, size_t count, const LinearGradient& gradient,
  int32_t lower_level, int32_t upper_level) {
  static_assert(LutSize == 256);

  const bool benchmark_levels = lower_level == detail::benchmark_lower_level
    && upper_level == detail::benchmark_upper_level;
  if (!benchmark_levels) {
    calculate_general_linear_pixels<LutSize, Tpixel, Tspan>(
      input, output, count, gradient, lower_level, upper_level);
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
    output[i] = general_linear_color(gradient, static_cast<uint32_t>(index));
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#if defined(__AVX2__)
/**
 * @brief Clamp eight pixels and convert them to palette indices.
 *
 * Same decisions as the scalar index: values at or below the lower level
 * become 0, values at or above the upper level become 255, and values in
 * between become offset / 7812500. The benchmark span makes that equal to
 * (offset * 256) / 2000000000. AVX2 has no packed integer divide, so the
 * quotient is the same reciprocal multiply as detail::benchmark_index.
 *
 * @param pixels Pointer to eight int32 pixels.
 * @param lower_level Lower display bound.
 * @param upper_level Upper display bound.
 *
 * @return Eight indices in 0 .. 255.
 */
inline __m256i general_avx2_index(const int32_t* pixels, int32_t lower_level,
  int32_t upper_level) {
  // Unaligned load of the eight scalar inputs.
  __m256i value = _mm256_loadu_si256(
    reinterpret_cast<const __m256i*>(pixels));

  // Scalar branches value <= lower_level and value >= upper_level. Signed
  // min and max clamp every lane into [lower_level, upper_level].
  value = _mm256_max_epi32(value, _mm256_set1_epi32(lower_level));
  value = _mm256_min_epi32(value, _mm256_set1_epi32(upper_level));

  // offset = value - lower_level, in [0, 2000000000]. At the upper level the
  // reciprocal quotient is 256, one past the last colour. The scalar code
  // takes the upper branch instead of dividing, so the index is then capped
  // at 255.
  const __m256i offset = _mm256_sub_epi32(
    value, _mm256_set1_epi32(lower_level));

  // (offset * ceil(2^53 / 7812500)) >> 53, multiplied in 64-bit pairs because
  // _mm256_mul_epu32 only covers even lanes. Odd lanes are shifted down,
  // multiplied, shifted back up, and ORed into the gaps.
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
  __m256i index = _mm256_or_si256(even_index, odd_index);
  return _mm256_min_epi32(index, _mm256_set1_epi32(255));
}

/**
 * @brief Evaluate one channel for eight indices.
 *
 * Scalar form is floor((intercept + slope * index) / 255). The numerator is
 * below 65536, so the multiply by 32897 and the shift of 23 are that division.
 *
 * @param index Eight palette indices in 0 .. 255.
 * @param line Runtime slope and intercept. They are broadcast, not constants.
 *
 * @return Eight channel bytes in the low 8 bits of each lane.
 */
inline __m256i general_avx2_channel(__m256i index, ChannelLine line) {
  // numerator = intercept + slope * index. A negative slope still yields a
  // non-negative numerator for indices in 0 .. 255.
  const __m256i slope = _mm256_set1_epi32(line.slope);
  const __m256i intercept = _mm256_set1_epi32(line.intercept);
  const __m256i numerator = _mm256_add_epi32(
    _mm256_mullo_epi32(index, slope), intercept);

  // (numerator * ceil(2^23 / 255)) >> 23. mullo keeps the low 32 bits, which
  // is the whole product for every numerator below 65536.
  const __m256i product = _mm256_mullo_epi32(
    numerator, _mm256_set1_epi32(static_cast<int32_t>(detail::divide_255_reciprocal)));
  return _mm256_srli_epi32(product, detail::divide_255_shift);
}
#endif

/**
 * @brief Calculate general-gradient colours with explicit AVX2.
 *
 * Eight pixels share the scalar index step, then each channel is a
 * multiply-add and an exact divide by 255. Leftover pixels use the scalar
 * reference. Without AVX2, or when the palette size or display bounds are
 * not the benchmark's, the whole call uses that scalar path.
 *
 * @tparam LutSize Number of palette entries. The fast path requires 256.
 * @tparam Tpixel Input integer type, defaulting to int32_t.
 * @tparam Tspan Signed integer type used for pixel values and level differences,
 *   defaulting to int64_t.
 *
 * @param input Source pixels.
 * @param output Destination pixels with space for count colours.
 * @param count Number of pixels.
 * @param gradient Runtime channel lines.
 * @param lower_level Lower display bound.
 * @param upper_level Upper display bound.
 */
template <size_t LutSize, typename Tpixel = int32_t, typename Tspan = int64_t>
void calculate_general_linear_pixels_avx2(const Tpixel* input, uint32_t* output,
  size_t count, const LinearGradient& gradient, int32_t lower_level,
  int32_t upper_level) {
#if !defined(__AVX2__)
  calculate_general_linear_pixels<LutSize, Tpixel, Tspan>(
    input, output, count, gradient, lower_level, upper_level);
#else
  if constexpr (!std::is_same<Tpixel, int32_t>::value || LutSize != 256) {
    calculate_general_linear_pixels<LutSize, Tpixel, Tspan>(
      input, output, count, gradient, lower_level, upper_level);
    return;
  } else {
    const Tspan level_span = static_cast<Tspan>(upper_level) - lower_level;
    if (lower_level != detail::benchmark_lower_level
        || level_span != static_cast<Tspan>(detail::benchmark_level_span)) {
      calculate_general_linear_pixels<LutSize, Tpixel, Tspan>(
        input, output, count, gradient, lower_level, upper_level);
      return;
    }

    constexpr size_t lanes = 8;
    const size_t vector_count = count - count % lanes;
    for (size_t i = 0; i < vector_count; i += lanes) {
      // Eight scalar indices: clamp, then the reciprocal divide by 7812500,
      // then cap 256 at 255. See general_avx2_index.
      const __m256i index = general_avx2_index(input + i, lower_level, upper_level);

      // Each channel is the scalar floor((intercept + slope * index) / 255).
      // Alpha uses the same steps even when its slope is zero, so a flat
      // channel is not a special case the compiler can delete.
      const __m256i red = general_avx2_channel(index, gradient.red);
      const __m256i green = general_avx2_channel(index, gradient.green);
      const __m256i blue = general_avx2_channel(index, gradient.blue);
      const __m256i alpha = general_avx2_channel(index, gradient.alpha);

      // Pack R, G, B, A from the least significant byte upward. The channel
      // values fit in one byte, so the shifts do not overlap and OR matches
      // the scalar "color |= channel << k".
      __m256i color = red;
      color = _mm256_or_si256(color, _mm256_slli_epi32(green, 8));
      color = _mm256_or_si256(color, _mm256_slli_epi32(blue, 16));
      color = _mm256_or_si256(color, _mm256_slli_epi32(alpha, 24));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + i), color);
    }

    if (vector_count < count) {
      calculate_general_linear_pixels<LutSize, Tpixel, Tspan>(
        input + vector_count, output + vector_count, count - vector_count,
        gradient, lower_level, upper_level);
    }
  }
#endif
}

/**
 * @brief Gather general-gradient colours from a 256-entry LUT with AVX2.
 *
 * The index step matches the scalar lookup. Each lane then loads lut[index],
 * which is the scalar assignment output[i] = lut[index]. Leftover pixels and
 * builds without AVX2 use apply_lut.
 *
 * @tparam LutSize Number of colours in the LUT. The fast path requires 256.
 * @tparam Tpixel Input integer type, defaulting to int32_t.
 * @tparam Tspan Signed integer type used for pixel values and level differences,
 *   defaulting to int64_t.
 *
 * @param input Source pixels.
 * @param output Destination pixels with space for count colours.
 * @param count Number of pixels.
 * @param lut Lookup table containing 256 packed colours.
 * @param lower_level Lower display bound.
 * @param upper_level Upper display bound.
 */
template <size_t LutSize, typename Tpixel = int32_t, typename Tspan = int64_t>
void apply_lut_avx2(const Tpixel* input, uint32_t* output, size_t count,
  const uint32_t* lut, int32_t lower_level, int32_t upper_level) {
#if !defined(__AVX2__)
  apply_lut<LutSize, Tpixel, Tspan>(
    input, output, count, lut, lower_level, upper_level);
#else
  if constexpr (!std::is_same<Tpixel, int32_t>::value || LutSize != 256) {
    apply_lut<LutSize, Tpixel, Tspan>(
      input, output, count, lut, lower_level, upper_level);
    return;
  } else {
    const Tspan level_span = static_cast<Tspan>(upper_level) - lower_level;
    if (lower_level != detail::benchmark_lower_level
        || level_span != static_cast<Tspan>(detail::benchmark_level_span)) {
      apply_lut<LutSize, Tpixel, Tspan>(
        input, output, count, lut, lower_level, upper_level);
      return;
    }

    constexpr size_t lanes = 8;
    const size_t vector_count = count - count % lanes;
    for (size_t i = 0; i < vector_count; i += lanes) {
      // Same indices the scalar lookup would compute.
      const __m256i index = general_avx2_index(input + i, lower_level, upper_level);

      // Scale 4 is sizeof(uint32_t): lane k loads lut[index_k], the scalar
      // gather output[i] = lut[index].
      const __m256i color = _mm256_i32gather_epi32(
        reinterpret_cast<const int*>(lut), index, 4);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + i), color);
    }

    if (vector_count < count) {
      apply_lut<LutSize, Tpixel, Tspan>(
        input + vector_count, output + vector_count, count - vector_count,
        lut, lower_level, upper_level);
    }
  }
#endif
}
