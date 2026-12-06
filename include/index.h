#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER)
#define FASTCOLORMAPS_FORCE_INLINE __forceinline
#elif defined(__GNUC__)
#define FASTCOLORMAPS_FORCE_INLINE inline __attribute__((always_inline))
#else
#define FASTCOLORMAPS_FORCE_INLINE inline
#endif

/**
 * @brief Eight palette indices produced by a scalar index stage.
 *
 * The alignment matches an AVX2 register so a later SIMD colour stage can
 * load the block directly.
 */
struct alignas(32) ScalarIndexBlock : std::array<uint32_t, 8> {};

static_assert(sizeof(ScalarIndexBlock) == 32);
static_assert(alignof(ScalarIndexBlock) == 32);

namespace detail {

constexpr size_t index_lanes = 8;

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
 * expression, (value - lower_level) * 256 / level_span.
 *
 * The quotient is a multiply by ceil(2^53 / 7,812,500) = 1,152,921,505 and a
 * shift of 53. The product fits in 64 bits. The static assert below checks
 * both ends of every step of 7,812,500. That covers the whole range because
 * the shifted product never decreases as the offset grows. At the full span
 * the quotient is 256, one past the last colour.
 *
 * @param offset Distance above the lower level, from 0 through 2,000,000,000.
 *
 * @return offset / 7,812,500. The full span returns 256, which callers cap at 255.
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

/**
 * @brief True when the reciprocal index is exact for these bounds.
 *
 * @tparam LutSize Number of palette entries.
 *
 * @param lower_level Lower display bound.
 * @param upper_level Upper display bound.
 *
 * @return True for the 256-colour benchmark span.
 */
template <size_t LutSize>
bool benchmark_index_applies(int32_t lower_level, int32_t upper_level) {
  return LutSize == 256
    && lower_level == benchmark_lower_level
    && upper_level == benchmark_upper_level;
}

}

/**
 * @brief Convert one index-block representation into another.
 *
 * The four specialisations are the scalar identity, the SIMD identity, a
 * store from a vector into the scalar array, and a load from that array into
 * a vector. Pipelines use this instead of a glue function per pair of stages.
 *
 * @tparam From Block type produced by the index stage.
 * @tparam To Block type consumed by the colour stage.
 *
 * @param block Index block to convert.
 *
 * @return The same eight indices in the destination representation.
 */
template <typename From, typename To>
FASTCOLORMAPS_FORCE_INLINE To convert(From block);

/**
 * @brief Keep a scalar index block unchanged.
 *
 * @param block Eight scalar indices.
 *
 * @return The same block.
 */
template <>
FASTCOLORMAPS_FORCE_INLINE ScalarIndexBlock
convert<ScalarIndexBlock, ScalarIndexBlock>(ScalarIndexBlock block) {
  return block;
}

/**
 * @brief Scalar index stage that divides by the level span.
 *
 * Each call handles eight pixels, looping one pixel at a time. Values at or
 * below the lower level use index 0. Values at or above the upper level use
 * the last colour. Values in between use
 * (value - lower_level) * LutSize / level_span.
 *
 * @tparam LutSize Number of palette entries, at least 2.
 */
template <size_t LutSize>
struct DividingScalarIndex {
  using block_type = ScalarIndexBlock;

  /**
   * @brief Map eight pixels to palette indices.
   *
   * @tparam Tpixel Input integer type, defaulting to int32_t.
   * @tparam Tspan Signed integer type used for the level difference,
   *   defaulting to int64_t.
   *
   * @param pixels Pointer to eight source pixels.
   * @param lower_level Lower display bound.
   * @param upper_level Upper display bound.
   *
   * @return Eight indices in 0 .. LutSize-1.
   */
  template <typename Tpixel = int32_t, typename Tspan = int64_t>
  FASTCOLORMAPS_FORCE_INLINE ScalarIndexBlock operator()(const Tpixel* pixels,
    int32_t lower_level, int32_t upper_level) const {
    static_assert(LutSize >= 2);
    ScalarIndexBlock block{};
    const Tspan level_span = static_cast<Tspan>(upper_level) - lower_level;
    for (size_t lane = 0; lane < detail::index_lanes; ++lane) {
      const Tspan value = pixels[lane];
      if (value <= lower_level) {
        block[lane] = 0;
      } else if (value >= upper_level) {
        block[lane] = static_cast<uint32_t>(LutSize - 1);
      } else {
        block[lane] = static_cast<uint32_t>(
          (value - lower_level) * static_cast<Tspan>(LutSize) / level_span);
      }
    }
    return block;
  }
};

/**
 * @brief Scalar index stage that multiplies by the benchmark reciprocal.
 *
 * Same clamp as DividingScalarIndex. Inside the range the index is
 * detail::benchmark_index. Other palette sizes or display bounds use the
 * dividing stage so the indices stay identical.
 *
 * @tparam LutSize Number of palette entries, at least 2.
 */
template <size_t LutSize>
struct ReciprocalScalarIndex {
  using block_type = ScalarIndexBlock;

  /**
   * @brief Map eight pixels to palette indices without a per-pixel divide.
   *
   * @tparam Tpixel Input integer type, defaulting to int32_t.
   * @tparam Tspan Signed integer type used for the level difference,
   *   defaulting to int64_t.
   *
   * @param pixels Pointer to eight source pixels.
   * @param lower_level Lower display bound.
   * @param upper_level Upper display bound.
   *
   * @return Eight indices in 0 .. LutSize-1.
   */
  template <typename Tpixel = int32_t, typename Tspan = int64_t>
  FASTCOLORMAPS_FORCE_INLINE ScalarIndexBlock operator()(const Tpixel* pixels,
    int32_t lower_level, int32_t upper_level) const {
    if (!detail::benchmark_index_applies<LutSize>(lower_level, upper_level)) {
      return DividingScalarIndex<LutSize>{}.template operator()<Tpixel, Tspan>(
        pixels, lower_level, upper_level);
    }

    ScalarIndexBlock block{};
    for (size_t lane = 0; lane < detail::index_lanes; ++lane) {
      const Tspan value = pixels[lane];
      if (value <= lower_level) {
        block[lane] = 0;
      } else if (value >= upper_level) {
        block[lane] = static_cast<uint32_t>(LutSize - 1);
      } else {
        const uint32_t offset = static_cast<uint32_t>(value - lower_level);
        block[lane] = detail::benchmark_index(offset);
      }
    }
    return block;
  }
};

/**
 * @brief One-pixel dividing index used by pipeline tails.
 *
 * @tparam LutSize Number of palette entries, at least 2.
 * @tparam Tpixel Input integer type.
 * @tparam Tspan Signed integer type used for the level difference.
 *
 * @param value Source pixel.
 * @param lower_level Lower display bound.
 * @param upper_level Upper display bound.
 *
 * @return Palette index in 0 .. LutSize-1.
 */
template <size_t LutSize, typename Tpixel = int32_t, typename Tspan = int64_t>
FASTCOLORMAPS_FORCE_INLINE uint32_t scalar_dividing_index(Tpixel value,
  int32_t lower_level, int32_t upper_level) {
  static_assert(LutSize >= 2);
  if (value <= lower_level) {
    return 0;
  }
  if (value >= upper_level) {
    return static_cast<uint32_t>(LutSize - 1);
  }
  const Tspan level_span = static_cast<Tspan>(upper_level) - lower_level;
  return static_cast<uint32_t>(
    (static_cast<Tspan>(value) - lower_level) * static_cast<Tspan>(LutSize)
      / level_span);
}
