#pragma once

#include "colour_simd.h"
#include "index_simd.h"

/**
 * @brief Run an index stage into a colour stage over a whole image.
 *
 * Blocks of eight pixels go through the index stage, then convert<> into the
 * colour stage's native index type, then the colour stage. A shorter tail
 * uses the colour stage's scalar tail.
 *
 * @tparam Tindex Index stage. Its block_type is the native index block.
 * @tparam Tcolour Colour stage. Its index_type is the block it consumes.
 */
template <typename Tindex, typename Tcolour>
struct pipeline {
  Tindex index_stage;
  Tcolour colour_stage;

  /**
   * @brief Colour count pixels.
   *
   * @param input Source pixels.
   * @param output Destination colours, with space for count pixels.
   * @param count Number of pixels.
   * @param lower_level Lower display bound.
   * @param upper_level Upper display bound.
   */
  FASTCOLORMAPS_FORCE_INLINE void operator()(const int32_t* input,
    uint32_t* output, size_t count, int32_t lower_level,
    int32_t upper_level) const {
    const size_t aligned = count - count % detail::index_lanes;
    for (size_t i = 0; i < aligned; i += detail::index_lanes) {
      const auto raw = index_stage(input + i, lower_level, upper_level);
      const auto indices = convert<typename Tindex::block_type,
        typename Tcolour::index_type>(raw);
      colour_stage(indices, output + i);
    }
    if (aligned < count) {
      colour_stage.tail(input + aligned, output + aligned, count - aligned,
        lower_level, upper_level);
    }
  }
};
