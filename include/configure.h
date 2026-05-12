#pragma once

#include <cstdint>

/*
 * Project-wide configuration.
 *
 * CUDA is controlled only by the CMake option:
 *   -DPROJECTMESH_ENABLE_CUDA=ON
 *
 * Do not use legacy ad-hoc CUDA macros. The current CUDA path accelerates only
 * selected kernels; unsupported topology construction stays on the CPU path.
 */

namespace meshblock {

// Default clustering target. A cluster count of 0 means "choose automatically"
// from CONFIG_DEFAULT_TARGET_CELLS_PER_CLUSTER.
inline constexpr uint32_t CONFIG_DEFAULT_CLUSTER_COUNT = 0;
inline constexpr uint32_t CONFIG_DEFAULT_TARGET_CELLS_PER_CLUSTER = 200000;

// In auto mode, meshes up to this size use one block and the single-block
// subdivision fast path. Larger meshes are partitioned to avoid oversized
// TCSR/TCSC construction and peak memory pressure.
inline constexpr uint32_t CONFIG_DEFAULT_SINGLE_BLOCK_FAST_PATH_MAX_CELLS = 2000000;

// Fast CC subdivision path: AABB labels plus vertex-ribbon blocks are enough.
// Connected-label repair and boundary smoothing can be enabled explicitly when
// block shape quality is more important than preprocessing time.
inline constexpr bool CONFIG_DEFAULT_ENABLE_BOUNDARY_REFINEMENT = false;
inline constexpr bool CONFIG_DEFAULT_ENFORCE_CONNECTED_CLUSTERS = false;

// Default number of boundary refinement iterations.
inline constexpr uint32_t CONFIG_DEFAULT_BOUNDARY_REFINEMENT_ITERATIONS = 2;

// Allowed block-size deviation ratio during boundary refinement.
inline constexpr double CONFIG_DEFAULT_BOUNDARY_REFINEMENT_BALANCE_TOLERANCE = 0.45;

} // namespace meshblock
