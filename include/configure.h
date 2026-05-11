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

// Default cluster count. Command-line arguments override this value.
inline constexpr uint32_t CONFIG_DEFAULT_CLUSTER_COUNT = 4;

// Whether boundary smoothing refinement is enabled by default.
inline constexpr bool CONFIG_DEFAULT_ENABLE_BOUNDARY_REFINEMENT = true;

// Default number of boundary refinement iterations.
inline constexpr uint32_t CONFIG_DEFAULT_BOUNDARY_REFINEMENT_ITERATIONS = 2;

// Allowed block-size deviation ratio during boundary refinement.
inline constexpr double CONFIG_DEFAULT_BOUNDARY_REFINEMENT_BALANCE_TOLERANCE = 0.45;

} // namespace meshblock
