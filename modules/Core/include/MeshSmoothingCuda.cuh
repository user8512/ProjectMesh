#pragma once

#include "MeshBlock.h"

#include <cstdint>
#include <vector>

namespace meshblock {

std::vector<Vec3> laplacianSmoothCudaBlock(const MeshBlock& block,
                                           const std::vector<uint8_t>& globalBoundary,
                                           float lambda,
                                           bool preserveBoundary);

std::vector<Vec3> caeOptimizeCudaBlock(const MeshBlock& block,
                                       const std::vector<uint8_t>& globalBoundary,
                                       const std::vector<uint32_t>& incidentOffsets,
                                       const std::vector<uint32_t>& incidentIndices,
                                       float lambda,
                                       bool preserveBoundary);

} // namespace meshblock
