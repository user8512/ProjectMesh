#pragma once

#include "MeshBlock.h"

#include <cstdint>
#include <vector>

namespace meshblock {

std::vector<Vec3> laplacianSmoothCudaBlock(const MeshBlock& block,
                                           const std::vector<uint8_t>& globalBoundary,
                                           float lambda,
                                           bool preserveBoundary);

} // namespace meshblock
