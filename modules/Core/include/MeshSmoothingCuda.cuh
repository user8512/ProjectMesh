#pragma once

#include "MeshBlock.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace meshblock {

struct MeshSmoothingDeviceBoundary;

std::shared_ptr<MeshSmoothingDeviceBoundary> uploadSmoothingBoundaryMask(
    const std::vector<uint8_t>& globalBoundary);

std::vector<Vec3> laplacianSmoothCudaBlock(const MeshBlock& block,
                                           const std::vector<uint8_t>& globalBoundary,
                                           float lambda,
                                           bool preserveBoundary);

std::vector<Vec3> laplacianSmoothCudaBlock(const MeshBlock& block,
                                           const std::shared_ptr<MeshSmoothingDeviceBoundary>& deviceBoundary,
                                           uint32_t globalBoundaryCount,
                                           float lambda,
                                           bool preserveBoundary);

} // namespace meshblock
