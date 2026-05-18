#pragma once

#include "MeshBlock.h"

#include <cstdint>
#include <vector>

namespace meshblock::quality {

struct ScaledJacobianResult {
    std::vector<float> values;
    float minValue = 0.0f;
    float maxValue = 0.0f;
    double meanValue = 0.0;
    uint32_t invertedCount = 0;
    uint32_t degenerateCount = 0;
};

ScaledJacobianResult computeScaledJacobianCpu(const std::vector<Vec3>& positions,
                                              const std::vector<MeshBlock::Hex>& cells);
ScaledJacobianResult computeScaledJacobianGpu(const std::vector<Vec3>& positions,
                                              const std::vector<MeshBlock::Hex>& cells);

} // namespace meshblock::quality
