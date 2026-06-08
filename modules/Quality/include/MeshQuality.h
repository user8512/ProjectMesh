#pragma once

#include "MeshBlock.h"

#include <cstdint>
#include <vector>

namespace meshblock::quality {

struct HexQualityResult {
    std::vector<float> values;
    std::vector<float> colorValues;
    float minValue = 0.0f;
    float maxValue = 0.0f;
    double meanValue = 0.0;
    uint32_t invertedCount = 0;
    uint32_t degenerateCount = 0;
};

using ScaledJacobianResult = HexQualityResult;

HexQualityResult computeScaledJacobianCpu(const std::vector<Vec3>& positions,
                                          const std::vector<MeshBlock::Hex>& cells);
HexQualityResult computeScaledJacobianGpu(const std::vector<Vec3>& positions,
                                          const std::vector<MeshBlock::Hex>& cells);
HexQualityResult computeAspectRatioCpu(const std::vector<Vec3>& positions,
                                       const std::vector<MeshBlock::Hex>& cells);
HexQualityResult computeAspectRatioGpu(const std::vector<Vec3>& positions,
                                       const std::vector<MeshBlock::Hex>& cells);
HexQualityResult computeSkewnessCpu(const std::vector<Vec3>& positions,
                                    const std::vector<MeshBlock::Hex>& cells);
HexQualityResult computeSkewnessGpu(const std::vector<Vec3>& positions,
                                    const std::vector<MeshBlock::Hex>& cells);

} // namespace meshblock::quality
