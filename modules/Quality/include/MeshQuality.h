#pragma once

#include "MeshBlock.h"

#include <cstdint>
#include <vector>

namespace meshblock::quality {

struct HexQualityResult {
    // values are normalized for display: 1 is good/blue, 0 is poor/yellow.
    std::vector<float> values;
    // rawValues keep the metric's native units for statistics and UI text.
    std::vector<float> rawValues;
    float minValue = 0.0f;
    float maxValue = 0.0f;
    double meanValue = 0.0;
    uint32_t invertedCount = 0;
    uint32_t degenerateCount = 0;
};

using ScaledJacobianResult = HexQualityResult;
using AspectRatioResult = HexQualityResult;
using SkewnessResult = HexQualityResult;

ScaledJacobianResult computeScaledJacobianCpu(const std::vector<Vec3>& positions,
                                              const std::vector<MeshBlock::Hex>& cells);
ScaledJacobianResult computeScaledJacobianGpu(const std::vector<Vec3>& positions,
                                              const std::vector<MeshBlock::Hex>& cells);
AspectRatioResult computeAspectRatioCpu(const std::vector<Vec3>& positions,
                                        const std::vector<MeshBlock::Hex>& cells);
AspectRatioResult computeAspectRatioGpu(const std::vector<Vec3>& positions,
                                        const std::vector<MeshBlock::Hex>& cells);
SkewnessResult computeSkewnessCpu(const std::vector<Vec3>& positions,
                                  const std::vector<MeshBlock::Hex>& cells);
SkewnessResult computeSkewnessGpu(const std::vector<Vec3>& positions,
                                  const std::vector<MeshBlock::Hex>& cells);

} // namespace meshblock::quality
