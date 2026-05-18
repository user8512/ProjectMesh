#pragma once

#include "MeshQuality.h"

namespace meshblock::quality {

ScaledJacobianResult computeScaledJacobianCuda(const std::vector<Vec3>& positions,
                                               const std::vector<MeshBlock::Hex>& cells);

} // namespace meshblock::quality
