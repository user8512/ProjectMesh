#pragma once

#include "MeshBlock.h"

#include <vector>

namespace meshblock {

std::vector<Vec3> computeHexCentroidsCuda(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells);

} // namespace meshblock
