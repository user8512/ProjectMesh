#pragma once

#include "MeshBlock.h"

#include <cstdint>
#include <vector>

namespace meshblock {

inline constexpr uint32_t CLUSTERING_DEFAULT_CLUSTER_COUNT = 4;

struct ClusteringParams {
    uint32_t clusterCount = CLUSTERING_DEFAULT_CLUSTER_COUNT;
};

std::vector<MeshBlock> buildClusteredMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

std::vector<uint32_t> aabbTreePartitionHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

} // namespace meshblock
