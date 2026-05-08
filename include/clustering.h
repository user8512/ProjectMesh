#pragma once

#include "MeshBlock.h"

#include <cstdint>
#include <vector>

namespace meshblock {

inline constexpr uint32_t CLUSTERING_DEFAULT_CLUSTER_COUNT = 4;
inline constexpr uint32_t CLUSTERING_DEFAULT_MAX_ITERATIONS = 25;

enum class PartitionMethod {
    AabbTree,
    ConstrainedGrowth
};

struct ClusteringParams {
    PartitionMethod partitionMethod = PartitionMethod::AabbTree;
    uint32_t clusterCount = CLUSTERING_DEFAULT_CLUSTER_COUNT;
    uint32_t maxIterations = CLUSTERING_DEFAULT_MAX_ITERATIONS;
    double alpha = 1.0;  // seed distance
    double beta = 5.0;   // boundary consistency
    double gamma = 3.0;  // tip penalty
    double lambda = 1.0; // normalized bounding-box growth
    double bboxAspectWeight = 0.1;
    double lowerCapacityRatio = 0.85;
    double upperCapacityRatio = 1.15;
    bool enableDeficitRoundRobin = true;
    uint32_t deficitGrowBatch = 1;
    bool enablePostBalance = true;
    uint32_t maxPostBalanceIterations = 8;
    uint32_t maxConnectivityCheckVisits = 2048;
    double postBalanceTransferRatio = 0.02;
    uint32_t minTransferTargetContact = 2;
    double maxTransferAspectRatio = 4.0;
    double transferContactWeight = 3.0;
};

std::vector<MeshBlock> buildClusteredMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

std::vector<uint32_t> kMeansClusterHexCentroids(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

std::vector<uint32_t> aabbTreePartitionHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

std::vector<uint32_t> constrainedGrowthClusterHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

} // namespace meshblock
