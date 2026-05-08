#pragma once

#include "MeshBlock.h"

#include <cstdint>
#include <vector>

namespace meshblock {

inline constexpr uint32_t CLUSTERING_DEFAULT_CLUSTER_COUNT = 4;
inline constexpr uint32_t CLUSTERING_DEFAULT_MAX_ITERATIONS = 25;

struct ClusteringParams {
    uint32_t clusterCount = CLUSTERING_DEFAULT_CLUSTER_COUNT;
    uint32_t maxIterations = CLUSTERING_DEFAULT_MAX_ITERATIONS;
    double alpha = 1.0;  // seed distance
    double beta = 6.0;   // boundary consistency
    double gamma = 4.0;  // tip penalty
    double eta = 1.3;    // dynamic centroid distance
    double lambda = 0.0; // size balance
    double mu = 0.0;     // bounding-box growth
    double lowerCapacityRatio = 0.85;
    double upperCapacityRatio = 1.15;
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

std::vector<uint32_t> constrainedGrowthClusterHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

} // namespace meshblock
