#pragma once

#include "MeshBlock.h"
#include "configure.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace meshblock {

enum class BlockPartitionMethod : uint32_t {
    Aabb = 0,
    TopologyAwareKMeans = 1,
    BasicKMeans = 2,
    TopologyRepair = 3,
};

struct ClusteringParams {
    // clusterCount > 0 时使用显式块数；clusterCount == 0 时使用自动策略。
    uint32_t clusterCount = CONFIG_DEFAULT_CLUSTER_COUNT;

    // 自动分块时每个 block 的目标 core cell 数。
    uint32_t targetCellsPerCluster = CONFIG_DEFAULT_TARGET_CELLS_PER_CLUSTER;

    // 自动策略中，低于该规模直接使用单 block fast path。
    uint32_t singleBlockFastPathMaxCells = CONFIG_DEFAULT_SINGLE_BLOCK_FAST_PATH_MAX_CELLS;

    // 这两个开关默认关闭以降低交互路径耗时；需要更规整 block 时再开启。
    bool enableBoundaryRefinement = CONFIG_DEFAULT_ENABLE_BOUNDARY_REFINEMENT;
    bool enforceConnected = CONFIG_DEFAULT_ENFORCE_CONNECTED_CLUSTERS;
    uint32_t boundaryRefinementIterations = CONFIG_DEFAULT_BOUNDARY_REFINEMENT_ITERATIONS;
    double boundaryRefinementBalanceTolerance = CONFIG_DEFAULT_BOUNDARY_REFINEMENT_BALANCE_TOLERANCE;

    BlockPartitionMethod partitionMethod =
        static_cast<BlockPartitionMethod>(CONFIG_DEFAULT_PARTITION_METHOD);
    uint32_t kmeansIterations = CONFIG_DEFAULT_KMEANS_ITERATIONS;
    uint32_t kmeansSampleCells = CONFIG_DEFAULT_KMEANS_SAMPLE_CELLS;
    double kmeansConvergenceRelativeEpsilon = CONFIG_DEFAULT_KMEANS_CONVERGENCE_RELATIVE_EPSILON;
    double partitionSeedWeight = CONFIG_DEFAULT_PARTITION_WEIGHT_SEED;
    double partitionBoundaryWeight = CONFIG_DEFAULT_PARTITION_WEIGHT_BOUNDARY;
    double partitionTipWeight = CONFIG_DEFAULT_PARTITION_WEIGHT_TIP;
    double partitionCentroidWeight = CONFIG_DEFAULT_PARTITION_WEIGHT_CENTROID;
    double partitionSizeWeight = CONFIG_DEFAULT_PARTITION_WEIGHT_SIZE;
};

// Raw block produced by clustering. It keeps only local geometry/topology and
// global id maps. Connectivity is built by the algorithm that consumes it.
struct RawMeshBlock {
    uint32_t blockId = 0;
    uint32_t coreCellCount = 0;
    std::vector<Vec3> verts;
    std::vector<MeshBlock::Hex> cells;
    std::vector<Vec3> cellCentroids;
    std::vector<uint32_t> globalVertIds;
    std::vector<uint32_t> globalCellIds;
};

struct ClusteredMeshBlockBuildTiming {
    double totalMs = 0.0;
    double computeCellCentroidsMs = 0.0;
    double aabbClusteringMs = 0.0;
    double buildBlockStructuresMs = 0.0;
    double buildMeshBlocksMs = 0.0;
};

struct ClusteredMeshBlockBuildResult {
    std::vector<MeshBlock> blocks;
    ClusteredMeshBlockBuildTiming timing;
};

std::vector<RawMeshBlock> buildClusteredRawMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

// Compute topology-aware labels directly, independent of environment overrides.
std::vector<uint32_t> topologyAwarePartitionHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

uint32_t effectiveClusterCount(std::size_t cellCount, const ClusteringParams& params = {});

std::vector<MeshBlock> buildClusteredMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

ClusteredMeshBlockBuildResult buildClusteredMeshBlocksWithTiming(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

ClusteredMeshBlockBuildTiming buildClusteredMeshBlocksStreaming(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params,
    const std::function<void(MeshBlock&&)>& onBlockReady);

std::vector<uint32_t> aabbTreePartitionHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

} // namespace meshblock
