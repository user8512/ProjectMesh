#pragma once

#include "MeshBlock.h"
#include "configure.h"

#include <cstdint>
#include <vector>

namespace meshblock {

struct ClusteringParams {
    uint32_t clusterCount = CONFIG_DEFAULT_CLUSTER_COUNT;
    uint32_t targetCellsPerCluster = CONFIG_DEFAULT_TARGET_CELLS_PER_CLUSTER;
    uint32_t singleBlockFastPathMaxCells = CONFIG_DEFAULT_SINGLE_BLOCK_FAST_PATH_MAX_CELLS;
    bool enableBoundaryRefinement = CONFIG_DEFAULT_ENABLE_BOUNDARY_REFINEMENT;
    bool enforceConnected = CONFIG_DEFAULT_ENFORCE_CONNECTED_CLUSTERS;
    uint32_t boundaryRefinementIterations = CONFIG_DEFAULT_BOUNDARY_REFINEMENT_ITERATIONS;
    double boundaryRefinementBalanceTolerance = CONFIG_DEFAULT_BOUNDARY_REFINEMENT_BALANCE_TOLERANCE;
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

std::vector<RawMeshBlock> buildClusteredRawMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

std::vector<MeshBlock> buildClusteredMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

std::vector<uint32_t> aabbTreePartitionHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

} // namespace meshblock
