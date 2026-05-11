#pragma once

#include "MeshBlock.h"
#include "configure.h"

#include <cstdint>
#include <vector>

namespace meshblock {

// 当前分块参数。
//
// 现阶段只保留 AABB tree 分割需要的块数量。算法会先按 hex 体心
// 构建空间二叉 AABB 切分，再通过 face adjacency 做单连通修复。
struct ClusteringParams {
    uint32_t clusterCount = CONFIG_DEFAULT_CLUSTER_COUNT;
    uint32_t targetCellsPerCluster = CONFIG_DEFAULT_TARGET_CELLS_PER_CLUSTER;
    bool enableBoundaryRefinement = CONFIG_DEFAULT_ENABLE_BOUNDARY_REFINEMENT;
    uint32_t boundaryRefinementIterations = CONFIG_DEFAULT_BOUNDARY_REFINEMENT_ITERATIONS;
    double boundaryRefinementBalanceTolerance = CONFIG_DEFAULT_BOUNDARY_REFINEMENT_BALANCE_TOLERANCE;
};

// 读取全局 hex 网格后，直接生成带 ribbon 的 MeshBlock 列表。
std::vector<MeshBlock> buildClusteredMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

// AABB tree 分割入口。
//
// 返回每个输入 cell 的 block label。分割步骤：
// 1. 计算每个 hex 的体心。
// 2. 对体心集合递归执行最长轴中位数切分。
// 3. 基于共享面邻接图修复每个 label 的单连通性。
std::vector<uint32_t> aabbTreePartitionHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params = {});

} // namespace meshblock
