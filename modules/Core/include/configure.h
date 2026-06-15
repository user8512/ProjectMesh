#pragma once

#include <cstdint>

/*
 * 项目级默认参数。
 *
 * CUDA 只由 CMake 选项控制：
 *   -DPROJECTMESH_ENABLE_CUDA=ON
 *
 * 运行时算法默认使用“完整网格点+六面体索引”作为主表示，只在细分等计算
 * 需要局部拓扑时临时构建 MeshBlock/TCSR/TCSC。
 */

namespace meshblock {

// clusterCount=0 表示自动策略：
// 小/中等网格走单 block fast path；超大网格按 targetCellsPerCluster 分块。
inline constexpr uint32_t CONFIG_DEFAULT_CLUSTER_COUNT = 0;
inline constexpr uint32_t CONFIG_DEFAULT_TARGET_CELLS_PER_CLUSTER = 200000;

// auto 模式下，小于等于该体单元数量时不分块，直接走单 block 细分 fast path。
// 超过该阈值时继续分块，避免单个超大 TCSR/TCSC 构建导致时间和内存失控。
inline constexpr uint32_t CONFIG_DEFAULT_SINGLE_BLOCK_FAST_PATH_MAX_CELLS = 2000000;

// 默认关闭较重的连通修复和边界平滑；当前目标是交互编辑中的最短总耗时。
// 如果更关心 block 形状质量，可在 ClusteringParams 或命令行中显式开启。
inline constexpr bool CONFIG_DEFAULT_ENABLE_BOUNDARY_REFINEMENT = false;
inline constexpr bool CONFIG_DEFAULT_ENFORCE_CONNECTED_CLUSTERS = false;

// Default partitioning policy for multi-block subdivision.
// 0 = legacy AABB centroid split, 1 = topology-aware K-means seeded region growing,
// 2 = basic geometric K-means for timing/quality comparisons.
inline constexpr uint32_t CONFIG_DEFAULT_PARTITION_METHOD = 1;

// Topology-aware K-means partitioning defaults. The K-means stage is used only
// to choose geometric seeds; graph growth produces the final connected labels.
inline constexpr uint32_t CONFIG_DEFAULT_KMEANS_ITERATIONS = 8;
inline constexpr uint32_t CONFIG_DEFAULT_KMEANS_SAMPLE_CELLS = 200000;
inline constexpr double CONFIG_DEFAULT_KMEANS_CONVERGENCE_RELATIVE_EPSILON = 1.0e-4;
inline constexpr double CONFIG_DEFAULT_PARTITION_WEIGHT_SEED = 1.0;
inline constexpr double CONFIG_DEFAULT_PARTITION_WEIGHT_BOUNDARY = 6.0;
inline constexpr double CONFIG_DEFAULT_PARTITION_WEIGHT_TIP = 4.0;
inline constexpr double CONFIG_DEFAULT_PARTITION_WEIGHT_CENTROID = 1.3;
inline constexpr double CONFIG_DEFAULT_PARTITION_WEIGHT_SIZE = 6.0;

// Default number of boundary refinement iterations.
inline constexpr uint32_t CONFIG_DEFAULT_BOUNDARY_REFINEMENT_ITERATIONS = 2;

// Allowed block-size deviation ratio during boundary refinement.
inline constexpr double CONFIG_DEFAULT_BOUNDARY_REFINEMENT_BALANCE_TOLERANCE = 0.45;

} // namespace meshblock
