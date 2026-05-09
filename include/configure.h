#pragma once

#include <cstdint>

/*
 * 项目级配置集中放在这里。
 *
 * CUDA 开关：
 * - 默认不定义 USE_CUDA，工程走 CPU hash 快路径。
 * - 后续实现 CUDA 后，可以取消下面这一行注释，并在 CMake 中启用 CUDA 编译。
 * - 代码中使用 #ifdef USE_CUDA 分支，避免 CPU 构建依赖 CUDA 工具链。
 */

// #define USE_CUDA

namespace meshblock {

// 默认分块数量。命令行传入块数时会覆盖该值。
inline constexpr uint32_t CONFIG_DEFAULT_CLUSTER_COUNT = 4;

// 是否默认启用边界平滑 refinement。
inline constexpr bool CONFIG_DEFAULT_ENABLE_BOUNDARY_REFINEMENT = true;

// 边界 refinement 默认迭代次数。
inline constexpr uint32_t CONFIG_DEFAULT_BOUNDARY_REFINEMENT_ITERATIONS = 2;

// 边界 refinement 中允许的块大小偏差比例。
inline constexpr double CONFIG_DEFAULT_BOUNDARY_REFINEMENT_BALANCE_TOLERANCE = 0.45;

} // namespace meshblock
