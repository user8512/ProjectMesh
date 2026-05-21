#pragma once

#include "MeshBlock.h"

#include <chrono>

namespace meshblock {

struct MeshBlockSubdivisionResult {
    std::vector<Vec3> verts;
    std::vector<MeshBlock::Hex> cells;
    uint32_t coreCellCount = 0;
};

struct MeshBlockSubdivisionTiming {
    double totalMs = 0.0;
    double pointComputeMs = 0.0;
    double childTopologyMs = 0.0;
    double gpuDownloadMs = 0.0;
    double buildTcsrTcscMs = 0.0;
    double localGlobalRemapMs = 0.0;
    std::chrono::steady_clock::time_point pointComputeBeginTime{};
    std::chrono::steady_clock::time_point pointComputeEndTime{};

    void add(const MeshBlockSubdivisionTiming& other) {
        totalMs += other.totalMs;
        pointComputeMs += other.pointComputeMs;
        childTopologyMs += other.childTopologyMs;
        gpuDownloadMs += other.gpuDownloadMs;
    }
};

// 单个 MeshBlock 上的 Catmull-Clark 体细分。
//
// Cpu/GpuRaw 返回“点坐标 + child hex 顶点索引”，不再为细分结果继续构建
// TCSR/TCSC；顶层 Mesh 合并时只需要 raw 表示。非 Raw 版本保留给需要
// 继续在 MeshBlock 上做局部拓扑计算的调用者。
MeshBlock catmullClarkSubdivideCpu(const MeshBlock& block);
MeshBlock catmullClarkSubdivideGpu(const MeshBlock& block);
MeshBlock catmullClarkSubdivideCpu(const MeshBlock& block, MeshBlockSubdivisionTiming* timing);
MeshBlock catmullClarkSubdivideGpu(const MeshBlock& block, MeshBlockSubdivisionTiming* timing);
MeshBlockSubdivisionResult catmullClarkSubdivideCpuRaw(const MeshBlock& block,
                                                       MeshBlockSubdivisionTiming* timing);
MeshBlockSubdivisionResult catmullClarkSubdivideGpuRaw(const MeshBlock& block,
                                                       MeshBlockSubdivisionTiming* timing);
MeshBlockSubdivisionResult catmullClarkSubdivideGpuRawWithGlobalCells(
    const MeshBlock& block,
    const std::vector<uint32_t>& localToGlobal,
    MeshBlockSubdivisionTiming* timing);

} // namespace meshblock
