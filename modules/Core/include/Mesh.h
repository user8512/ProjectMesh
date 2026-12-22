#pragma once

#include "MeshBlock.h"
#include "MeshBlockSubdivision.h"
#include "clustering.h"

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace meshblock {

struct MeshSubdivisionWithBoundary;

struct MeshSubdivisionTiming {
    double totalMs = 0.0;
    double buildGlobalIndexMs = 0.0;
    double computeCellCentroidsMs = 0.0;
    double aabbClusteringMs = 0.0;
    double buildBlocksMs = 0.0;
    double coreListBuildMs = 0.0;
    double vertexCellAdjacencyMs = 0.0;
    double rawBlockPackingMs = 0.0;
    double connectivityInputUploadMs = 0.0;
    double localEntityConstructionMs = 0.0;
    double topDownHostMaterializeMs = 0.0;
    double tcscConstructionMs = 0.0;
    double totalConnectivityMs = 0.0;
    double afterBlockBuildToFinishMs = 0.0;
    MeshBlockSubdivisionTiming blocks;
    double mergeDedupMs = 0.0;
    double finalRawAssemblyMs = 0.0;
    uint32_t processedBlocks = 0;
    uint32_t pipelineDepth = 0;
    uint64_t localCells = 0;
    uint64_t largestLocalCells = 0;
    void recordDomain(uint64_t cells) {
        localCells += cells;
        if (cells > largestLocalCells) largestLocalCells = cells;
    }
};

struct MeshSmoothingTiming {
    double totalMs = 0.0;
    double buildBoundaryMs = 0.0;
    double computeCellCentroidsMs = 0.0;
    double aabbClusteringMs = 0.0;
    double buildBlocksMs = 0.0;
    double smoothMs = 0.0;
    double mergeMs = 0.0;
    uint32_t processedBlocks = 0;
    uint32_t iterations = 0;
};

// 全局体网格容器。
//
// 主存储形式始终是“点坐标 + 六面体顶点索引”，与 .mesh 文件结构一致，
// 便于输出、可视化和传给前端。MeshBlock/TCSR/TCSC 只作为计算阶段的
// 临时局部结构存在，不长期挂在 Mesh 上。
class Mesh {
public:
    Mesh() = default;
    explicit Mesh(const std::filesystem::path& meshFileName, const ClusteringParams& params = {});
    Mesh(std::vector<Vec3> positions,
         std::vector<MeshBlock::Hex> cells,
         const ClusteringParams& params = {});

    void loadMeshFile(const std::filesystem::path& meshFileName, const ClusteringParams& params = {});
    void setClusteringParams(const ClusteringParams& params);
    double precomputeGlobalIds();
    void saveMeshFile(const std::filesystem::path& meshFileName) const;
    void saveBlocks(const std::string& outputDirectory,
                    const std::string& prefix = "block") const;
    Mesh catmullClarkSubdivideGpu() const;
    Mesh catmullClarkSubdivideGpu(MeshSubdivisionTiming* timing) const;
    Mesh catmullClarkSubdivideGpu(uint32_t levels, std::vector<MeshSubdivisionTiming>* timings = nullptr) const;
    Mesh catmullClarkSubdivideGpu(std::vector<RawMeshBlock> rawBlocks,
                                  MeshSubdivisionTiming* timing) const;
    MeshSubdivisionWithBoundary catmullClarkSubdivideGpuWithBoundary(MeshSubdivisionTiming* timing = nullptr) const;
    std::vector<uint8_t> boundaryVertexFlags() const;
    Mesh laplacianSmoothGpu(uint32_t iterations = 1,
                            float lambda = 0.5f,
                            bool preserveBoundary = true,
                            MeshSmoothingTiming* timing = nullptr) const;
    Mesh caeOptimizeGpu(uint32_t iterations = 1,
                        float lambda = 0.5f,
                        bool preserveBoundary = true,
                        MeshSmoothingTiming* timing = nullptr) const;
    void clear();
    void printSummary() const;

    const std::vector<Vec3>& positions() const { return verts; }
    const std::vector<MeshBlock::Hex>& cells() const { return hexes; }

private:
    std::vector<Vec3> verts;
    std::vector<MeshBlock::Hex> hexes;
    ClusteringParams clusteringParams;
    std::shared_ptr<void> globalSubdivisionIndex;

    // 顶层 CC 体细分实现：
    // 1. 根据 ClusteringParams 自动生成 RawMeshBlock。
    // 2. 单 block 且无 ribbon 时直接返回局部细分结果，跳过 global id 合并。
    // 3. 多 block 时逐块构建 TCSR/TCSC 并细分，再按全局 edge/face/cell slot 合并。
    Mesh catmullClarkSubdivideImpl(MeshSubdivisionTiming* timing,
                                   std::vector<RawMeshBlock>* precomputedBlocks = nullptr,
                                   std::vector<std::array<uint32_t, 4>>* boundaryFaces = nullptr) const;
};

struct MeshSubdivisionWithBoundary {
    Mesh mesh;
    std::vector<std::array<uint32_t, 4>> boundaryFaces;
};

} // namespace meshblock
