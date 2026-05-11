#pragma once

#include "MeshBlock.h"
#include "MeshBlockSubdivision.h"
#include "clustering.h"

#include <string>
#include <vector>

namespace meshblock {

struct MeshSubdivisionTiming {
    double totalMs = 0.0;
    MeshBlockSubdivisionTiming blocks;
    double mergeDedupMs = 0.0;
    double finalBuildTcsrTcscMs = 0.0;
    uint32_t processedBlocks = 0;
};

// Mesh 是整个输入网格的轻量容器。
//
// source 保存完整网格对应的 MeshBlock；blocks 保存 AABB 分割后
// 每个局部块对应的 MeshBlock。大部分拓扑数据仍由 MeshBlock 维护。
class Mesh {
public:
    Mesh() = default;
    explicit Mesh(const std::string& meshFileName, const ClusteringParams& params = {});
    Mesh(MeshBlock sourceBlock, std::vector<MeshBlock> meshBlocks);

    void loadMeshFile(const std::string& meshFileName, const ClusteringParams& params = {});
    void saveMeshFile(const std::string& meshFileName) const;
    void saveBlocks(const std::string& outputDirectory,
                    const std::string& prefix = "block") const;
    Mesh catmullClarkSubdivideCpu() const;
    Mesh catmullClarkSubdivideGpu() const;
    Mesh catmullClarkSubdivideCpu(MeshSubdivisionTiming* timing) const;
    Mesh catmullClarkSubdivideGpu(MeshSubdivisionTiming* timing) const;
    void clear();
    void printSummary() const;

    const MeshBlock& sourceBlock() const { return source; }
    const std::vector<MeshBlock>& meshBlocks() const { return blocks; }

private:
    // 完整输入网格，用于全局 IO、验证和输出 output.mesh。
    MeshBlock source;

    // 分块后的局部 MeshBlock。每个 block 自带 core/ribbon 信息。
    std::vector<MeshBlock> blocks;

    Mesh catmullClarkSubdivideImpl(bool useGpu, MeshSubdivisionTiming* timing) const;
};

} // namespace meshblock
