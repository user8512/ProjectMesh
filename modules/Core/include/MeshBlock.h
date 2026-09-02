#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace meshblock {

struct MeshBlockDeviceConnectivity;

// 项目统一使用 3 * float 表示三维点坐标，降低大规模细分的主机/GPU内存占用。
using Vec3 = Eigen::Vector3f;

// MeshBlockStats 是运行时统计信息，主要用于测试、日志和结果检查。
struct MeshBlockStats {
    uint32_t numVerts = 0;
    uint32_t numEdges = 0;
    uint32_t numFaces = 0;
    uint32_t numCells = 0;

    uint32_t boundaryVerts = 0;
    uint32_t boundaryEdges = 0;
    uint32_t boundaryFaces = 0;
    uint32_t nonManifoldFaces = 0;
    uint32_t duplicateCellVerts = 0;
    uint32_t invalidFaceOrientation = 0;
    uint32_t sharedFaceOrientationConflicts = 0;
    uint32_t coreCells = 0;
    uint32_t ribbonCells = 0;
};

struct MeshBlockBuildTiming {
    double totalConnectivityMs = 0.0;
    double connectivityInputUploadMs = 0.0;
    double localEntityConstructionMs = 0.0;
    double topDownHostMaterializeMs = 0.0;
    double tcscConstructionMs = 0.0;
};

// MeshBlock 表示一个局部六面体网格块。
//
// 当前工程约定：
// 1. 一个 MeshBlock 内部维护局部顶点和局部 hex cell。
// 2. cell 排列为 core cells 在前，ribbon cells 在后。
// 3. buildFromHexes() 会同时构建 TCSR(top-down) 与 TCSC(bottom-up)。
// 4. globalVertIds/globalCellIds 记录局部编号到原始全局编号的映射。
class MeshBlock {
public:
    using Index = uint32_t;
    using EncodedIndex = int32_t;
    using Hex = std::array<Index, 8>;
    using EdgeVerts = std::array<Index, 2>;

    MeshBlock() = default;
    explicit MeshBlock(const std::string& meshFileName);

    void loadMeshFile(const std::string& meshFileName);
    void saveMeshFile(const std::string& meshFileName) const;
    void saveCellLabelsFile(const std::string& labelFileName) const;
    void buildFromHexes(std::vector<Vec3> verts, std::vector<Hex> hexes);
    void buildFromHexes(std::vector<Vec3> verts, std::vector<Hex> hexes, std::vector<Vec3> centroids);
    void buildFromHexesForGpuCompute(std::vector<Vec3> verts,
                                      std::vector<Hex> hexes,
                                      std::vector<Vec3> centroids);
    void buildFromHexesForGpuComputeDirect(std::vector<Vec3> verts,
                                           std::vector<Hex> hexes);
    void buildFromHexesForGpuComputeDirect(std::vector<Vec3> verts,
                                           std::vector<Hex> hexes,
                                           std::vector<Vec3> centroids);
    MeshBlock catmullClarkSubdivideCpu() const;
    MeshBlock catmullClarkSubdivideGpu() const;
    void clear();

    MeshBlockStats stats() const;
    void printSummary() const;

    static EncodedIndex encode(Index index, bool positive);
    static Index decodeIndex(EncodedIndex encoded);
    static int decodeSign(EncodedIndex encoded);

    const std::vector<Vec3>& positions() const { return vertsPos; }
    const std::vector<Hex>& cells() const { return cellVerts; }

    // 几何数据：局部顶点坐标。
    std::vector<Vec3> vertsPos;

    // 局部六面体单元，每个 Hex 记录 8 个局部顶点编号。
    std::vector<Hex> cellVerts;

    // 每个局部 cell 的体心坐标，顺序与 cellVerts 一致。
    // 分块后 core cells 在前、ribbon cells 在后，因此这里也保持同样顺序。
    std::vector<Vec3> cellCentroids;

    // 分块元数据。coreCellCount 之前的 cell 属于当前块，之后的是 ribbon。
    Index blockId = 0;
    Index coreCellCount = 0;
    std::vector<Index> globalVertIds;
    std::vector<Index> globalCellIds;

    // TCSR：top-down 边界算子。
    // edgeVerts: edge -> vertex
    // faceEdges: face -> edge
    // cellFaces: cell -> face
    // EncodedIndex 使用正负号保存相对朝向。
    std::vector<EdgeVerts> edgeVerts;
    std::vector<EncodedIndex> faceEdges;
    std::vector<EncodedIndex> cellFaces;

    // CSR offset 数组。第 i 行的数据范围是 [offset[i], offset[i + 1])。
    std::vector<Index> edgeVertsOffset;
    std::vector<Index> faceEdgesOffset;
    std::vector<Index> cellFacesOffset;

    // 每行非零元素个数，便于后续 GPU 端或调试端直接读取。
    std::vector<Index> edgeNums;
    std::vector<Index> faceEdgesNums;
    std::vector<Index> cellFacesNums;

    // TCSC：bottom-up 余边界算子。
    // vertEdges: vertex -> edge
    // edgeFaces: edge -> face
    // faceCells: face -> cell
    std::vector<EncodedIndex> vertEdges;
    std::vector<EncodedIndex> edgeFaces;
    std::vector<EncodedIndex> faceCells;

    std::vector<Index> vertEdgesOffset;
    std::vector<Index> edgeFacesOffset;
    std::vector<Index> faceCellsOffset;

    std::vector<Index> vertEdgesNums;
    std::vector<Index> edgeFacesNums;
    std::vector<Index> faceCellsNums;

    // 表面标记。face 只有一个 incident cell 时为边界面。
    std::vector<bool> vertOnSurf;
    std::vector<bool> edgeOnSurf;
    std::vector<bool> faceOnSurf;

    // CUDA-only device-resident connectivity cache. Host fields above remain
    // the canonical/debug representation; CUDA subdivision consumes this cache
    // when available to avoid downloading TCSR/TCSC and uploading it again.
    std::shared_ptr<MeshBlockDeviceConnectivity> deviceConnectivity;
    MeshBlockBuildTiming lastBuildTiming;

    // 构建阶段记录的基础合法性计数，用于快速发现输入网格或朝向问题。
    uint32_t duplicateCellVerts = 0;
    uint32_t invalidFaceOrientation = 0;
    uint32_t sharedFaceOrientationConflicts = 0;

private:
    // CPU 默认快路径：使用哈希表合并 edge/face，适合当前测试和普通 CPU 构建。
    void buildConnectivityCpuHash();
};

} // namespace meshblock
