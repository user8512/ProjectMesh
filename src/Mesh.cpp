#include "Mesh.h"
#include "MeshBlockSubdivision.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <utility>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

namespace meshblock {
namespace {

double elapsedMs(std::chrono::steady_clock::time_point begin,
                 std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

// 轻量目录创建工具，避免在旧 MinGW 环境中依赖 std::filesystem。
void makeDirectory(const std::string& path) {
    if (path.empty()) {
        return;
    }

#ifdef _WIN32
    const int result = _mkdir(path.c_str());
#else
    const int result = mkdir(path.c_str(), 0755);
#endif

    if (result != 0 && errno != EEXIST) {
        throw std::runtime_error("Failed to create directory: " + path);
    }
}

// 递归创建输出目录，例如 output/blocks。
void makeDirectories(const std::string& path) {
    std::string current;
    for (char ch : path) {
        const bool separator = ch == '/' || ch == '\\';
        if (separator) {
            makeDirectory(current);
            current.push_back('/');
        } else {
            current.push_back(ch);
        }
    }
    makeDirectory(current);
}

// 拼接目录和文件名，兼容目录末尾已经带分隔符的情况。
std::string joinPath(const std::string& directory, const std::string& fileName) {
    if (directory.empty()) {
        return fileName;
    }
    const char last = directory.back();
    if (last == '/' || last == '\\') {
        return directory + fileName;
    }
    return directory + "/" + fileName;
}

// 生成 block_000、block_001 这样的稳定文件名前缀。
std::string blockBaseName(const std::string& prefix, std::size_t blockId) {
    std::ostringstream out;
    out << prefix << '_' << std::setw(3) << std::setfill('0') << blockId;
    return out.str();
}

struct SubdivisionVertexKey {
    uint8_t type = 0;
    uint8_t count = 0;
    std::array<uint32_t, 4> ids{};

    bool operator==(const SubdivisionVertexKey& other) const {
        return type == other.type && count == other.count && ids == other.ids;
    }
};

struct SubdivisionVertexKeyHash {
    std::size_t operator()(const SubdivisionVertexKey& key) const {
        std::size_t h = 1469598103934665603ull;
        h ^= key.type;
        h *= 1099511628211ull;
        h ^= key.count;
        h *= 1099511628211ull;
        for (uint32_t id : key.ids) {
            h ^= std::size_t(id);
            h *= 1099511628211ull;
        }
        return h;
    }
};

uint32_t globalVertexId(const MeshBlock& block, uint32_t localVertex) {
    return localVertex < block.globalVertIds.size() ? block.globalVertIds[localVertex] : localVertex;
}

uint32_t globalCellId(const MeshBlock& block, uint32_t localCell) {
    return localCell < block.globalCellIds.size() ? block.globalCellIds[localCell] : localCell;
}

SubdivisionVertexKey makeVertexKey(uint8_t type, std::initializer_list<uint32_t> ids) {
    SubdivisionVertexKey key;
    key.type = type;
    key.count = static_cast<uint8_t>(ids.size());
    std::copy(ids.begin(), ids.end(), key.ids.begin());
    std::sort(key.ids.begin(), key.ids.begin() + key.count);
    return key;
}

SubdivisionVertexKey makeFacePointKey(const MeshBlock& block, uint32_t face) {
    if (block.faceEdgesOffset.empty() ||
        face + 1 >= block.faceEdgesOffset.size() ||
        block.faceEdgesOffset[face + 1] - block.faceEdgesOffset[face] != 4) {
        throw std::runtime_error("Subdivision merge requires quad faces");
    }

    SubdivisionVertexKey key;
    key.type = 2;
    key.count = 4;
    for (uint32_t p = block.faceEdgesOffset[face]; p < block.faceEdgesOffset[face + 1]; ++p) {
        const MeshBlock::EncodedIndex encodedEdge = block.faceEdges[p];
        const uint32_t edge = MeshBlock::decodeIndex(encodedEdge);
        const uint32_t localVertex = encodedEdge >= 0
            ? block.edgeVerts[edge][0]
            : block.edgeVerts[edge][1];
        key.ids[p - block.faceEdgesOffset[face]] = globalVertexId(block, localVertex);
    }
    std::sort(key.ids.begin(), key.ids.end());
    return key;
}

SubdivisionVertexKey makeSubdivisionVertexKey(const MeshBlock& parentBlock,
                                              uint32_t subdividedLocalVertex) {
    const uint32_t vertexCount = static_cast<uint32_t>(parentBlock.vertsPos.size());
    const uint32_t edgeCount = static_cast<uint32_t>(parentBlock.edgeVerts.size());
    const uint32_t faceCount = static_cast<uint32_t>(
        parentBlock.faceEdgesOffset.empty() ? 0 : parentBlock.faceEdgesOffset.size() - 1);
    const uint32_t edgePointOffset = vertexCount;
    const uint32_t facePointOffset = edgePointOffset + edgeCount;
    const uint32_t cellPointOffset = facePointOffset + faceCount;

    if (subdividedLocalVertex < edgePointOffset) {
        return makeVertexKey(0, {globalVertexId(parentBlock, subdividedLocalVertex)});
    }
    if (subdividedLocalVertex < facePointOffset) {
        const uint32_t edge = subdividedLocalVertex - edgePointOffset;
        return makeVertexKey(1, {
            globalVertexId(parentBlock, parentBlock.edgeVerts[edge][0]),
            globalVertexId(parentBlock, parentBlock.edgeVerts[edge][1])
        });
    }
    if (subdividedLocalVertex < cellPointOffset) {
        return makeFacePointKey(parentBlock, subdividedLocalVertex - facePointOffset);
    }
    return makeVertexKey(3, {globalCellId(parentBlock, subdividedLocalVertex - cellPointOffset)});
}

uint32_t subdividedGlobalCellId(const MeshBlock& parentBlock,
                                uint32_t parentLocalCell,
                                uint32_t child) {
    const uint64_t id = uint64_t(globalCellId(parentBlock, parentLocalCell)) * 8 + child;
    if (id > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Subdivided global cell id exceeds uint32_t");
    }
    return static_cast<uint32_t>(id);
}

} // namespace

Mesh::Mesh(const std::string& meshFileName, const ClusteringParams& params) {
    loadMeshFile(meshFileName, params);
}

Mesh::Mesh(MeshBlock sourceBlock, std::vector<MeshBlock> meshBlocks)
    : source(std::move(sourceBlock)),
      blocks(std::move(meshBlocks)) {}

void Mesh::clear() {
    source.clear();
    blocks.clear();
}

void Mesh::loadMeshFile(const std::string& meshFileName, const ClusteringParams& params) {
    clear();

    // source 保存完整输入网格；blocks 保存 AABB 分割后的局部块。
    source.loadMeshFile(meshFileName);
    blocks = buildClusteredMeshBlocks(source.vertsPos, source.cellVerts, params);
}

void Mesh::saveMeshFile(const std::string& meshFileName) const {
    source.saveMeshFile(meshFileName);
}

void Mesh::saveBlocks(const std::string& outputDirectory,
                      const std::string& prefix) const {
    makeDirectories(outputDirectory);

    // 每个 block 输出一份局部 .mesh 和一份 core/ribbon 标签文件。
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const std::string base = blockBaseName(prefix, i);
        blocks[i].saveMeshFile(joinPath(outputDirectory, base + ".mesh"));
        blocks[i].saveCellLabelsFile(joinPath(outputDirectory, base + "_labels.txt"));
    }
}

Mesh Mesh::catmullClarkSubdivideImpl(bool useGpu, MeshSubdivisionTiming* timing) const {
    MeshSubdivisionTiming localTiming;
    const auto totalBegin = std::chrono::steady_clock::now();

    const std::vector<MeshBlock>* inputBlocks = &blocks;
    std::vector<MeshBlock> fallbackBlocks;
    if (inputBlocks->empty() && !source.cellVerts.empty()) {
        fallbackBlocks.push_back(source);
        inputBlocks = &fallbackBlocks;
    }

    std::unordered_map<SubdivisionVertexKey, uint32_t, SubdivisionVertexKeyHash> globalVertexMap;
    std::vector<Vec3> mergedVerts;
    std::vector<MeshBlock::Hex> mergedCells;
    std::vector<uint32_t> mergedGlobalCellIds;

    for (const MeshBlock& block : *inputBlocks) {
        if (block.cellVerts.empty()) {
            continue;
        }

        MeshBlockSubdivisionTiming blockTiming;
        const MeshBlock subdivided = useGpu
            ? meshblock::catmullClarkSubdivideGpu(block, &blockTiming)
            : meshblock::catmullClarkSubdivideCpu(block, &blockTiming);
        localTiming.blocks.add(blockTiming);
        ++localTiming.processedBlocks;

        const auto mergeBegin = std::chrono::steady_clock::now();
        const uint32_t coreChildCells = static_cast<uint32_t>(
            std::min<std::size_t>(std::size_t(block.coreCellCount) * 8, subdivided.cellVerts.size()));
        std::vector<uint32_t> localToMerged(subdivided.vertsPos.size(), std::numeric_limits<uint32_t>::max());

        for (uint32_t childCell = 0; childCell < coreChildCells; ++childCell) {
            MeshBlock::Hex mergedHex{};
            const MeshBlock::Hex& localHex = subdivided.cellVerts[childCell];
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t localVertex = localHex[i];
                uint32_t mergedVertex = localToMerged[localVertex];
                if (mergedVertex == std::numeric_limits<uint32_t>::max()) {
                    const SubdivisionVertexKey key = makeSubdivisionVertexKey(block, localVertex);
                    auto it = globalVertexMap.find(key);
                    if (it == globalVertexMap.end()) {
                        mergedVertex = static_cast<uint32_t>(mergedVerts.size());
                        globalVertexMap.emplace(key, mergedVertex);
                        mergedVerts.push_back(subdivided.vertsPos[localVertex]);
                    } else {
                        mergedVertex = it->second;
                        mergedVerts[mergedVertex] = subdivided.vertsPos[localVertex];
                    }
                    localToMerged[localVertex] = mergedVertex;
                }
                mergedHex[i] = mergedVertex;
            }

            mergedCells.push_back(mergedHex);
            mergedGlobalCellIds.push_back(subdividedGlobalCellId(block, childCell / 8, childCell % 8));
        }
        const auto mergeEnd = std::chrono::steady_clock::now();
        localTiming.mergeDedupMs += elapsedMs(mergeBegin, mergeEnd);
    }

    Mesh result;
    const auto finalBuildBegin = std::chrono::steady_clock::now();
    result.source.buildFromHexes(std::move(mergedVerts), std::move(mergedCells));
    const auto finalBuildEnd = std::chrono::steady_clock::now();
    localTiming.finalBuildTcsrTcscMs = elapsedMs(finalBuildBegin, finalBuildEnd);
    result.source.globalCellIds = std::move(mergedGlobalCellIds);
    result.source.coreCellCount = static_cast<uint32_t>(result.source.cellVerts.size());
    localTiming.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
    if (timing != nullptr) {
        *timing = localTiming;
    }
    return result;
}

Mesh Mesh::catmullClarkSubdivideCpu() const {
    return catmullClarkSubdivideImpl(false, nullptr);
}

Mesh Mesh::catmullClarkSubdivideGpu() const {
    return catmullClarkSubdivideImpl(true, nullptr);
}

Mesh Mesh::catmullClarkSubdivideCpu(MeshSubdivisionTiming* timing) const {
    return catmullClarkSubdivideImpl(false, timing);
}

Mesh Mesh::catmullClarkSubdivideGpu(MeshSubdivisionTiming* timing) const {
    return catmullClarkSubdivideImpl(true, timing);
}

void Mesh::printSummary() const {
    std::size_t totalCoreCells = 0;
    std::size_t totalRibbonCells = 0;
    std::size_t totalBlockCells = 0;

    for (const MeshBlock& block : blocks) {
        const MeshBlockStats s = block.stats();
        totalCoreCells += s.coreCells;
        totalRibbonCells += s.ribbonCells;
        totalBlockCells += s.numCells;
    }

    std::cout << "Mesh summary\n";
    std::cout << "  source vertices: " << source.vertsPos.size() << '\n';
    std::cout << "  source cells:    " << source.cellVerts.size() << '\n';
    std::cout << "  blocks:          " << blocks.size() << '\n';
    std::cout << "  total core cells:   " << totalCoreCells << '\n';
    std::cout << "  total ribbon cells: " << totalRibbonCells << '\n';
    std::cout << "  total block cells:  " << totalBlockCells << '\n';
}

} // namespace meshblock
