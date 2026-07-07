#include "Mesh.h"
#include "MeshBlockSubdivision.h"
#include "MeshSmoothingCuda.cuh"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#ifdef _MSC_VER
#include <execution>
#endif
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <utility>
#include <sstream>
#include <stdexcept>
#include <thread>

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

std::string nextToken(std::istream& in) {
    std::string token;
    if (!(in >> token)) {
        throw std::runtime_error("Unexpected end of .mesh file");
    }
    return token;
}

uint32_t readCountAfterSectionToken(std::istream& in) {
    return static_cast<uint32_t>(std::stoul(nextToken(in)));
}

void readMeshFileRaw(const std::string& meshFileName,
                     std::vector<Vec3>& verts,
                     std::vector<MeshBlock::Hex>& hexes) {
    std::ifstream in(meshFileName);
    if (!in) {
        throw std::runtime_error("Failed to open mesh file: " + meshFileName);
    }

    verts.clear();
    hexes.clear();

    while (in) {
        std::string token;
        if (!(in >> token)) {
            break;
        }

        if (token == "Vertices") {
            const uint32_t n = readCountAfterSectionToken(in);
            verts.resize(n);
            for (uint32_t i = 0; i < n; ++i) {
                double ref = 0.0;
                if (!(in >> verts[i][0] >> verts[i][1] >> verts[i][2] >> ref)) {
                    throw std::runtime_error("Invalid Vertices section in .mesh");
                }
            }
        } else if (token == "Hexahedra") {
            const uint32_t n = readCountAfterSectionToken(in);
            hexes.resize(n);
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t ref = 0;
                for (uint32_t j = 0; j < 8; ++j) {
                    uint64_t idx = 0;
                    if (!(in >> idx) || idx == 0 || idx > std::numeric_limits<uint32_t>::max()) {
                        throw std::runtime_error("Invalid Hexahedra vertex index in .mesh");
                    }
                    hexes[i][j] = static_cast<uint32_t>(idx - 1);
                }
                if (!(in >> ref)) {
                    throw std::runtime_error("Invalid Hexahedra reference in .mesh");
                }
            }
        } else if (token == "End") {
            break;
        } else if (token == "MeshVersionFormatted" || token == "Dimension") {
            (void)nextToken(in);
        } else {
            throw std::runtime_error("Unsupported .mesh section in raw reader: " + token);
        }
    }
}

void saveMeshFileRaw(const std::string& meshFileName,
                     const std::vector<Vec3>& verts,
                     const std::vector<MeshBlock::Hex>& hexes) {
    std::ofstream out(meshFileName);
    if (!out) {
        throw std::runtime_error("Failed to open mesh file for writing: " + meshFileName);
    }

    out << "MeshVersionFormatted 1\n";
    out << "Dimension 3\n";
    out << "Vertices " << verts.size() << "\n";
    out << std::setprecision(9);
    for (const Vec3& p : verts) {
        out << p[0] << ' ' << p[1] << ' ' << p[2] << " 0\n";
    }

    out << "Hexahedra " << hexes.size() << "\n";
    for (const MeshBlock::Hex& hex : hexes) {
        for (uint32_t i = 0; i < 8; ++i) {
            out << (hex[i] + 1) << ' ';
        }
        out << "0\n";
    }
    out << "End\n";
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
};

struct EdgeKeyItem {
    uint32_t a = 0;
    uint32_t b = 0;
    uint32_t id = 0;
};

struct FaceKeyItem {
    std::array<uint32_t, 4> v{};
    uint32_t id = 0;
};

auto edgeKeyItemLess() {
    return [](const EdgeKeyItem& lhs, const EdgeKeyItem& rhs) {
        return lhs.a != rhs.a ? lhs.a < rhs.a : lhs.b < rhs.b;
    };
}

auto faceKeyItemLess() {
    return [](const FaceKeyItem& lhs, const FaceKeyItem& rhs) {
        return lhs.v < rhs.v;
    };
}

void sortEdgeKeyItems(std::vector<EdgeKeyItem>& items) {
#ifdef _MSC_VER
    std::sort(std::execution::par, items.begin(), items.end(), edgeKeyItemLess());
#else
    std::sort(items.begin(), items.end(), edgeKeyItemLess());
#endif
}

void sortFaceKeyItems(std::vector<FaceKeyItem>& items) {
#ifdef _MSC_VER
    std::sort(std::execution::par, items.begin(), items.end(), faceKeyItemLess());
#else
    std::sort(items.begin(), items.end(), faceKeyItemLess());
#endif
}

struct GlobalSubdivisionIndex {
    uint32_t vertexCount = 0;
    uint32_t edgeCount = 0;
    uint32_t faceCount = 0;
    uint32_t cellCount = 0;
    uint32_t edgePointOffset = 0;
    uint32_t facePointOffset = 0;
    uint32_t cellPointOffset = 0;
    uint32_t totalVertexCount = 0;
    std::vector<EdgeKeyItem> edgeIds;
    std::vector<FaceKeyItem> faceIds;
};

uint32_t globalVertexId(const MeshBlock& block, uint32_t localVertex) {
    return localVertex < block.globalVertIds.size() ? block.globalVertIds[localVertex] : localVertex;
}

uint32_t globalCellId(const MeshBlock& block, uint32_t localCell) {
    return localCell < block.globalCellIds.size() ? block.globalCellIds[localCell] : localCell;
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

GlobalSubdivisionIndex buildGlobalSubdivisionIndex(const std::vector<Vec3>& verts,
                                                   const std::vector<MeshBlock::Hex>& cells) {
    constexpr uint32_t HEX_EDGES[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0},
        {4, 5}, {5, 6}, {6, 7}, {7, 4},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };
    constexpr uint32_t HEX_FACES[6][4] = {
        {0, 3, 2, 1},
        {4, 5, 6, 7},
        {0, 1, 5, 4},
        {1, 2, 6, 5},
        {2, 3, 7, 6},
        {3, 0, 4, 7}
    };

    GlobalSubdivisionIndex index;
    index.vertexCount = static_cast<uint32_t>(verts.size());
    index.cellCount = static_cast<uint32_t>(cells.size());
    std::vector<EdgeKeyItem> edgeItems;
    std::vector<FaceKeyItem> faceItems;
    edgeItems.reserve(cells.size() * 12);
    faceItems.reserve(cells.size() * 6);

    for (const MeshBlock::Hex& cell : cells) {
        for (const auto& e : HEX_EDGES) {
            const uint32_t a = cell[e[0]];
            const uint32_t b = cell[e[1]];
            edgeItems.push_back(EdgeKeyItem{std::min(a, b), std::max(a, b), 0});
        }

        for (const auto& f : HEX_FACES) {
            FaceKeyItem item;
            item.v = {cell[f[0]], cell[f[1]], cell[f[2]], cell[f[3]]};
            std::sort(item.v.begin(), item.v.end());
            faceItems.push_back(item);
        }
    }

    sortEdgeKeyItems(edgeItems);
    edgeItems.erase(
        std::unique(edgeItems.begin(), edgeItems.end(), [](const EdgeKeyItem& lhs, const EdgeKeyItem& rhs) {
            return lhs.a == rhs.a && lhs.b == rhs.b;
        }),
        edgeItems.end());
    for (uint32_t i = 0; i < edgeItems.size(); ++i) {
        edgeItems[i].id = i;
    }

    sortFaceKeyItems(faceItems);
    faceItems.erase(
        std::unique(faceItems.begin(), faceItems.end(), [](const FaceKeyItem& lhs, const FaceKeyItem& rhs) {
            return lhs.v == rhs.v;
        }),
        faceItems.end());
    for (uint32_t i = 0; i < faceItems.size(); ++i) {
        faceItems[i].id = i;
    }

    index.edgeIds = std::move(edgeItems);
    index.faceIds = std::move(faceItems);
    index.edgeCount = static_cast<uint32_t>(index.edgeIds.size());
    index.faceCount = static_cast<uint32_t>(index.faceIds.size());
    index.edgePointOffset = index.vertexCount;
    index.facePointOffset = index.edgePointOffset + index.edgeCount;
    index.cellPointOffset = index.facePointOffset + index.faceCount;
    index.totalVertexCount = index.cellPointOffset + index.cellCount;
    return index;
}

uint32_t lookupGlobalEdgeId(const GlobalSubdivisionIndex& globalIndex,
                            uint32_t a,
                            uint32_t b) {
    if (b < a) {
        std::swap(a, b);
    }
    const auto it = std::lower_bound(
        globalIndex.edgeIds.begin(),
        globalIndex.edgeIds.end(),
        EdgeKeyItem{a, b, 0},
        [](const EdgeKeyItem& lhs, const EdgeKeyItem& rhs) {
            return lhs.a != rhs.a ? lhs.a < rhs.a : lhs.b < rhs.b;
        });
    if (it == globalIndex.edgeIds.end() || it->a != a || it->b != b) {
        throw std::runtime_error("Missing global subdivision edge id");
    }
    return it->id;
}

uint32_t lookupGlobalFaceId(const GlobalSubdivisionIndex& globalIndex,
                            const SubdivisionVertexKey& key) {
    FaceKeyItem needle;
    std::copy(key.ids.begin(), key.ids.begin() + key.count, needle.v.begin());
    std::sort(needle.v.begin(), needle.v.end());
    const auto it = std::lower_bound(
        globalIndex.faceIds.begin(),
        globalIndex.faceIds.end(),
        needle,
        [](const FaceKeyItem& lhs, const FaceKeyItem& rhs) {
            return lhs.v < rhs.v;
        });
    if (it == globalIndex.faceIds.end() || it->v != needle.v) {
        throw std::runtime_error("Missing global subdivision face id");
    }
    return it->id;
}

uint32_t deterministicSubdivisionVertexId(const MeshBlock& parentBlock,
                                          const GlobalSubdivisionIndex& globalIndex,
                                          uint32_t subdividedLocalVertex) {
    const uint32_t vertexCount = static_cast<uint32_t>(parentBlock.vertsPos.size());
    const uint32_t edgeCount = static_cast<uint32_t>(parentBlock.edgeVerts.size());
    const uint32_t faceCount = static_cast<uint32_t>(
        parentBlock.faceEdgesOffset.empty() ? 0 : parentBlock.faceEdgesOffset.size() - 1);
    const uint32_t edgePointOffset = vertexCount;
    const uint32_t facePointOffset = edgePointOffset + edgeCount;
    const uint32_t cellPointOffset = facePointOffset + faceCount;

    if (subdividedLocalVertex < edgePointOffset) {
        return globalVertexId(parentBlock, subdividedLocalVertex);
    }
    if (subdividedLocalVertex < facePointOffset) {
        const uint32_t edge = subdividedLocalVertex - edgePointOffset;
        const uint32_t edgeId = lookupGlobalEdgeId(
            globalIndex,
            globalVertexId(parentBlock, parentBlock.edgeVerts[edge][0]),
            globalVertexId(parentBlock, parentBlock.edgeVerts[edge][1]));
        return globalIndex.edgePointOffset + edgeId;
    }
    if (subdividedLocalVertex < cellPointOffset) {
        const SubdivisionVertexKey key = makeFacePointKey(parentBlock, subdividedLocalVertex - facePointOffset);
        return globalIndex.facePointOffset + lookupGlobalFaceId(globalIndex, key);
    }

    const uint32_t localCell = subdividedLocalVertex - cellPointOffset;
    return globalIndex.cellPointOffset + globalCellId(parentBlock, localCell);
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

MeshBlock makeMeshBlockForSubdivision(RawMeshBlock raw) {
    MeshBlock block;
    block.buildFromHexes(std::move(raw.verts), std::move(raw.cells), std::move(raw.cellCentroids));
    block.blockId = raw.blockId;
    block.coreCellCount = raw.coreCellCount;
    block.globalVertIds = std::move(raw.globalVertIds);
    block.globalCellIds = std::move(raw.globalCellIds);
    return block;
}

MeshBlock buildSingleMeshBlockDirect(const std::vector<Vec3>& verts,
                                     const std::vector<MeshBlock::Hex>& cells,
                                     bool useGpu) {
    MeshBlock block;
    std::vector<Vec3> blockVerts(verts.begin(), verts.end());
    std::vector<MeshBlock::Hex> blockCells(cells.begin(), cells.end());
    if (useGpu) {
        block.buildFromHexesForGpuComputeDirect(
            std::move(blockVerts),
            std::move(blockCells));
    } else {
        block.buildFromHexes(std::move(blockVerts), std::move(blockCells));
        block.globalVertIds.clear();
        block.globalCellIds.clear();
    }
    block.blockId = 0;
    block.coreCellCount = static_cast<uint32_t>(block.cellVerts.size());
    return block;
}

struct ProcessedSubdivisionBlock {
    MeshBlockSubdivisionTiming timing;
    std::vector<uint32_t> vertexIds;
    std::vector<Vec3> vertexPositions;
    std::vector<uint32_t> cellIds;
    std::vector<MeshBlock::Hex> cells;
    std::vector<std::array<uint32_t, 4>> boundaryFaces;
};

constexpr uint32_t HEX_FACES[6][4] = {
    {0, 3, 2, 1},
    {4, 5, 6, 7},
    {0, 1, 5, 4},
    {1, 2, 6, 5},
    {2, 3, 7, 6},
    {3, 0, 4, 7}
};

uint32_t childIndexForParentFace(uint32_t parentFace, uint32_t u, uint32_t v) {
    switch (parentFace) {
    case 0: return v * 2 + u;
    case 1: return 4 + v * 2 + u;
    case 2: return v * 4 + u;
    case 3: return v * 4 + 1 + u * 2;
    case 4: return v * 4 + 2 + u;
    case 5: return v * 4 + u * 2;
    default:
        throw std::runtime_error("Invalid parent face id while extracting subdivision boundary");
    }
}

void appendSubdividedBoundaryFaces(const MeshBlock& parent,
                                   const std::vector<MeshBlock::Hex>& globalChildCells,
                                   std::vector<std::array<uint32_t, 4>>& boundaryFaces) {
    if (parent.faceOnSurf.empty()) {
        return;
    }

    for (uint32_t cell = 0; cell < parent.coreCellCount; ++cell) {
        const uint32_t cellFaceBegin = parent.cellFacesOffset[cell];
        for (uint32_t localFace = 0; localFace < 6; ++localFace) {
            const uint32_t face = MeshBlock::decodeIndex(parent.cellFaces[cellFaceBegin + localFace]);
            if (!parent.faceOnSurf[face]) {
                continue;
            }

            for (uint32_t v = 0; v < 2; ++v) {
                for (uint32_t u = 0; u < 2; ++u) {
                    const uint32_t childCell = cell * 8 + childIndexForParentFace(localFace, u, v);
                    if (childCell >= globalChildCells.size()) {
                        throw std::runtime_error("Boundary child cell index out of range");
                    }
                    const MeshBlock::Hex& hex = globalChildCells[childCell];
                    std::array<uint32_t, 4> quad{};
                    for (uint32_t i = 0; i < 4; ++i) {
                        quad[i] = hex[HEX_FACES[localFace][i]];
                    }
                    boundaryFaces.push_back(quad);
                }
            }
        }
    }
}

constexpr uint32_t GLOBAL_ID_PARALLEL_MIN_VERTS = 200000;

void expandTimingRange(std::chrono::steady_clock::time_point begin,
                       std::chrono::steady_clock::time_point end,
                       std::chrono::steady_clock::time_point& rangeBegin,
                       std::chrono::steady_clock::time_point& rangeEnd) {
    if (begin == std::chrono::steady_clock::time_point{} ||
        end == std::chrono::steady_clock::time_point{}) {
        return;
    }
    if (rangeBegin == std::chrono::steady_clock::time_point{} || begin < rangeBegin) {
        rangeBegin = begin;
    }
    if (rangeEnd == std::chrono::steady_clock::time_point{} || end > rangeEnd) {
        rangeEnd = end;
    }
}

uint32_t parallelGlobalIdsThreadCount() {
    const uint32_t hardwareThreads = std::max(1u, std::thread::hardware_concurrency());
    return std::min<uint32_t>(4, hardwareThreads);
}

template <typename Fn>
void parallelForRanges(uint32_t count, uint32_t threadCount, Fn&& fn) {
    if (count == 0) {
        return;
    }
    threadCount = std::max<uint32_t>(1, std::min(threadCount, count));
    if (threadCount == 1) {
        fn(0, count);
        return;
    }

    std::vector<std::future<void>> tasks;
    tasks.reserve(threadCount - 1);
    const uint32_t chunk = (count + threadCount - 1) / threadCount;
    uint32_t begin = 0;
    for (uint32_t t = 1; t < threadCount; ++t) {
        const uint32_t end = std::min(count, begin + chunk);
        if (begin >= end) {
            break;
        }
        tasks.push_back(std::async(std::launch::async, [begin, end, &fn]() {
            fn(begin, end);
        }));
        begin = end;
    }
    if (begin < count) {
        fn(begin, count);
    }
    for (std::future<void>& task : tasks) {
        task.get();
    }
}

uint32_t localSubdivisionVertexCount(const MeshBlock& parentBlock) {
    const uint32_t vertexCount = static_cast<uint32_t>(parentBlock.vertsPos.size());
    const uint32_t edgeCount = static_cast<uint32_t>(parentBlock.edgeVerts.size());
    const uint32_t faceCount = static_cast<uint32_t>(
        parentBlock.faceEdgesOffset.empty() ? 0 : parentBlock.faceEdgesOffset.size() - 1);
    const uint32_t cellCount = static_cast<uint32_t>(parentBlock.cellVerts.size());
    return vertexCount + edgeCount + faceCount + cellCount;
}

std::vector<uint32_t> buildLocalSubdivisionGlobalIds(const MeshBlock& parentBlock,
                                                     const GlobalSubdivisionIndex& globalIndex,
                                                     bool parallel) {
    const uint32_t localVertexCount = localSubdivisionVertexCount(parentBlock);
    std::vector<uint32_t> localToGlobal(localVertexCount, std::numeric_limits<uint32_t>::max());
    const uint32_t threadCount = parallel ? parallelGlobalIdsThreadCount() : 1;

    parallelForRanges(localVertexCount, threadCount, [&](uint32_t begin, uint32_t end) {
        for (uint32_t localVertex = begin; localVertex < end; ++localVertex) {
            localToGlobal[localVertex] =
                deterministicSubdivisionVertexId(parentBlock, globalIndex, localVertex);
        }
    });
    return localToGlobal;
}

uint32_t subdivisionPipelineDepth(bool useGpu, std::size_t blockCount) {
    if (blockCount == 0) {
        return 0;
    }
    if (const char* value = std::getenv("PROJECTMESH_SUBDIV_PIPELINE_DEPTH")) {
        const uint32_t requested = static_cast<uint32_t>(std::stoul(value));
        if (requested > 0) {
            return static_cast<uint32_t>(std::min<std::size_t>(requested, blockCount));
        }
    }
    if (useGpu) {
        // Existing CUDA kernels use the default stream internally. A small
        // queue still overlaps host-side block construction/download/merge
        // without multiplying peak device memory too aggressively.
        if (blockCount > 8) {
            return static_cast<uint32_t>(std::min<std::size_t>(4, blockCount));
        }
        return static_cast<uint32_t>(std::min<std::size_t>(8, blockCount));
    }

    const uint32_t hardwareThreads = std::max(1u, std::thread::hardware_concurrency());
    const uint32_t cpuDepth = std::max(1u, hardwareThreads / 2u);
    return static_cast<uint32_t>(std::min<std::size_t>(cpuDepth, blockCount));
}

ProcessedSubdivisionBlock processSubdivisionBlock(MeshBlock parent,
                                                  bool useGpu,
                                                  const GlobalSubdivisionIndex* globalIndex) {
    ProcessedSubdivisionBlock processed;

    const auto remapBegin = std::chrono::steady_clock::now();
    std::vector<uint32_t> localToGlobal;
    if (useGpu) {
        const bool parallelGlobalIds =
            localSubdivisionVertexCount(parent) >= GLOBAL_ID_PARALLEL_MIN_VERTS;
        localToGlobal = buildLocalSubdivisionGlobalIds(parent, *globalIndex, parallelGlobalIds);
    }
    const auto remapIdsEnd = std::chrono::steady_clock::now();

    MeshBlockSubdivisionResult subdivided = useGpu
        ? meshblock::catmullClarkSubdivideGpuRaw(parent, &processed.timing)
        : meshblock::catmullClarkSubdivideCpuRaw(parent, &processed.timing);

    const uint32_t coreChildCells = static_cast<uint32_t>(
        std::min<std::size_t>(std::size_t(parent.coreCellCount) * 8, subdivided.cells.size()));
    processed.cells.resize(coreChildCells);
    processed.cellIds.resize(coreChildCells);
    processed.vertexIds.reserve(subdivided.verts.size());
    processed.vertexPositions.reserve(subdivided.verts.size());

    if (useGpu) {
        std::vector<uint8_t> emitted(subdivided.verts.size(), 0);
        for (uint32_t childCell = 0; childCell < coreChildCells; ++childCell) {
            MeshBlock::Hex globalHex{};
            const MeshBlock::Hex& localHex = subdivided.cells[childCell];
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t localVertex = localHex[i];
                if (localVertex >= localToGlobal.size()) {
                    throw std::runtime_error("Subdivided local vertex id out of range");
                }
                const uint32_t globalVertex = localToGlobal[localVertex];
                if (!emitted[localVertex]) {
                    emitted[localVertex] = 1;
                    processed.vertexIds.push_back(globalVertex);
                    processed.vertexPositions.push_back(subdivided.verts[localVertex]);
                }
                globalHex[i] = globalVertex;
            }
            processed.cells[childCell] = globalHex;
            processed.cellIds[childCell] = subdividedGlobalCellId(parent, childCell / 8, childCell % 8);
        }
    } else {
        localToGlobal.assign(subdivided.verts.size(), std::numeric_limits<uint32_t>::max());
        for (uint32_t childCell = 0; childCell < coreChildCells; ++childCell) {
            MeshBlock::Hex globalHex{};
            const MeshBlock::Hex& localHex = subdivided.cells[childCell];
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t localVertex = localHex[i];
                uint32_t globalVertex = localToGlobal[localVertex];
                if (globalVertex == std::numeric_limits<uint32_t>::max()) {
                    globalVertex = deterministicSubdivisionVertexId(parent, *globalIndex, localVertex);
                    localToGlobal[localVertex] = globalVertex;
                    processed.vertexIds.push_back(globalVertex);
                    processed.vertexPositions.push_back(subdivided.verts[localVertex]);
                }
                globalHex[i] = globalVertex;
            }
            processed.cells[childCell] = globalHex;
            processed.cellIds[childCell] = subdividedGlobalCellId(parent, childCell / 8, childCell % 8);
        }
    }

    appendSubdividedBoundaryFaces(parent, processed.cells, processed.boundaryFaces);

    const auto remapEnd = std::chrono::steady_clock::now();
    const double remapMs =
        elapsedMs(remapBegin, remapIdsEnd) + elapsedMs(remapIdsEnd, remapEnd);
    processed.timing.localGlobalRemapMs += remapMs;
    processed.timing.totalMs += remapMs;
    return processed;
}

bool singleBlockFastPathDisabled() {
    const char* value = std::getenv("PROJECTMESH_DISABLE_SINGLE_BLOCK_FAST_PATH");
    return value != nullptr && std::string(value) != "0";
}

// 自动策略选择单 block 时，局部细分结果的局部 id 就是新 Mesh 的全局 id。
// 因此可以完全跳过 global edge/face/cell slot 构建、跨 block 去重和合并。
std::size_t onlyNonEmptyBlockIndex(const std::vector<RawMeshBlock>& blocks) {
    std::size_t found = blocks.size();
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        if (blocks[i].cells.empty()) {
            continue;
        }
        if (found != blocks.size()) {
            return blocks.size();
        }
        found = i;
    }
    return found;
}

std::size_t onlyNonEmptyBlockIndex(const std::vector<MeshBlock>& blocks) {
    std::size_t found = blocks.size();
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        if (blocks[i].cellVerts.empty()) {
            continue;
        }
        if (found != blocks.size()) {
            return blocks.size();
        }
        found = i;
    }
    return found;
}

Mesh singleBlockSubdivideFastPath(MeshBlock parent,
                                  bool useGpu,
                                  const ClusteringParams& clusteringParams,
                                  MeshSubdivisionTiming& timing,
                                  std::chrono::steady_clock::time_point totalBegin,
                                  std::chrono::steady_clock::time_point afterBlockBuildBegin,
                                  std::vector<std::array<uint32_t, 4>>* boundaryFaces) {
    MeshBlockSubdivisionTiming blockTiming;
    MeshBlockSubdivisionResult subdivided = useGpu
        ? meshblock::catmullClarkSubdivideGpuRaw(parent, &blockTiming)
        : meshblock::catmullClarkSubdivideCpuRaw(parent, &blockTiming);
    if (boundaryFaces != nullptr) {
        boundaryFaces->clear();
        appendSubdividedBoundaryFaces(parent, subdivided.cells, *boundaryFaces);
    }

    Mesh result;
    const auto finalBuildBegin = std::chrono::steady_clock::now();
    result = Mesh(std::move(subdivided.verts), std::move(subdivided.cells), clusteringParams);
    const auto finalBuildEnd = std::chrono::steady_clock::now();

    timing.blocks.add(blockTiming);
    timing.processedBlocks = 1;
    timing.pipelineDepth = 1;
    timing.finalRawAssemblyMs = elapsedMs(finalBuildBegin, finalBuildEnd);
    timing.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
    timing.afterBlockBuildToFinishMs =
        elapsedMs(afterBlockBuildBegin, std::chrono::steady_clock::now());
    return result;
}

std::vector<uint8_t> computeGlobalBoundaryVertices(const std::vector<MeshBlock::Hex>& cells,
                                                   std::size_t vertexCount) {
    constexpr uint32_t FACES[6][4] = {
        {0, 3, 2, 1},
        {4, 5, 6, 7},
        {0, 1, 5, 4},
        {1, 2, 6, 5},
        {2, 3, 7, 6},
        {3, 0, 4, 7}
    };

    std::vector<std::array<uint32_t, 4>> faces;
    faces.reserve(cells.size() * 6);
    for (const MeshBlock::Hex& cell : cells) {
        for (const auto& face : FACES) {
            std::array<uint32_t, 4> key = {
                cell[face[0]], cell[face[1]], cell[face[2]], cell[face[3]]
            };
            std::sort(key.begin(), key.end());
            faces.push_back(key);
        }
    }

    std::sort(faces.begin(), faces.end());
    std::vector<uint8_t> boundary(vertexCount, 0);
    for (std::size_t i = 0; i < faces.size();) {
        std::size_t j = i + 1;
        while (j < faces.size() && faces[j] == faces[i]) {
            ++j;
        }
        if (j - i == 1) {
            for (uint32_t v : faces[i]) {
                if (v < boundary.size()) {
                    boundary[v] = 1;
                }
            }
        }
        i = j;
    }
    return boundary;
}

struct ProcessedSmoothingBlock {
    std::vector<uint32_t> vertexIds;
    std::vector<Vec3> vertexPositions;
    double smoothMs = 0.0;
    std::chrono::steady_clock::time_point smoothBeginTime{};
    std::chrono::steady_clock::time_point smoothEndTime{};
};

ProcessedSmoothingBlock processSmoothingBlock(const MeshBlock& block,
                                               const std::vector<uint8_t>& globalBoundary,
                                               const std::shared_ptr<MeshSmoothingDeviceBoundary>& deviceBoundary,
                                               float lambda,
                                               bool preserveBoundary,
                                               bool useGpu) {
    const auto smoothBegin = std::chrono::steady_clock::now();
    std::vector<Vec3> smoothed;

#ifdef PROJECTMESH_ENABLE_CUDA
    const bool runGpuKernel = useGpu;
#else
    const bool runGpuKernel = false;
#endif

    if (runGpuKernel) {
#ifdef PROJECTMESH_ENABLE_CUDA
        if (deviceBoundary != nullptr) {
            smoothed = laplacianSmoothCudaBlock(
                block,
                deviceBoundary,
                static_cast<uint32_t>(globalBoundary.size()),
                lambda,
                preserveBoundary);
        } else {
            smoothed = laplacianSmoothCudaBlock(block, globalBoundary, lambda, preserveBoundary);
        }
#endif
    } else {
        smoothed = block.vertsPos;
    }

    if (!runGpuKernel) {
        for (uint32_t v = 0; v < block.vertsPos.size(); ++v) {
            const uint32_t globalVertex = globalVertexId(block, v);
            if (preserveBoundary && globalVertex < globalBoundary.size() && globalBoundary[globalVertex]) {
                continue;
            }
            if (v + 1 >= block.vertEdgesOffset.size()) {
                continue;
            }
            const uint32_t begin = block.vertEdgesOffset[v];
            const uint32_t end = block.vertEdgesOffset[v + 1];
            if (begin == end) {
                continue;
            }

            Vec3 average = Vec3::Zero();
            uint32_t neighborCount = 0;
            for (uint32_t p = begin; p < end; ++p) {
                const uint32_t edge = MeshBlock::decodeIndex(block.vertEdges[p]);
                if (edge >= block.edgeVerts.size()) {
                    continue;
                }
                const MeshBlock::EdgeVerts& edgeVerts = block.edgeVerts[edge];
                const uint32_t other = edgeVerts[0] == v ? edgeVerts[1] : edgeVerts[0];
                if (other >= block.vertsPos.size()) {
                    continue;
                }
                average += block.vertsPos[other];
                ++neighborCount;
            }
            if (neighborCount > 0) {
                average /= static_cast<float>(neighborCount);
                smoothed[v] = block.vertsPos[v] + lambda * (average - block.vertsPos[v]);
            }
        }
    }

    std::vector<uint8_t> emitted(block.vertsPos.size(), 0);
    ProcessedSmoothingBlock processed;
    for (uint32_t c = 0; c < block.coreCellCount && c < block.cellVerts.size(); ++c) {
        const MeshBlock::Hex& cell = block.cellVerts[c];
        for (uint32_t localVertex : cell) {
            if (localVertex >= smoothed.size() || emitted[localVertex]) {
                continue;
            }
            emitted[localVertex] = 1;
            processed.vertexIds.push_back(globalVertexId(block, localVertex));
            processed.vertexPositions.push_back(smoothed[localVertex]);
        }
    }

    processed.smoothBeginTime = smoothBegin;
    processed.smoothEndTime = std::chrono::steady_clock::now();
    processed.smoothMs = elapsedMs(smoothBegin, processed.smoothEndTime);
    return processed;
}

float localScaledJacobianAtCorner(const std::array<Vec3, 8>& p,
                                  uint32_t corner,
                                  bool& degenerate) {
    constexpr uint32_t NEIGHBORS[8][3] = {
        {1, 3, 4},
        {2, 0, 5},
        {3, 1, 6},
        {0, 2, 7},
        {7, 5, 0},
        {4, 6, 1},
        {5, 7, 2},
        {6, 4, 3},
    };
    constexpr float kDegenerateEpsilon = 1.0e-14f;
    const Vec3 e0 = p[NEIGHBORS[corner][0]] - p[corner];
    const Vec3 e1 = p[NEIGHBORS[corner][1]] - p[corner];
    const Vec3 e2 = p[NEIGHBORS[corner][2]] - p[corner];
    const float denom = e0.norm() * e1.norm() * e2.norm();
    if (denom <= kDegenerateEpsilon) {
        degenerate = true;
        return 0.0f;
    }
    const Vec3 cross(
        e0[1] * e1[2] - e0[2] * e1[1],
        e0[2] * e1[0] - e0[0] * e1[2],
        e0[0] * e1[1] - e0[1] * e1[0]);
    const float value = cross.dot(e2) / denom;
    return std::max(-1.0f, std::min(1.0f, value));
}

float localScaledJacobianForCell(const std::vector<Vec3>& positions,
                                 const MeshBlock::Hex& cell,
                                 uint32_t replacedLocalVertex,
                                 const Vec3* replacement,
                                 bool& degenerate) {
    std::array<Vec3, 8> p{};
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t localVertex = cell[i];
        if (localVertex >= positions.size()) {
            throw std::runtime_error("Cell vertex index out of range while optimizing quality");
        }
        p[i] = replacement != nullptr && localVertex == replacedLocalVertex
            ? *replacement
            : positions[localVertex];
    }

    float value = std::numeric_limits<float>::max();
    for (uint32_t corner = 0; corner < 8; ++corner) {
        value = std::min(value, localScaledJacobianAtCorner(p, corner, degenerate));
    }
    return value == std::numeric_limits<float>::max() ? 0.0f : value;
}

struct LocalVertexCells {
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> cells;
};

LocalVertexCells buildLocalVertexCells(uint32_t vertexCount,
                                       const std::vector<MeshBlock::Hex>& cells) {
    LocalVertexCells adjacency;
    adjacency.offsets.assign(std::size_t(vertexCount) + 1, 0);
    for (const MeshBlock::Hex& cell : cells) {
        for (uint32_t v : cell) {
            if (v < vertexCount) {
                ++adjacency.offsets[std::size_t(v) + 1];
            }
        }
    }
    for (std::size_t i = 1; i < adjacency.offsets.size(); ++i) {
        adjacency.offsets[i] += adjacency.offsets[i - 1];
    }
    adjacency.cells.resize(adjacency.offsets.back());
    std::vector<uint32_t> cursor = adjacency.offsets;
    for (uint32_t c = 0; c < cells.size(); ++c) {
        for (uint32_t v : cells[c]) {
            if (v < vertexCount) {
                adjacency.cells[cursor[v]++] = c;
            }
        }
    }
    return adjacency;
}

Vec3 laplacianCandidateForVertex(const MeshBlock& block, uint32_t v, float lambda) {
    Vec3 average = Vec3::Zero();
    uint32_t neighborCount = 0;
    if (v + 1 >= block.vertEdgesOffset.size()) {
        return block.vertsPos[v];
    }
    for (uint32_t p = block.vertEdgesOffset[v]; p < block.vertEdgesOffset[v + 1]; ++p) {
        const uint32_t edge = MeshBlock::decodeIndex(block.vertEdges[p]);
        if (edge >= block.edgeVerts.size()) {
            continue;
        }
        const MeshBlock::EdgeVerts& edgeVerts = block.edgeVerts[edge];
        const uint32_t other = edgeVerts[0] == v ? edgeVerts[1] : edgeVerts[0];
        if (other >= block.vertsPos.size()) {
            continue;
        }
        average += block.vertsPos[other];
        ++neighborCount;
    }
    if (neighborCount == 0) {
        return block.vertsPos[v];
    }
    average /= static_cast<float>(neighborCount);
    return block.vertsPos[v] + lambda * (average - block.vertsPos[v]);
}

float minIncidentScaledJacobian(const MeshBlock& block,
                                const LocalVertexCells& vertexCells,
                                uint32_t localVertex,
                                const Vec3* replacement) {
    float minQuality = std::numeric_limits<float>::max();
    for (uint32_t p = vertexCells.offsets[localVertex]; p < vertexCells.offsets[localVertex + 1]; ++p) {
        const uint32_t cell = vertexCells.cells[p];
        bool degenerate = false;
        minQuality = std::min(
            minQuality,
            localScaledJacobianForCell(
                block.vertsPos,
                block.cellVerts[cell],
                localVertex,
                replacement,
                degenerate));
    }
    return minQuality == std::numeric_limits<float>::max() ? 0.0f : minQuality;
}

ProcessedSmoothingBlock processCaeOptimizationBlock(const MeshBlock& block,
                                                     const std::vector<uint8_t>& globalBoundary,
                                                     float lambda,
                                                     bool preserveBoundary) {
    const auto optimizeBegin = std::chrono::steady_clock::now();
    std::vector<Vec3> optimized = block.vertsPos;
    const LocalVertexCells vertexCells =
        buildLocalVertexCells(static_cast<uint32_t>(block.vertsPos.size()), block.cellVerts);

    std::vector<uint8_t> coreVertex(block.vertsPos.size(), 0);
    for (uint32_t c = 0; c < block.coreCellCount && c < block.cellVerts.size(); ++c) {
        for (uint32_t localVertex : block.cellVerts[c]) {
            if (localVertex < coreVertex.size()) {
                coreVertex[localVertex] = 1;
            }
        }
    }

    constexpr float kQualityEpsilon = 1.0e-6f;
    for (uint32_t v = 0; v < block.vertsPos.size(); ++v) {
        if (!coreVertex[v]) {
            continue;
        }
        const uint32_t globalVertex = globalVertexId(block, v);
        if (preserveBoundary && globalVertex < globalBoundary.size() && globalBoundary[globalVertex]) {
            continue;
        }
        if (vertexCells.offsets[v] == vertexCells.offsets[v + 1]) {
            continue;
        }

        const float currentMin = minIncidentScaledJacobian(block, vertexCells, v, nullptr);
        float step = lambda;
        for (uint32_t attempt = 0; attempt < 4; ++attempt) {
            const Vec3 candidate = laplacianCandidateForVertex(block, v, step);
            const float candidateMin = minIncidentScaledJacobian(block, vertexCells, v, &candidate);
            if (candidateMin > 0.0f && candidateMin >= currentMin + kQualityEpsilon) {
                optimized[v] = candidate;
                break;
            }
            step *= 0.5f;
        }
    }

    std::vector<uint8_t> emitted(block.vertsPos.size(), 0);
    ProcessedSmoothingBlock processed;
    for (uint32_t c = 0; c < block.coreCellCount && c < block.cellVerts.size(); ++c) {
        for (uint32_t localVertex : block.cellVerts[c]) {
            if (localVertex >= optimized.size() || emitted[localVertex]) {
                continue;
            }
            emitted[localVertex] = 1;
            processed.vertexIds.push_back(globalVertexId(block, localVertex));
            processed.vertexPositions.push_back(optimized[localVertex]);
        }
    }
    processed.smoothMs = elapsedMs(optimizeBegin, std::chrono::steady_clock::now());
    return processed;
}

MeshBlock buildSingleMeshBlockForSmoothing(const std::vector<Vec3>& verts,
                                           const std::vector<MeshBlock::Hex>& cells) {
    MeshBlock block;
    block.buildFromHexes(std::vector<Vec3>(verts.begin(), verts.end()),
                         std::vector<MeshBlock::Hex>(cells.begin(), cells.end()));
    block.blockId = 0;
    block.coreCellCount = static_cast<uint32_t>(block.cellVerts.size());
    return block;
}

} // namespace

Mesh::Mesh(const std::string& meshFileName, const ClusteringParams& params) {
    loadMeshFile(meshFileName, params);
}

Mesh::Mesh(std::vector<Vec3> positions,
           std::vector<MeshBlock::Hex> cells,
           const ClusteringParams& params)
    : verts(std::move(positions)),
      hexes(std::move(cells)),
      clusteringParams(params) {}

void Mesh::clear() {
    verts.clear();
    hexes.clear();
    globalSubdivisionIndex.reset();
}

void Mesh::loadMeshFile(const std::string& meshFileName, const ClusteringParams& params) {
    clear();

    // source 保存完整输入网格；blocks 保存 AABB 分割后的局部块。
    clusteringParams = params;
    readMeshFileRaw(meshFileName, verts, hexes);
    precomputeGlobalIds();

}

void Mesh::setClusteringParams(const ClusteringParams& params) {
    clusteringParams = params;
}

double Mesh::precomputeGlobalIds() {
    const auto begin = std::chrono::steady_clock::now();
    if (verts.empty() || hexes.empty()) {
        globalSubdivisionIndex.reset();
        return elapsedMs(begin, std::chrono::steady_clock::now());
    }
    globalSubdivisionIndex = std::make_shared<GlobalSubdivisionIndex>(
        buildGlobalSubdivisionIndex(verts, hexes));
    return elapsedMs(begin, std::chrono::steady_clock::now());
}

void Mesh::saveMeshFile(const std::string& meshFileName) const {
    saveMeshFileRaw(meshFileName, verts, hexes);
}

void Mesh::saveBlocks(const std::string& outputDirectory,
                      const std::string& prefix) const {
    makeDirectories(outputDirectory);
    const std::vector<MeshBlock> blocks = buildClusteredMeshBlocks(verts, hexes, clusteringParams);

    // 每个 block 输出一份局部 .mesh 和一份 core/ribbon 标签文件。
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const std::string base = blockBaseName(prefix, i);
        blocks[i].saveMeshFile(joinPath(outputDirectory, base + ".mesh"));
        blocks[i].saveCellLabelsFile(joinPath(outputDirectory, base + "_labels.txt"));
    }
}

void Mesh::saveBlockLabels(const std::string& outputDirectory,
                           const std::string& prefix) const {
    makeDirectories(outputDirectory);
    const std::vector<RawMeshBlock> blocks =
        buildClusteredRawMeshBlocks(verts, hexes, clusteringParams);

    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const RawMeshBlock& block = blocks[i];
        const std::string labelPath = joinPath(
            outputDirectory,
            blockBaseName(prefix, i) + "_labels.txt");
        std::ofstream out(labelPath);
        if (!out) {
            throw std::runtime_error("Failed to open label file for writing: " + labelPath);
        }

        out << "# local_cell_id global_cell_id label\n";
        out << "# label: 1=core, 0=ribbon\n";
        for (uint32_t c = 0; c < block.cells.size(); ++c) {
            const uint32_t globalCellId = c < block.globalCellIds.size() ? block.globalCellIds[c] : c;
            const uint32_t label = c < block.coreCellCount ? 1u : 0u;
            out << c << ' ' << globalCellId << ' ' << label << '\n';
        }
    }
}

Mesh Mesh::catmullClarkSubdivideImpl(bool useGpu,
                                     MeshSubdivisionTiming* timing,
                                     std::vector<RawMeshBlock>* precomputedBlocks,
                                     std::vector<std::array<uint32_t, 4>>* boundaryFaces) const {
    MeshSubdivisionTiming localTiming;
    if (boundaryFaces != nullptr) {
        boundaryFaces->clear();
    }

    std::optional<GlobalSubdivisionIndex> globalIndexStorage;
    const GlobalSubdivisionIndex* globalIndexPtr =
        static_cast<const GlobalSubdivisionIndex*>(globalSubdivisionIndex.get());
    const uint32_t activeClusterCount = effectiveClusterCount(hexes.size(), clusteringParams);
    const bool shouldPrebuildGlobalIndex = activeClusterCount > 1 || precomputedBlocks != nullptr;
    if (shouldPrebuildGlobalIndex && globalIndexPtr == nullptr) {
        globalIndexStorage = buildGlobalSubdivisionIndex(verts, hexes);
        globalIndexPtr = &*globalIndexStorage;
    }

    const auto totalBegin = std::chrono::steady_clock::now();
    if (precomputedBlocks == nullptr && activeClusterCount > 1) {
        const GlobalSubdivisionIndex& globalIndex = *globalIndexPtr;
        std::vector<Vec3> mergedVerts(globalIndex.totalVertexCount, Vec3::Zero());
        std::vector<MeshBlock::Hex> mergedCells(std::size_t(hexes.size()) * 8);

        std::vector<std::future<ProcessedSubdivisionBlock>> pendingBlocks;
        std::mutex pendingMutex;
        const auto blockPipelineBegin = std::chrono::steady_clock::now();

        ClusteredMeshBlockBuildTiming blockBuildTiming =
            buildClusteredMeshBlocksStreaming(
                verts,
                hexes,
                clusteringParams,
                [&](MeshBlock&& block) {
                    if (block.cellVerts.empty()) {
                        return;
                    }
                    std::future<ProcessedSubdivisionBlock> task = std::async(
                        std::launch::async,
                        processSubdivisionBlock,
                        std::move(block),
                        useGpu,
                        &globalIndex);
                    std::lock_guard<std::mutex> lock(pendingMutex);
                    pendingBlocks.push_back(std::move(task));
                });

        localTiming.computeCellCentroidsMs = blockBuildTiming.computeCellCentroidsMs;
        localTiming.aabbClusteringMs = blockBuildTiming.aabbClusteringMs;
        localTiming.buildBlocksMs = blockBuildTiming.buildBlockStructuresMs;
        localTiming.blocks.buildTcsrTcscMs = blockBuildTiming.buildMeshBlocksMs;

        std::vector<std::future<ProcessedSubdivisionBlock>> tasks;
        {
            std::lock_guard<std::mutex> lock(pendingMutex);
            tasks = std::move(pendingBlocks);
        }
        localTiming.pipelineDepth = static_cast<uint32_t>(tasks.size());

        const auto afterBlockBuildBegin = std::chrono::steady_clock::now();
        double localGlobalRemapWallMs = 0.0;
        std::chrono::steady_clock::time_point pointWallBegin{};
        std::chrono::steady_clock::time_point pointWallEnd{};
        for (std::future<ProcessedSubdivisionBlock>& task : tasks) {
            ProcessedSubdivisionBlock processed = task.get();
            localGlobalRemapWallMs = std::max(
                localGlobalRemapWallMs,
                processed.timing.localGlobalRemapMs);
            expandTimingRange(
                processed.timing.pointComputeBeginTime,
                processed.timing.pointComputeEndTime,
                pointWallBegin,
                pointWallEnd);
            localTiming.blocks.add(processed.timing);
            ++localTiming.processedBlocks;

            const auto mergeBegin = std::chrono::steady_clock::now();
            for (std::size_t i = 0; i < processed.vertexIds.size(); ++i) {
                mergedVerts[processed.vertexIds[i]] = processed.vertexPositions[i];
            }
            for (std::size_t i = 0; i < processed.cellIds.size(); ++i) {
                mergedCells[processed.cellIds[i]] = processed.cells[i];
            }
            if (boundaryFaces != nullptr) {
                boundaryFaces->insert(
                    boundaryFaces->end(),
                    processed.boundaryFaces.begin(),
                    processed.boundaryFaces.end());
            }
            const auto mergeEnd = std::chrono::steady_clock::now();
            localTiming.mergeDedupMs += elapsedMs(mergeBegin, mergeEnd);
        }
        localTiming.blocks.localGlobalRemapMs = localGlobalRemapWallMs;
        if (pointWallBegin != std::chrono::steady_clock::time_point{} &&
            pointWallEnd != std::chrono::steady_clock::time_point{}) {
            localTiming.blocks.pointComputeMs = elapsedMs(pointWallBegin, pointWallEnd);
        }
        localTiming.blocks.totalMs = elapsedMs(blockPipelineBegin, std::chrono::steady_clock::now());

        Mesh result;
        const auto finalBuildBegin = std::chrono::steady_clock::now();
        result.verts = std::move(mergedVerts);
        result.hexes = std::move(mergedCells);
        result.clusteringParams = clusteringParams;
        const auto finalBuildEnd = std::chrono::steady_clock::now();
        localTiming.finalRawAssemblyMs = elapsedMs(finalBuildBegin, finalBuildEnd);
        localTiming.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
        localTiming.afterBlockBuildToFinishMs =
            elapsedMs(afterBlockBuildBegin, std::chrono::steady_clock::now());
        if (timing != nullptr) {
            *timing = localTiming;
        }
        return result;
    }

    std::vector<MeshBlock> inputBlocks;
    if (precomputedBlocks == nullptr && activeClusterCount == 1) {
        const auto buildBlocksBegin = std::chrono::steady_clock::now();
        inputBlocks.push_back(buildSingleMeshBlockDirect(verts, hexes, useGpu));
        const auto buildBlocksEnd = std::chrono::steady_clock::now();
        localTiming.buildBlocksMs = elapsedMs(buildBlocksBegin, buildBlocksEnd);
        localTiming.blocks.buildTcsrTcscMs = localTiming.buildBlocksMs;
    } else if (precomputedBlocks != nullptr) {
        const auto buildBlocksBegin = std::chrono::steady_clock::now();
        inputBlocks.reserve(precomputedBlocks->size());
        for (RawMeshBlock& raw : *precomputedBlocks) {
            inputBlocks.push_back(makeMeshBlockForSubdivision(std::move(raw)));
        }
        const auto buildBlocksEnd = std::chrono::steady_clock::now();
        localTiming.buildBlocksMs = elapsedMs(buildBlocksBegin, buildBlocksEnd);
        localTiming.blocks.buildTcsrTcscMs = localTiming.buildBlocksMs;
    } else {
        ClusteredMeshBlockBuildResult blockBuild =
            buildClusteredMeshBlocksWithTiming(verts, hexes, clusteringParams);
        inputBlocks = std::move(blockBuild.blocks);
        localTiming.computeCellCentroidsMs = blockBuild.timing.computeCellCentroidsMs;
        localTiming.aabbClusteringMs = blockBuild.timing.aabbClusteringMs;
        localTiming.buildBlocksMs = blockBuild.timing.buildBlockStructuresMs;
        localTiming.blocks.buildTcsrTcscMs = blockBuild.timing.buildMeshBlocksMs;
    }

    const std::size_t singleBlock = onlyNonEmptyBlockIndex(inputBlocks);
    if (!singleBlockFastPathDisabled() &&
        singleBlock < inputBlocks.size() &&
        inputBlocks[singleBlock].coreCellCount == inputBlocks[singleBlock].cellVerts.size()) {
        const auto afterBlockBuildBegin = std::chrono::steady_clock::now();
        Mesh result = singleBlockSubdivideFastPath(
            std::move(inputBlocks[singleBlock]),
            useGpu,
            clusteringParams,
            localTiming,
            totalBegin,
            afterBlockBuildBegin,
            boundaryFaces);
        if (timing != nullptr) {
            *timing = localTiming;
        }
        return result;
    }

    if (globalIndexPtr == nullptr) {
        globalIndexStorage = buildGlobalSubdivisionIndex(verts, hexes);
        globalIndexPtr = &*globalIndexStorage;
    }
    const GlobalSubdivisionIndex& globalIndex = *globalIndexPtr;
    std::vector<Vec3> mergedVerts(globalIndex.totalVertexCount, Vec3::Zero());
    std::vector<MeshBlock::Hex> mergedCells(std::size_t(hexes.size()) * 8);

    std::deque<std::future<ProcessedSubdivisionBlock>> pendingBlocks;
    const uint32_t pipelineDepth = subdivisionPipelineDepth(useGpu, inputBlocks.size());
    localTiming.pipelineDepth = pipelineDepth;
    std::size_t nextBlock = 0;
    const auto blockProcessBegin = std::chrono::steady_clock::now();
    const auto afterBlockBuildBegin = blockProcessBegin;

    auto launchNextBlock = [&]() {
        while (nextBlock < inputBlocks.size() && inputBlocks[nextBlock].cellVerts.empty()) {
            ++nextBlock;
        }
        if (nextBlock >= inputBlocks.size()) {
            return;
        }
        pendingBlocks.push_back(std::async(
            std::launch::async,
            processSubdivisionBlock,
            std::move(inputBlocks[nextBlock]),
            useGpu,
            &globalIndex));
        ++nextBlock;
    };

    for (uint32_t i = 0; i < pipelineDepth; ++i) {
        launchNextBlock();
    }

    double localGlobalRemapWallMs = 0.0;
    std::chrono::steady_clock::time_point pointWallBegin{};
    std::chrono::steady_clock::time_point pointWallEnd{};
    while (!pendingBlocks.empty()) {
        ProcessedSubdivisionBlock processed = pendingBlocks.front().get();
        pendingBlocks.pop_front();
        launchNextBlock();

        localGlobalRemapWallMs = std::max(
            localGlobalRemapWallMs,
            processed.timing.localGlobalRemapMs);
        expandTimingRange(
            processed.timing.pointComputeBeginTime,
            processed.timing.pointComputeEndTime,
            pointWallBegin,
            pointWallEnd);
        localTiming.blocks.add(processed.timing);
        ++localTiming.processedBlocks;

        const auto mergeBegin = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < processed.vertexIds.size(); ++i) {
            mergedVerts[processed.vertexIds[i]] = processed.vertexPositions[i];
        }
        for (std::size_t i = 0; i < processed.cellIds.size(); ++i) {
            mergedCells[processed.cellIds[i]] = processed.cells[i];
        }
        if (boundaryFaces != nullptr) {
            boundaryFaces->insert(
                boundaryFaces->end(),
                processed.boundaryFaces.begin(),
                processed.boundaryFaces.end());
        }
        const auto mergeEnd = std::chrono::steady_clock::now();
        localTiming.mergeDedupMs += elapsedMs(mergeBegin, mergeEnd);
    }
    localTiming.blocks.localGlobalRemapMs = localGlobalRemapWallMs;
    if (pointWallBegin != std::chrono::steady_clock::time_point{} &&
        pointWallEnd != std::chrono::steady_clock::time_point{}) {
        localTiming.blocks.pointComputeMs = elapsedMs(pointWallBegin, pointWallEnd);
    }
    localTiming.blocks.totalMs = elapsedMs(blockProcessBegin, std::chrono::steady_clock::now());

    Mesh result;
    const auto finalBuildBegin = std::chrono::steady_clock::now();
    result.verts = std::move(mergedVerts);
    result.hexes = std::move(mergedCells);
    result.clusteringParams = clusteringParams;
    const auto finalBuildEnd = std::chrono::steady_clock::now();
    localTiming.finalRawAssemblyMs = elapsedMs(finalBuildBegin, finalBuildEnd);
    localTiming.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
    localTiming.afterBlockBuildToFinishMs =
        elapsedMs(afterBlockBuildBegin, std::chrono::steady_clock::now());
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

Mesh Mesh::catmullClarkSubdivideCpu(uint32_t levels, std::vector<MeshSubdivisionTiming>* timings) const {
    Mesh current = *this;
    if (timings != nullptr) {
        timings->clear();
        timings->reserve(levels);
    }
    for (uint32_t level = 0; level < levels; ++level) {
        MeshSubdivisionTiming levelTiming;
        current = current.catmullClarkSubdivideCpu(timings != nullptr ? &levelTiming : nullptr);
        if (timings != nullptr) {
            timings->push_back(levelTiming);
        }
    }
    return current;
}

Mesh Mesh::catmullClarkSubdivideGpu(uint32_t levels, std::vector<MeshSubdivisionTiming>* timings) const {
    Mesh current = *this;
    if (timings != nullptr) {
        timings->clear();
        timings->reserve(levels);
    }
    for (uint32_t level = 0; level < levels; ++level) {
        MeshSubdivisionTiming levelTiming;
        current = current.catmullClarkSubdivideGpu(timings != nullptr ? &levelTiming : nullptr);
        if (timings != nullptr) {
            timings->push_back(levelTiming);
        }
    }
    return current;
}

Mesh Mesh::catmullClarkSubdivideCpu(std::vector<RawMeshBlock> rawBlocks,
                                    MeshSubdivisionTiming* timing) const {
    return catmullClarkSubdivideImpl(false, timing, &rawBlocks);
}

Mesh Mesh::catmullClarkSubdivideGpu(std::vector<RawMeshBlock> rawBlocks,
                                    MeshSubdivisionTiming* timing) const {
    return catmullClarkSubdivideImpl(true, timing, &rawBlocks);
}

MeshSubdivisionWithBoundary Mesh::catmullClarkSubdivideGpuWithBoundary(MeshSubdivisionTiming* timing) const {
    MeshSubdivisionWithBoundary result;
    result.mesh = catmullClarkSubdivideImpl(true, timing, nullptr, &result.boundaryFaces);
    return result;
}

Mesh Mesh::laplacianSmoothImpl(bool useGpu,
                               uint32_t iterations,
                               float lambda,
                               bool preserveBoundary,
                               MeshSmoothingTiming* timing) const {
    MeshSmoothingTiming localTiming;
    localTiming.iterations = iterations;
    const auto totalBegin = std::chrono::steady_clock::now();

    Mesh current = *this;
    if (current.verts.empty() || current.hexes.empty() || iterations == 0 || lambda == 0.0f) {
        localTiming.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
        if (timing != nullptr) {
            *timing = localTiming;
        }
        return current;
    }

    const auto boundaryBegin = std::chrono::steady_clock::now();
    const std::vector<uint8_t> globalBoundary =
        computeGlobalBoundaryVertices(current.hexes, current.verts.size());
    localTiming.buildBoundaryMs = elapsedMs(boundaryBegin, std::chrono::steady_clock::now());

    std::shared_ptr<MeshSmoothingDeviceBoundary> deviceBoundary;
#ifdef PROJECTMESH_ENABLE_CUDA
    if (useGpu) {
        deviceBoundary = uploadSmoothingBoundaryMask(globalBoundary);
    }
#endif

    for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
        const uint32_t activeClusterCount =
            effectiveClusterCount(current.hexes.size(), current.clusteringParams);

        if (activeClusterCount == 1) {
            const auto buildBegin = std::chrono::steady_clock::now();
            MeshBlock block = useGpu
                ? buildSingleMeshBlockDirect(current.verts, current.hexes, true)
                : buildSingleMeshBlockForSmoothing(current.verts, current.hexes);
            localTiming.buildBlocksMs += elapsedMs(buildBegin, std::chrono::steady_clock::now());

            const auto afterBlockBuildBegin = std::chrono::steady_clock::now();
            ProcessedSmoothingBlock processed =
                processSmoothingBlock(
                    block,
                    globalBoundary,
                    deviceBoundary,
                    lambda,
                    preserveBoundary,
                    useGpu);
            localTiming.smoothBlockSumMs += processed.smoothMs;
            localTiming.smoothMs += processed.smoothMs;
            ++localTiming.processedBlocks;

            const auto mergeBegin = std::chrono::steady_clock::now();
            std::vector<Vec3> nextVerts = current.verts;
            for (std::size_t i = 0; i < processed.vertexIds.size(); ++i) {
                const uint32_t vertex = processed.vertexIds[i];
                if (vertex < nextVerts.size()) {
                    nextVerts[vertex] = processed.vertexPositions[i];
                }
            }
            current.verts = std::move(nextVerts);
            localTiming.mergeMs += elapsedMs(mergeBegin, std::chrono::steady_clock::now());
            localTiming.afterBlockBuildToFinishMs +=
                elapsedMs(afterBlockBuildBegin, std::chrono::steady_clock::now());
            continue;
        }

        std::vector<std::future<ProcessedSmoothingBlock>> pendingBlocks;
        std::mutex pendingMutex;
        const auto blockPipelineBegin = std::chrono::steady_clock::now();
        ClusteredMeshBlockBuildTiming blockBuildTiming =
            buildClusteredMeshBlocksStreaming(
                current.verts,
                current.hexes,
                current.clusteringParams,
                [&](MeshBlock&& block) {
                    if (block.cellVerts.empty()) {
                        return;
                    }
                    std::future<ProcessedSmoothingBlock> task = std::async(
                        std::launch::async,
                        [block = std::move(block),
                         &globalBoundary,
                         deviceBoundary,
                         lambda,
                         preserveBoundary,
                         useGpu]() {
                            return processSmoothingBlock(
                                block,
                                globalBoundary,
                                deviceBoundary,
                                lambda,
                                preserveBoundary,
                                useGpu);
                        });
                    std::lock_guard<std::mutex> lock(pendingMutex);
                    pendingBlocks.push_back(std::move(task));
                });

        localTiming.computeCellCentroidsMs += blockBuildTiming.computeCellCentroidsMs;
        localTiming.aabbClusteringMs += blockBuildTiming.aabbClusteringMs;
        localTiming.buildBlocksMs += blockBuildTiming.buildBlockStructuresMs;
        localTiming.buildTcsrTcscMs += blockBuildTiming.buildMeshBlocksMs;

        std::vector<std::future<ProcessedSmoothingBlock>> tasks;
        {
            std::lock_guard<std::mutex> lock(pendingMutex);
            tasks = std::move(pendingBlocks);
        }
        localTiming.pipelineDepth = std::max<uint32_t>(
            localTiming.pipelineDepth,
            static_cast<uint32_t>(tasks.size()));

        const auto afterBlockBuildBegin = std::chrono::steady_clock::now();
        std::vector<Vec3> accumulated(current.verts.size(), Vec3::Zero());
        std::vector<uint32_t> counts(current.verts.size(), 0);
        std::chrono::steady_clock::time_point smoothWallBegin{};
        std::chrono::steady_clock::time_point smoothWallEnd{};
        for (std::future<ProcessedSmoothingBlock>& task : tasks) {
            ProcessedSmoothingBlock processed = task.get();

            localTiming.smoothBlockSumMs += processed.smoothMs;
            expandTimingRange(
                processed.smoothBeginTime,
                processed.smoothEndTime,
                smoothWallBegin,
                smoothWallEnd);
            ++localTiming.processedBlocks;

            const auto mergeBegin = std::chrono::steady_clock::now();
            for (std::size_t i = 0; i < processed.vertexIds.size(); ++i) {
                const uint32_t vertex = processed.vertexIds[i];
                if (vertex >= accumulated.size()) {
                    continue;
                }
                accumulated[vertex] += processed.vertexPositions[i];
                ++counts[vertex];
            }
            localTiming.mergeMs += elapsedMs(mergeBegin, std::chrono::steady_clock::now());
        }
        if (smoothWallBegin != std::chrono::steady_clock::time_point{} &&
            smoothWallEnd != std::chrono::steady_clock::time_point{}) {
            localTiming.smoothMs += elapsedMs(smoothWallBegin, smoothWallEnd);
        }
        if (tasks.empty()) {
            localTiming.smoothMs += elapsedMs(blockPipelineBegin, std::chrono::steady_clock::now());
        }

        const auto finalizeBegin = std::chrono::steady_clock::now();
        std::vector<Vec3> nextVerts = current.verts;
        for (std::size_t v = 0; v < nextVerts.size(); ++v) {
            if (counts[v] > 0) {
                nextVerts[v] = accumulated[v] / static_cast<float>(counts[v]);
            }
        }
        current.verts = std::move(nextVerts);
        localTiming.mergeMs += elapsedMs(finalizeBegin, std::chrono::steady_clock::now());
        localTiming.afterBlockBuildToFinishMs +=
            elapsedMs(afterBlockBuildBegin, std::chrono::steady_clock::now());
    }

    localTiming.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
    if (timing != nullptr) {
        *timing = localTiming;
    }
    return current;
}

Mesh Mesh::laplacianSmoothCpu(uint32_t iterations,
                              float lambda,
                              bool preserveBoundary,
                              MeshSmoothingTiming* timing) const {
    return laplacianSmoothImpl(false, iterations, lambda, preserveBoundary, timing);
}

Mesh Mesh::laplacianSmoothGpu(uint32_t iterations,
                              float lambda,
                              bool preserveBoundary,
                              MeshSmoothingTiming* timing) const {
    return laplacianSmoothImpl(true, iterations, lambda, preserveBoundary, timing);
}

Mesh Mesh::caeOptimizeImpl(uint32_t iterations,
                           float lambda,
                           bool preserveBoundary,
                           MeshSmoothingTiming* timing) const {
    MeshSmoothingTiming localTiming;
    localTiming.iterations = iterations;
    const auto totalBegin = std::chrono::steady_clock::now();

    Mesh current = *this;
    if (current.verts.empty() || current.hexes.empty() || iterations == 0 || lambda == 0.0f) {
        localTiming.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
        if (timing != nullptr) {
            *timing = localTiming;
        }
        return current;
    }

    const auto boundaryBegin = std::chrono::steady_clock::now();
    const std::vector<uint8_t> globalBoundary =
        computeGlobalBoundaryVertices(current.hexes, current.verts.size());
    localTiming.buildBoundaryMs = elapsedMs(boundaryBegin, std::chrono::steady_clock::now());

    for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
        const uint32_t activeClusterCount =
            effectiveClusterCount(current.hexes.size(), current.clusteringParams);

        if (activeClusterCount == 1) {
            const auto buildBegin = std::chrono::steady_clock::now();
            MeshBlock block = buildSingleMeshBlockForSmoothing(current.verts, current.hexes);
            localTiming.buildBlocksMs += elapsedMs(buildBegin, std::chrono::steady_clock::now());

            ProcessedSmoothingBlock processed =
                processCaeOptimizationBlock(block, globalBoundary, lambda, preserveBoundary);
            localTiming.smoothMs += processed.smoothMs;
            ++localTiming.processedBlocks;

            const auto mergeBegin = std::chrono::steady_clock::now();
            std::vector<Vec3> nextVerts = current.verts;
            for (std::size_t i = 0; i < processed.vertexIds.size(); ++i) {
                const uint32_t vertex = processed.vertexIds[i];
                if (vertex < nextVerts.size()) {
                    nextVerts[vertex] = processed.vertexPositions[i];
                }
            }
            current.verts = std::move(nextVerts);
            localTiming.mergeMs += elapsedMs(mergeBegin, std::chrono::steady_clock::now());
            continue;
        }

        const auto buildBegin = std::chrono::steady_clock::now();
        std::vector<RawMeshBlock> rawBlocks =
            buildClusteredRawMeshBlocks(current.verts, current.hexes, current.clusteringParams);
        std::vector<MeshBlock> blocks;
        blocks.reserve(rawBlocks.size());
        for (RawMeshBlock& raw : rawBlocks) {
            blocks.push_back(makeMeshBlockForSubdivision(std::move(raw)));
        }
        localTiming.buildBlocksMs += elapsedMs(buildBegin, std::chrono::steady_clock::now());

        const uint32_t pipelineDepth = subdivisionPipelineDepth(false, blocks.size());
        std::deque<std::future<ProcessedSmoothingBlock>> pendingBlocks;
        std::size_t nextBlock = 0;
        auto launchNextBlock = [&]() {
            while (nextBlock < blocks.size() && blocks[nextBlock].cellVerts.empty()) {
                ++nextBlock;
            }
            if (nextBlock >= blocks.size()) {
                return;
            }
            pendingBlocks.push_back(std::async(
                std::launch::async,
                processCaeOptimizationBlock,
                std::cref(blocks[nextBlock]),
                std::cref(globalBoundary),
                lambda,
                preserveBoundary));
            ++nextBlock;
        };

        for (uint32_t i = 0; i < pipelineDepth; ++i) {
            launchNextBlock();
        }

        std::vector<Vec3> accumulated(current.verts.size(), Vec3::Zero());
        std::vector<uint32_t> counts(current.verts.size(), 0);
        while (!pendingBlocks.empty()) {
            ProcessedSmoothingBlock processed = pendingBlocks.front().get();
            pendingBlocks.pop_front();
            launchNextBlock();

            localTiming.smoothMs += processed.smoothMs;
            ++localTiming.processedBlocks;

            const auto mergeBegin = std::chrono::steady_clock::now();
            for (std::size_t i = 0; i < processed.vertexIds.size(); ++i) {
                const uint32_t vertex = processed.vertexIds[i];
                if (vertex >= accumulated.size()) {
                    continue;
                }
                accumulated[vertex] += processed.vertexPositions[i];
                ++counts[vertex];
            }
            localTiming.mergeMs += elapsedMs(mergeBegin, std::chrono::steady_clock::now());
        }

        const auto finalizeBegin = std::chrono::steady_clock::now();
        std::vector<Vec3> nextVerts = current.verts;
        for (std::size_t v = 0; v < nextVerts.size(); ++v) {
            if (counts[v] > 0) {
                nextVerts[v] = accumulated[v] / static_cast<float>(counts[v]);
            }
        }
        current.verts = std::move(nextVerts);
        localTiming.mergeMs += elapsedMs(finalizeBegin, std::chrono::steady_clock::now());
    }

    localTiming.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
    if (timing != nullptr) {
        *timing = localTiming;
    }
    return current;
}

Mesh Mesh::caeOptimizeCpu(uint32_t iterations,
                          float lambda,
                          bool preserveBoundary,
                          MeshSmoothingTiming* timing) const {
    return caeOptimizeImpl(iterations, lambda, preserveBoundary, timing);
}

void Mesh::printSummary() const {
    std::cout << "Mesh summary\n";
    std::cout << "  source vertices: " << verts.size() << '\n';
    std::cout << "  source cells:    " << hexes.size() << '\n';
}

} // namespace meshblock
