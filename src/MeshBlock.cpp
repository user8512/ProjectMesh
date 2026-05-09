#include "MeshBlock.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace meshblock {
namespace {

// 六面体的 6 个面，每个面用 4 个局部顶点编号表示。
// 该顺序会影响 face->edge 和 cell->face 中保存的方向符号。
constexpr uint32_t HEX_FACES[6][4] = {
    {0, 3, 2, 1},
    {4, 5, 6, 7},
    {0, 1, 5, 4},
    {1, 2, 6, 5},
    {2, 3, 7, 6},
    {3, 0, 4, 7}
};

// 无向边 key：较小顶点放前，保证同一条边只有一个全局 id。
struct EdgeKey {
    uint32_t v0 = 0;
    uint32_t v1 = 0;

    bool operator==(const EdgeKey& other) const {
        return v0 == other.v0 && v1 == other.v1;
    }
};

// 无向面 key：排序后的 4 个顶点编号用于合并共享面。
struct FaceKey {
    std::array<uint32_t, 4> v{};

    bool operator==(const FaceKey& other) const {
        return v == other.v;
    }
};

struct EdgeKeyHash {
    std::size_t operator()(const EdgeKey& key) const {
        return (std::size_t(key.v0) << 32) ^ std::size_t(key.v1);
    }
};

struct FaceKeyHash {
    std::size_t operator()(const FaceKey& key) const {
        std::size_t h = 1469598103934665603ull;
        for (uint32_t x : key.v) {
            h ^= std::size_t(x);
            h *= 1099511628211ull;
        }
        return h;
    }
};

// FaceRecord 保存首次遇到某个面的方向，用于判断共享面朝向是否相反。
struct FaceRecord {
    uint32_t id = 0;
    std::array<uint32_t, 4> orientedVerts{};
};

// TCSRView/TCSRStorage 用于把 top-down 关系转置成 bottom-up 关系。
// indices 中的正负号表示局部方向，转置时保留符号。
struct TCSRView {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    const std::vector<uint32_t>* offsets = nullptr;
    const std::vector<MeshBlock::EncodedIndex>* indices = nullptr;
};

struct TCSRStorage {
    std::vector<uint32_t> offsets;
    std::vector<MeshBlock::EncodedIndex> indices;
};

EdgeKey makeEdgeKey(uint32_t a, uint32_t b) {
    return a < b ? EdgeKey{a, b} : EdgeKey{b, a};
}

FaceKey makeFaceKey(std::array<uint32_t, 4> face) {
    std::sort(face.begin(), face.end());
    return FaceKey{face};
}

bool sameOrientedQuad(const std::array<uint32_t, 4>& a,
                      const std::array<uint32_t, 4>& b) {
    for (uint32_t shift = 0; shift < 4; ++shift) {
        bool ok = true;
        for (uint32_t i = 0; i < 4; ++i) {
            if (a[i] != b[(i + shift) % 4]) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

// 判断两个四边形是否方向相反。共享面正常情况下应当相反。
bool reversedOrientedQuad(const std::array<uint32_t, 4>& a,
                          const std::array<uint32_t, 4>& b) {
    for (uint32_t shift = 0; shift < 4; ++shift) {
        bool ok = true;
        for (uint32_t i = 0; i < 4; ++i) {
            if (a[i] != b[(shift + 4 - i) % 4]) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

bool hasDuplicateVerts(const MeshBlock::Hex& hex) {
    auto sorted = hex;
    std::sort(sorted.begin(), sorted.end());
    return std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end();
}

// 根据 offset 生成每行元素个数数组，便于后续 GPU 或调试端直接读取。
void fillNumsFromOffsets(const std::vector<uint32_t>& offsets,
                         std::vector<uint32_t>& nums) {
    nums.clear();
    if (offsets.empty()) return;
    nums.reserve(offsets.size() - 1);
    for (std::size_t i = 0; i + 1 < offsets.size(); ++i) {
        nums.push_back(offsets[i + 1] - offsets[i]);
    }
}

// 通用 CSR 转置。输入 row -> signed col，输出 col -> signed row。
TCSRStorage transposeTCSR(const TCSRView& src) {
    TCSRStorage dst;
    dst.offsets.assign(std::size_t(src.ncols) + 1, 0);
    dst.indices.resize(src.indices->size());

    for (MeshBlock::EncodedIndex encoded : *src.indices) {
        const uint32_t col = MeshBlock::decodeIndex(encoded);
        if (col >= src.ncols) {
            throw std::runtime_error("TCSR transpose found an out-of-range column index");
        }
        ++dst.offsets[std::size_t(col) + 1];
    }

    for (std::size_t i = 1; i < dst.offsets.size(); ++i) {
        dst.offsets[i] += dst.offsets[i - 1];
    }

    std::vector<uint32_t> cursor = dst.offsets;
    for (uint32_t row = 0; row < src.nrows; ++row) {
        for (uint32_t p = (*src.offsets)[row]; p < (*src.offsets)[std::size_t(row) + 1]; ++p) {
            const MeshBlock::EncodedIndex encoded = (*src.indices)[p];
            const uint32_t col = MeshBlock::decodeIndex(encoded);
            const bool positive = encoded >= 0;
            const uint32_t dstPos = cursor[col]++;
            dst.indices[dstPos] = MeshBlock::encode(row, positive);
        }
    }

    return dst;
}

std::string nextToken(std::istream& in) {
    std::string token;
    if (!(in >> token)) {
        throw std::runtime_error("Unexpected end of file while reading .mesh");
    }
    return token;
}

uint32_t readCountAfterSectionToken(std::istream& in) {
    uint64_t count = 0;
    if (!(in >> count) || count > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Invalid .mesh section count");
    }
    return static_cast<uint32_t>(count);
}

} // namespace

MeshBlock::MeshBlock(const std::string& meshFileName) {
    loadMeshFile(meshFileName);
}

void MeshBlock::clear() {
    vertsPos.clear();
    cellVerts.clear();
    blockId = 0;
    coreCellCount = 0;
    globalVertIds.clear();
    globalCellIds.clear();
    edgeVerts.clear();
    faceEdges.clear();
    cellFaces.clear();
    edgeVertsOffset.clear();
    faceEdgesOffset.clear();
    cellFacesOffset.clear();
    edgeNums.clear();
    faceEdgesNums.clear();
    cellFacesNums.clear();
    vertEdges.clear();
    edgeFaces.clear();
    faceCells.clear();
    vertEdgesOffset.clear();
    edgeFacesOffset.clear();
    faceCellsOffset.clear();
    vertEdgesNums.clear();
    edgeFacesNums.clear();
    faceCellsNums.clear();
    vertOnSurf.clear();
    edgeOnSurf.clear();
    faceOnSurf.clear();
    duplicateCellVerts = 0;
    invalidFaceOrientation = 0;
    sharedFaceOrientationConflicts = 0;
}

void MeshBlock::loadMeshFile(const std::string& meshFileName) {
    std::ifstream in(meshFileName);
    if (!in) {
        throw std::runtime_error("Failed to open mesh file: " + meshFileName);
    }

    std::vector<Vec3> verts;
    std::vector<Hex> hexes;

    // 当前 minimal reader 只支持 MEDIT .mesh 中的 Vertices/Hexahedra/End。
    while (in) {
        std::string token;
        if (!(in >> token)) break;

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
            throw std::runtime_error("Unsupported .mesh section in minimal reader: " + token);
        }
    }

    buildFromHexes(std::move(verts), std::move(hexes));
}

void MeshBlock::saveMeshFile(const std::string& meshFileName) const {
    std::ofstream out(meshFileName);
    if (!out) {
        throw std::runtime_error("Failed to open mesh file for writing: " + meshFileName);
    }

    out << "MeshVersionFormatted 1\n";
    out << "Dimension 3\n";
    out << "Vertices " << vertsPos.size() << "\n";
    out << std::setprecision(17);
    for (const Vec3& p : vertsPos) {
        out << p[0] << ' ' << p[1] << ' ' << p[2] << " 0\n";
    }

    out << "Hexahedra " << cellVerts.size() << "\n";
    for (const Hex& hex : cellVerts) {
        for (uint32_t i = 0; i < 8; ++i) {
            out << (hex[i] + 1) << ' ';
        }
        out << "0\n";
    }
    out << "End\n";
}

void MeshBlock::saveCellLabelsFile(const std::string& labelFileName) const {
    std::ofstream out(labelFileName);
    if (!out) {
        throw std::runtime_error("Failed to open label file for writing: " + labelFileName);
    }

    out << "# local_cell_id global_cell_id label\n";
    out << "# label: 1=core, 0=ribbon\n";
    for (uint32_t c = 0; c < cellVerts.size(); ++c) {
        const uint32_t globalCellId = c < globalCellIds.size() ? globalCellIds[c] : c;
        const uint32_t label = c < coreCellCount ? 1u : 0u;
        out << c << ' ' << globalCellId << ' ' << label << '\n';
    }
}

void MeshBlock::buildFromHexes(std::vector<Vec3> verts, std::vector<Hex> hexes) {
    clear();
    vertsPos = std::move(verts);
    cellVerts = std::move(hexes);
    coreCellCount = static_cast<uint32_t>(cellVerts.size());
    globalVertIds.resize(vertsPos.size());
    for (uint32_t v = 0; v < globalVertIds.size(); ++v) {
        globalVertIds[v] = v;
    }
    globalCellIds.resize(cellVerts.size());
    for (uint32_t c = 0; c < globalCellIds.size(); ++c) {
        globalCellIds[c] = c;
    }

    std::unordered_map<EdgeKey, uint32_t, EdgeKeyHash> edgeMap;
    std::unordered_map<FaceKey, FaceRecord, FaceKeyHash> faceMap;
    edgeMap.reserve(cellVerts.size() * 12);
    faceMap.reserve(cellVerts.size() * 6);

    edgeVerts.reserve(cellVerts.size() * 12);
    faceEdges.reserve(cellVerts.size() * 24);
    cellFaces.reserve(cellVerts.size() * 6);
    faceEdgesOffset.push_back(0);
    cellFacesOffset.push_back(0);

    // 在构建 face->edge 时按需创建无向边，并复用已有边 id。
    auto getOrCreateEdge = [&](uint32_t a, uint32_t b) -> uint32_t {
        const EdgeKey key = makeEdgeKey(a, b);
        auto it = edgeMap.find(key);
        if (it != edgeMap.end()) {
            return it->second;
        }

        const uint32_t id = static_cast<uint32_t>(edgeVerts.size());
        edgeMap.emplace(key, id);
        edgeVerts.push_back({key.v0, key.v1});
        return id;
    };

    // 第一遍遍历 cell：构建 edge、face，并写入 faceEdges/cellFaces。
    for (uint32_t c = 0; c < cellVerts.size(); ++c) {
        const Hex& hex = cellVerts[c];
        if (hasDuplicateVerts(hex)) {
            ++duplicateCellVerts;
        }

        for (uint32_t lf = 0; lf < 6; ++lf) {
            std::array<uint32_t, 4> currentFace = {
                hex[HEX_FACES[lf][0]],
                hex[HEX_FACES[lf][1]],
                hex[HEX_FACES[lf][2]],
                hex[HEX_FACES[lf][3]]
            };

            for (uint32_t v : currentFace) {
                if (v >= vertsPos.size()) {
                    throw std::runtime_error("Hexahedra vertex index out of range");
                }
            }

            const FaceKey faceKey = makeFaceKey(currentFace);
            auto fit = faceMap.find(faceKey);
            uint32_t faceId = 0;
            bool positive = true;

            if (fit == faceMap.end()) {
                // 首次遇到该面：创建 face，并记录其 4 条有向边。
                faceId = static_cast<uint32_t>(faceMap.size());
                faceMap.emplace(faceKey, FaceRecord{faceId, currentFace});

                for (uint32_t i = 0; i < 4; ++i) {
                    const uint32_t a = currentFace[i];
                    const uint32_t b = currentFace[(i + 1) % 4];
                    const uint32_t edgeId = getOrCreateEdge(a, b);
                    const bool edgePositive = edgeVerts[edgeId][0] == a && edgeVerts[edgeId][1] == b;
                    faceEdges.push_back(encode(edgeId, edgePositive));
                }
                faceEdgesOffset.push_back(static_cast<uint32_t>(faceEdges.size()));
            } else {
                // 已存在共享面：只在 cellFaces 中引用已有 face，并记录相对方向。
                faceId = fit->second.id;
                const auto& canonical = fit->second.orientedVerts;
                if (sameOrientedQuad(currentFace, canonical)) {
                    positive = true;
                    ++sharedFaceOrientationConflicts;
                } else if (reversedOrientedQuad(currentFace, canonical)) {
                    positive = false;
                } else {
                    positive = true;
                    ++invalidFaceOrientation;
                }
            }

            cellFaces.push_back(encode(faceId, positive));
        }
        cellFacesOffset.push_back(static_cast<uint32_t>(cellFaces.size()));
    }

    // edgeVerts 是固定每行 2 个顶点，也整理成 CSR 风格 offset。
    edgeVertsOffset.reserve(edgeVerts.size() + 1);
    edgeVertsOffset.push_back(0);
    for (std::size_t e = 0; e < edgeVerts.size(); ++e) {
        edgeVertsOffset.push_back(static_cast<uint32_t>((e + 1) * 2));
    }

    fillNumsFromOffsets(edgeVertsOffset, edgeNums);
    fillNumsFromOffsets(faceEdgesOffset, faceEdgesNums);
    fillNumsFromOffsets(cellFacesOffset, cellFacesNums);

    // 通过转置 top-down 关系得到 bottom-up TCSC。
    TCSRStorage edgeFaceStorage = transposeTCSR(TCSRView{
        static_cast<uint32_t>(faceEdgesOffset.size() - 1),
        static_cast<uint32_t>(edgeVerts.size()),
        &faceEdgesOffset,
        &faceEdges
    });
    edgeFacesOffset = std::move(edgeFaceStorage.offsets);
    edgeFaces = std::move(edgeFaceStorage.indices);

    TCSRStorage faceCellStorage = transposeTCSR(TCSRView{
        static_cast<uint32_t>(cellFacesOffset.size() - 1),
        static_cast<uint32_t>(faceEdgesOffset.size() - 1),
        &cellFacesOffset,
        &cellFaces
    });
    faceCellsOffset = std::move(faceCellStorage.offsets);
    faceCells = std::move(faceCellStorage.indices);

    // vertEdges 不能由前面的矩阵直接转置得到，这里按 edgeVerts 手动建立。
    vertEdgesOffset.assign(vertsPos.size() + 1, 0);
    for (uint32_t e = 0; e < edgeVerts.size(); ++e) {
        ++vertEdgesOffset[std::size_t(edgeVerts[e][0]) + 1];
        ++vertEdgesOffset[std::size_t(edgeVerts[e][1]) + 1];
    }
    for (std::size_t i = 1; i < vertEdgesOffset.size(); ++i) {
        vertEdgesOffset[i] += vertEdgesOffset[i - 1];
    }
    vertEdges.resize(edgeVerts.size() * 2);
    std::vector<uint32_t> cursor = vertEdgesOffset;
    for (uint32_t e = 0; e < edgeVerts.size(); ++e) {
        const uint32_t v0 = edgeVerts[e][0];
        const uint32_t v1 = edgeVerts[e][1];
        vertEdges[cursor[v0]++] = encode(e, true);
        vertEdges[cursor[v1]++] = encode(e, false);
    }

    fillNumsFromOffsets(vertEdgesOffset, vertEdgesNums);
    fillNumsFromOffsets(edgeFacesOffset, edgeFacesNums);
    fillNumsFromOffsets(faceCellsOffset, faceCellsNums);

    // 边界标记：只有一个 incident cell 的 face 是表面 face。
    faceOnSurf.assign(faceEdgesOffset.size() - 1, false);
    for (uint32_t f = 0; f < faceOnSurf.size(); ++f) {
        const uint32_t incidentCells = faceCellsOffset[f + 1] - faceCellsOffset[f];
        faceOnSurf[f] = incidentCells == 1;
    }

    edgeOnSurf.assign(edgeVerts.size(), false);
    for (uint32_t e = 0; e < edgeOnSurf.size(); ++e) {
        for (uint32_t p = edgeFacesOffset[e]; p < edgeFacesOffset[e + 1]; ++p) {
            const uint32_t f = decodeIndex(edgeFaces[p]);
            if (faceOnSurf[f]) {
                edgeOnSurf[e] = true;
                break;
            }
        }
    }

    vertOnSurf.assign(vertsPos.size(), false);
    for (uint32_t v = 0; v < vertOnSurf.size(); ++v) {
        for (uint32_t p = vertEdgesOffset[v]; p < vertEdgesOffset[v + 1]; ++p) {
            const uint32_t e = decodeIndex(vertEdges[p]);
            if (edgeOnSurf[e]) {
                vertOnSurf[v] = true;
                break;
            }
        }
    }
}

MeshBlockStats MeshBlock::stats() const {
    MeshBlockStats s;
    s.numVerts = static_cast<uint32_t>(vertsPos.size());
    s.numEdges = static_cast<uint32_t>(edgeVerts.size());
    s.numFaces = static_cast<uint32_t>(faceEdgesOffset.empty() ? 0 : faceEdgesOffset.size() - 1);
    s.numCells = static_cast<uint32_t>(cellVerts.size());

    s.boundaryVerts = static_cast<uint32_t>(std::count(vertOnSurf.begin(), vertOnSurf.end(), true));
    s.boundaryEdges = static_cast<uint32_t>(std::count(edgeOnSurf.begin(), edgeOnSurf.end(), true));
    s.boundaryFaces = static_cast<uint32_t>(std::count(faceOnSurf.begin(), faceOnSurf.end(), true));

    for (uint32_t f = 0; f < s.numFaces; ++f) {
        if (faceCellsOffset[f + 1] - faceCellsOffset[f] > 2) {
            ++s.nonManifoldFaces;
        }
    }

    s.duplicateCellVerts = duplicateCellVerts;
    s.invalidFaceOrientation = invalidFaceOrientation;
    s.sharedFaceOrientationConflicts = sharedFaceOrientationConflicts;
    s.coreCells = coreCellCount;
    s.ribbonCells = s.numCells >= coreCellCount ? s.numCells - coreCellCount : 0;
    return s;
}

void MeshBlock::printSummary() const {
    const MeshBlockStats s = stats();
    std::cout << "MeshBlock summary\n";
    std::cout << "  vertices: " << s.numVerts << '\n';
    std::cout << "  edges:    " << s.numEdges << '\n';
    std::cout << "  faces:    " << s.numFaces << '\n';
    std::cout << "  cells:    " << s.numCells << '\n';
    std::cout << "  core cells:   " << s.coreCells << '\n';
    std::cout << "  ribbon cells: " << s.ribbonCells << '\n';
    std::cout << "  faceEdges nnz: " << faceEdges.size() << '\n';
    std::cout << "  cellFaces nnz: " << cellFaces.size() << '\n';
    std::cout << "  vertEdges nnz: " << vertEdges.size() << '\n';
    std::cout << "  edgeFaces nnz: " << edgeFaces.size() << '\n';
    std::cout << "  faceCells nnz: " << faceCells.size() << '\n';
    std::cout << "  boundary vertices: " << s.boundaryVerts << '\n';
    std::cout << "  boundary edges:    " << s.boundaryEdges << '\n';
    std::cout << "  boundary faces:    " << s.boundaryFaces << '\n';
    std::cout << "  non-manifold faces: " << s.nonManifoldFaces << '\n';
    std::cout << "  duplicate-cell-verts: " << s.duplicateCellVerts << '\n';
    std::cout << "  invalid face orientations: " << s.invalidFaceOrientation << '\n';
    std::cout << "  shared-face orientation conflicts: " << s.sharedFaceOrientationConflicts << '\n';
}

MeshBlock::EncodedIndex MeshBlock::encode(Index index, bool positive) {
    if (index > static_cast<Index>(std::numeric_limits<EncodedIndex>::max())) {
        throw std::runtime_error("TCSR index exceeds int32_t encoding range");
    }
    return positive ? static_cast<EncodedIndex>(index) : -static_cast<EncodedIndex>(index) - 1;
}

MeshBlock::Index MeshBlock::decodeIndex(EncodedIndex encoded) {
    return encoded >= 0 ? static_cast<Index>(encoded) : static_cast<Index>(-encoded - 1);
}

int MeshBlock::decodeSign(EncodedIndex encoded) {
    return encoded >= 0 ? 1 : -1;
}

} // namespace meshblock
