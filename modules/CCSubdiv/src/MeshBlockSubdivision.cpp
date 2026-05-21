#include "MeshBlockSubdivision.h"

#ifdef PROJECTMESH_ENABLE_CUDA
#include "MeshBlockSubdivisionCuda.cuh"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace meshblock {
namespace {

double elapsedMs(std::chrono::steady_clock::time_point begin,
                 std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

struct EdgeKey {
    uint32_t v0 = 0;
    uint32_t v1 = 0;

    bool operator==(const EdgeKey& other) const {
        return v0 == other.v0 && v1 == other.v1;
    }
};

struct EdgeKeyHash {
    std::size_t operator()(const EdgeKey& key) const {
        return (std::size_t(key.v0) << 32) ^ std::size_t(key.v1);
    }
};

EdgeKey makeEdgeKey(uint32_t a, uint32_t b) {
    return a < b ? EdgeKey{a, b} : EdgeKey{b, a};
}

uint32_t coordToHexVertex(uint32_t x, uint32_t y, uint32_t z) {
    if (x == 0 && y == 0 && z == 0) return 0;
    if (x == 2 && y == 0 && z == 0) return 1;
    if (x == 2 && y == 2 && z == 0) return 2;
    if (x == 0 && y == 2 && z == 0) return 3;
    if (x == 0 && y == 0 && z == 2) return 4;
    if (x == 2 && y == 0 && z == 2) return 5;
    if (x == 2 && y == 2 && z == 2) return 6;
    if (x == 0 && y == 2 && z == 2) return 7;
    throw std::runtime_error("Invalid hexahedron lattice corner coordinate");
}

uint32_t coordToHexFace(uint32_t x, uint32_t y, uint32_t z) {
    if (x == 1 && y == 1 && z == 0) return 0;
    if (x == 1 && y == 1 && z == 2) return 1;
    if (x == 1 && y == 0 && z == 1) return 2;
    if (x == 2 && y == 1 && z == 1) return 3;
    if (x == 1 && y == 2 && z == 1) return 4;
    if (x == 0 && y == 1 && z == 1) return 5;
    throw std::runtime_error("Invalid hexahedron lattice face coordinate");
}

std::array<uint32_t, 2> coordToHexEdgeVerts(uint32_t x, uint32_t y, uint32_t z) {
    if (x == 1 && y == 0 && z == 0) return {0, 1};
    if (x == 2 && y == 1 && z == 0) return {1, 2};
    if (x == 1 && y == 2 && z == 0) return {2, 3};
    if (x == 0 && y == 1 && z == 0) return {3, 0};
    if (x == 1 && y == 0 && z == 2) return {4, 5};
    if (x == 2 && y == 1 && z == 2) return {5, 6};
    if (x == 1 && y == 2 && z == 2) return {6, 7};
    if (x == 0 && y == 1 && z == 2) return {7, 4};
    if (x == 0 && y == 0 && z == 1) return {0, 4};
    if (x == 2 && y == 0 && z == 1) return {1, 5};
    if (x == 2 && y == 2 && z == 1) return {2, 6};
    if (x == 0 && y == 2 && z == 1) return {3, 7};
    throw std::runtime_error("Invalid hexahedron lattice edge coordinate");
}

Vec3 averagePoints(const std::vector<Vec3>& points,
                   const std::vector<uint32_t>& indices) {
    if (indices.empty()) {
        return Vec3::Zero();
    }

    Vec3 sum = Vec3::Zero();
    for (uint32_t index : indices) {
        sum += points[index];
    }
    return sum / static_cast<double>(indices.size());
}

} // namespace

MeshBlockSubdivisionResult catmullClarkSubdivideCpuRaw(const MeshBlock& block,
                                                       MeshBlockSubdivisionTiming* timing) {
    MeshBlockSubdivisionTiming localTiming;
    const auto totalBegin = std::chrono::steady_clock::now();

    if (block.vertsPos.empty() || block.cellVerts.empty()) {
        if (timing != nullptr) {
            *timing = localTiming;
        }
        return {};
    }
    if (block.cellCentroids.size() != block.cellVerts.size()) {
        throw std::runtime_error("MeshBlock subdivision requires per-cell centroids");
    }

    const uint32_t vertexCount = static_cast<uint32_t>(block.vertsPos.size());
    const uint32_t edgeCount = static_cast<uint32_t>(block.edgeVerts.size());
    const uint32_t faceCount =
        static_cast<uint32_t>(block.faceEdgesOffset.empty() ? 0 : block.faceEdgesOffset.size() - 1);
    const uint32_t cellCount = static_cast<uint32_t>(block.cellVerts.size());

    const auto pointBegin = std::chrono::steady_clock::now();
    localTiming.pointComputeBeginTime = pointBegin;

    std::vector<Vec3> edgeCenters(edgeCount, Vec3::Zero());
    for (uint32_t e = 0; e < edgeCount; ++e) {
        edgeCenters[e] =
            (block.vertsPos[block.edgeVerts[e][0]] + block.vertsPos[block.edgeVerts[e][1]]) * 0.5;
    }

    std::vector<Vec3> faceCenters(faceCount, Vec3::Zero());
    for (uint32_t f = 0; f < faceCount; ++f) {
        if (block.faceEdgesOffset[f + 1] - block.faceEdgesOffset[f] != 4) {
            throw std::runtime_error("Catmull-Clark hex subdivision requires quad faces");
        }

        Vec3 sum = Vec3::Zero();
        for (uint32_t p = block.faceEdgesOffset[f]; p < block.faceEdgesOffset[f + 1]; ++p) {
            const MeshBlock::EncodedIndex encodedEdge = block.faceEdges[p];
            const uint32_t e = MeshBlock::decodeIndex(encodedEdge);
            const uint32_t v = encodedEdge >= 0 ? block.edgeVerts[e][0] : block.edgeVerts[e][1];
            sum += block.vertsPos[v];
        }
        faceCenters[f] = sum * 0.25;
    }

    const std::vector<Vec3>& cellPoints = block.cellCentroids;
    std::vector<Vec3> facePoints(faceCount, Vec3::Zero());
    for (uint32_t f = 0; f < faceCount; ++f) {
        std::vector<uint32_t> incidentCells;
        incidentCells.reserve(block.faceCellsOffset[f + 1] - block.faceCellsOffset[f]);
        for (uint32_t p = block.faceCellsOffset[f]; p < block.faceCellsOffset[f + 1]; ++p) {
            incidentCells.push_back(MeshBlock::decodeIndex(block.faceCells[p]));
        }

        if (block.faceOnSurf[f] || incidentCells.empty()) {
            facePoints[f] = faceCenters[f];
        } else {
            facePoints[f] = (faceCenters[f] + averagePoints(cellPoints, incidentCells)) * 0.5;
        }
    }

    std::vector<Vec3> edgePoints(edgeCount, Vec3::Zero());
    for (uint32_t e = 0; e < edgeCount; ++e) {
        std::vector<uint32_t> incidentFaces;
        std::vector<uint32_t> boundaryFaces;
        std::vector<uint32_t> incidentCells;

        for (uint32_t p = block.edgeFacesOffset[e]; p < block.edgeFacesOffset[e + 1]; ++p) {
            const uint32_t f = MeshBlock::decodeIndex(block.edgeFaces[p]);
            incidentFaces.push_back(f);
            if (block.faceOnSurf[f]) {
                boundaryFaces.push_back(f);
            }
            for (uint32_t q = block.faceCellsOffset[f]; q < block.faceCellsOffset[f + 1]; ++q) {
                incidentCells.push_back(MeshBlock::decodeIndex(block.faceCells[q]));
            }
        }

        std::sort(incidentCells.begin(), incidentCells.end());
        incidentCells.erase(std::unique(incidentCells.begin(), incidentCells.end()), incidentCells.end());

        if (block.edgeOnSurf[e] && !boundaryFaces.empty()) {
            edgePoints[e] = (edgeCenters[e] + averagePoints(facePoints, boundaryFaces)) * 0.5;
            continue;
        }

        Vec3 sum = edgeCenters[e];
        double weight = 1.0;
        if (!incidentFaces.empty()) {
            sum += averagePoints(facePoints, incidentFaces);
            weight += 1.0;
        }
        if (!incidentCells.empty()) {
            sum += averagePoints(cellPoints, incidentCells);
            weight += 1.0;
        }
        edgePoints[e] = sum / weight;
    }

    std::vector<Vec3> vertexPoints(vertexCount, Vec3::Zero());
    for (uint32_t v = 0; v < vertexCount; ++v) {
        std::vector<uint32_t> incidentEdges;
        std::vector<uint32_t> boundaryEdges;
        std::vector<uint32_t> incidentFaces;
        std::vector<uint32_t> boundaryFaces;
        std::vector<uint32_t> incidentCells;

        for (uint32_t p = block.vertEdgesOffset[v]; p < block.vertEdgesOffset[v + 1]; ++p) {
            const uint32_t e = MeshBlock::decodeIndex(block.vertEdges[p]);
            incidentEdges.push_back(e);
            if (block.edgeOnSurf[e]) {
                boundaryEdges.push_back(e);
            }
            for (uint32_t q = block.edgeFacesOffset[e]; q < block.edgeFacesOffset[e + 1]; ++q) {
                const uint32_t f = MeshBlock::decodeIndex(block.edgeFaces[q]);
                incidentFaces.push_back(f);
                if (block.faceOnSurf[f]) {
                    boundaryFaces.push_back(f);
                }
                for (uint32_t r = block.faceCellsOffset[f]; r < block.faceCellsOffset[f + 1]; ++r) {
                    incidentCells.push_back(MeshBlock::decodeIndex(block.faceCells[r]));
                }
            }
        }

        std::sort(incidentFaces.begin(), incidentFaces.end());
        incidentFaces.erase(std::unique(incidentFaces.begin(), incidentFaces.end()), incidentFaces.end());
        std::sort(boundaryFaces.begin(), boundaryFaces.end());
        boundaryFaces.erase(std::unique(boundaryFaces.begin(), boundaryFaces.end()), boundaryFaces.end());
        std::sort(incidentCells.begin(), incidentCells.end());
        incidentCells.erase(std::unique(incidentCells.begin(), incidentCells.end()), incidentCells.end());

        if (block.vertOnSurf[v] && !boundaryFaces.empty() && !boundaryEdges.empty()) {
            const double n = static_cast<double>(boundaryFaces.size());
            const Vec3 faceAverage = averagePoints(facePoints, boundaryFaces);
            const Vec3 edgeAverage = averagePoints(edgeCenters, boundaryEdges);
            vertexPoints[v] = (faceAverage + 2.0 * edgeAverage + (n - 3.0) * block.vertsPos[v]) / n;
            continue;
        }

        Vec3 sum = block.vertsPos[v];
        double weight = 1.0;
        if (!incidentEdges.empty()) {
            sum += averagePoints(edgePoints, incidentEdges);
            weight += 1.0;
        }
        if (!incidentFaces.empty()) {
            sum += averagePoints(facePoints, incidentFaces);
            weight += 1.0;
        }
        if (!incidentCells.empty()) {
            sum += averagePoints(cellPoints, incidentCells);
            weight += 1.0;
        }
        vertexPoints[v] = sum / weight;
    }

    const uint32_t edgePointOffset = vertexCount;
    const uint32_t facePointOffset = edgePointOffset + edgeCount;
    const uint32_t cellPointOffset = facePointOffset + faceCount;

    std::vector<Vec3> newVerts;
    newVerts.reserve(std::size_t(vertexCount) + edgeCount + faceCount + cellCount);
    newVerts.insert(newVerts.end(), vertexPoints.begin(), vertexPoints.end());
    newVerts.insert(newVerts.end(), edgePoints.begin(), edgePoints.end());
    newVerts.insert(newVerts.end(), facePoints.begin(), facePoints.end());
    newVerts.insert(newVerts.end(), cellPoints.begin(), cellPoints.end());
    const auto pointEnd = std::chrono::steady_clock::now();
    localTiming.pointComputeEndTime = pointEnd;
    localTiming.pointComputeMs = elapsedMs(pointBegin, pointEnd);

    const auto topologyBegin = std::chrono::steady_clock::now();
    std::unordered_map<EdgeKey, uint32_t, EdgeKeyHash> edgeLookup;
    edgeLookup.reserve(edgeCount);
    for (uint32_t e = 0; e < edgeCount; ++e) {
        edgeLookup.emplace(makeEdgeKey(block.edgeVerts[e][0], block.edgeVerts[e][1]), e);
    }

    auto latticePoint = [&](uint32_t cell, uint32_t x, uint32_t y, uint32_t z) -> uint32_t {
        const uint32_t middleCount =
            (x == 1 ? 1u : 0u) + (y == 1 ? 1u : 0u) + (z == 1 ? 1u : 0u);
        const MeshBlock::Hex& hex = block.cellVerts[cell];

        if (middleCount == 0) {
            return hex[coordToHexVertex(x, y, z)];
        }
        if (middleCount == 1) {
            const std::array<uint32_t, 2> localEdge = coordToHexEdgeVerts(x, y, z);
            const EdgeKey key = makeEdgeKey(hex[localEdge[0]], hex[localEdge[1]]);
            const auto it = edgeLookup.find(key);
            if (it == edgeLookup.end()) {
                throw std::runtime_error("Subdivision could not find a local edge in TCSR");
            }
            return edgePointOffset + it->second;
        }
        if (middleCount == 2) {
            const uint32_t localFace = coordToHexFace(x, y, z);
            const uint32_t face =
                MeshBlock::decodeIndex(block.cellFaces[block.cellFacesOffset[cell] + localFace]);
            return facePointOffset + face;
        }
        return cellPointOffset + cell;
    };

    std::vector<MeshBlock::Hex> newCells;
    newCells.reserve(std::size_t(cellCount) * 8);
    for (uint32_t c = 0; c < cellCount; ++c) {
        for (uint32_t z = 0; z < 2; ++z) {
            for (uint32_t y = 0; y < 2; ++y) {
                for (uint32_t x = 0; x < 2; ++x) {
                    newCells.push_back(MeshBlock::Hex{
                        latticePoint(c, x, y, z),
                        latticePoint(c, x + 1, y, z),
                        latticePoint(c, x + 1, y + 1, z),
                        latticePoint(c, x, y + 1, z),
                        latticePoint(c, x, y, z + 1),
                        latticePoint(c, x + 1, y, z + 1),
                        latticePoint(c, x + 1, y + 1, z + 1),
                        latticePoint(c, x, y + 1, z + 1)
                    });
                }
            }
        }
    }
    const auto topologyEnd = std::chrono::steady_clock::now();
    localTiming.childTopologyMs = elapsedMs(topologyBegin, topologyEnd);

    MeshBlockSubdivisionResult result;
    result.coreCellCount = static_cast<uint32_t>(
        std::min<std::size_t>(std::size_t(block.coreCellCount) * 8, newCells.size()));
    result.verts = std::move(newVerts);
    result.cells = std::move(newCells);
    localTiming.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
    if (timing != nullptr) {
        *timing = localTiming;
    }

    return result;
}

MeshBlock catmullClarkSubdivideCpu(const MeshBlock& block, MeshBlockSubdivisionTiming* timing) {
    MeshBlockSubdivisionTiming rawTiming;
    MeshBlockSubdivisionResult raw = catmullClarkSubdivideCpuRaw(block, &rawTiming);

    const auto buildBegin = std::chrono::steady_clock::now();
    MeshBlock subdivided;
    subdivided.buildFromHexes(std::move(raw.verts), std::move(raw.cells));
    const auto buildEnd = std::chrono::steady_clock::now();
    rawTiming.buildTcsrTcscMs += elapsedMs(buildBegin, buildEnd);
    rawTiming.totalMs += rawTiming.buildTcsrTcscMs;

    subdivided.blockId = block.blockId;
    subdivided.coreCellCount = raw.coreCellCount;
    if (timing != nullptr) {
        *timing = rawTiming;
    }
    return subdivided;
}

MeshBlock catmullClarkSubdivideCpu(const MeshBlock& block) {
    return catmullClarkSubdivideCpu(block, nullptr);
}

MeshBlock MeshBlock::catmullClarkSubdivideCpu() const {
    return meshblock::catmullClarkSubdivideCpu(*this);
}

MeshBlock catmullClarkSubdivideGpu(const MeshBlock& block, MeshBlockSubdivisionTiming* timing) {
#ifdef PROJECTMESH_ENABLE_CUDA
    return catmullClarkSubdivideCuda(block, timing);
#else
    return catmullClarkSubdivideCpu(block, timing);
#endif
}

MeshBlockSubdivisionResult catmullClarkSubdivideGpuRaw(const MeshBlock& block,
                                                       MeshBlockSubdivisionTiming* timing) {
#ifdef PROJECTMESH_ENABLE_CUDA
    return catmullClarkSubdivideCudaRaw(block, timing);
#else
    return catmullClarkSubdivideCpuRaw(block, timing);
#endif
}

MeshBlockSubdivisionResult catmullClarkSubdivideGpuRawWithGlobalCells(
    const MeshBlock& block,
    const std::vector<uint32_t>& localToGlobal,
    MeshBlockSubdivisionTiming* timing) {
#ifdef PROJECTMESH_ENABLE_CUDA
    return catmullClarkSubdivideCudaRawWithGlobalCells(block, localToGlobal, timing);
#else
    MeshBlockSubdivisionResult result = catmullClarkSubdivideCpuRaw(block, timing);
    for (MeshBlock::Hex& cell : result.cells) {
        for (uint32_t& vertex : cell) {
            vertex = localToGlobal[vertex];
        }
    }
    return result;
#endif
}

MeshBlock catmullClarkSubdivideGpu(const MeshBlock& block) {
    return catmullClarkSubdivideGpu(block, nullptr);
}

MeshBlock MeshBlock::catmullClarkSubdivideGpu() const {
    return meshblock::catmullClarkSubdivideGpu(*this);
}

} // namespace meshblock
