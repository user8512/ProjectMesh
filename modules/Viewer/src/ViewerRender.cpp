#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "ViewerRender.h"

#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

namespace meshblock::viewer {

struct FaceKey {
    std::array<uint32_t, 4> verts{};

    bool operator==(const FaceKey& other) const {
        return verts == other.verts;
    }
};

struct FaceKeyHash {
    std::size_t operator()(const FaceKey& key) const {
        std::size_t h = 1469598103934665603ull;
        for (uint32_t v : key.verts) {
            h ^= static_cast<std::size_t>(v);
            h *= 1099511628211ull;
        }
        return h;
    }
};

struct FaceOccurrence {
    std::array<uint32_t, 4> verts{};
    uint32_t incidentHead = std::numeric_limits<uint32_t>::max();
    uint32_t incidentCount = 0;
    uint32_t sourceCell = std::numeric_limits<uint32_t>::max();
};

struct FaceIncidentNode {
    uint32_t cell = 0;
    uint32_t next = std::numeric_limits<uint32_t>::max();
};

struct VisibleFaceCandidate {
    std::array<uint32_t, 4> verts{};
    uint32_t visibleIncidentCount = 0;
    uint32_t sourceCell = std::numeric_limits<uint32_t>::max();
};

struct VisibleFaceSource {
    std::array<uint32_t, 4> verts{};
    uint32_t cell = std::numeric_limits<uint32_t>::max();
};

struct WorkRange {
    std::size_t begin = 0;
    std::size_t end = 0;
};


const std::array<std::array<uint32_t, 4>, 6> kHexFaces = {{
    {{0, 3, 2, 1}},
    {{4, 5, 6, 7}},
    {{0, 1, 5, 4}},
    {{1, 2, 6, 5}},
    {{2, 3, 7, 6}},
    {{3, 0, 4, 7}},
}};


glm::vec3 toGlm(const Vec3& p) {
    return glm::vec3(static_cast<float>(p[0]),
                     static_cast<float>(p[1]),
                     static_cast<float>(p[2]));
}

FaceKey makeFaceKey(std::array<uint32_t, 4> verts) {
    std::sort(verts.begin(), verts.end());
    return FaceKey{verts};
}

glm::vec3 faceNormal(const std::array<glm::vec3, 4>& p) {
    glm::vec3 n = glm::cross(p[1] - p[0], p[2] - p[0]);
    if (glm::dot(n, n) < 1.0e-20f) {
        n = glm::cross(p[2] - p[0], p[3] - p[0]);
    }
    if (glm::dot(n, n) < 1.0e-20f) {
        return glm::vec3(0.0f, 0.0f, 1.0f);
    }
    return glm::normalize(n);
}

glm::vec3 qualityColor(float value) {
    if (value < 0.0f) {
        return glm::vec3(0.45f, 0.12f, 0.58f);
    }

    struct Stop {
        float x;
        glm::vec3 color;
    };
    constexpr std::array<Stop, 5> stops{{
        {0.00f, glm::vec3(0.98f, 0.88f, 0.18f)},
        {0.30f, glm::vec3(0.76f, 0.64f, 0.10f)},
        {0.55f, glm::vec3(0.22f, 0.72f, 0.32f)},
        {0.78f, glm::vec3(0.12f, 0.70f, 0.86f)},
        {1.00f, glm::vec3(0.12f, 0.20f, 0.78f)},
    }};

    const float t = std::clamp(value, 0.0f, 1.0f);
    for (std::size_t i = 1; i < stops.size(); ++i) {
        if (t <= stops[i].x) {
            const float u = (t - stops[i - 1].x) / (stops[i].x - stops[i - 1].x);
            return glm::mix(stops[i - 1].color, stops[i].color, u);
        }
    }
    return stops.back().color;
}

glm::vec3 colorForFace(const SourceFace& face, const std::vector<float>* cellScalars) {
    if (cellScalars == nullptr ||
        face.sourceCell == std::numeric_limits<uint32_t>::max() ||
        face.sourceCell >= cellScalars->size()) {
        return glm::vec3(1.0f);
    }
    return qualityColor((*cellScalars)[face.sourceCell]);
}

bool cellPassesMask(uint32_t cellId, const std::vector<uint8_t>* cellMask) {
    return cellMask == nullptr || (cellId < cellMask->size() && (*cellMask)[cellId] != 0);
}

std::vector<WorkRange> makeWorkRanges(std::size_t count, std::size_t minItemsPerThread) {
    if (count == 0) {
        return {};
    }

    const uint32_t hardwareThreads = std::max(1u, std::thread::hardware_concurrency());
    const std::size_t maxThreadsByWork = std::max<std::size_t>(1, (count + minItemsPerThread - 1) / minItemsPerThread);
    const std::size_t threadCount = std::min<std::size_t>(hardwareThreads, maxThreadsByWork);
    std::vector<WorkRange> ranges;
    ranges.reserve(threadCount);

    const std::size_t base = count / threadCount;
    const std::size_t extra = count % threadCount;
    std::size_t begin = 0;
    for (std::size_t thread = 0; thread < threadCount; ++thread) {
        const std::size_t size = base + (thread < extra ? 1 : 0);
        ranges.push_back(WorkRange{begin, begin + size});
        begin += size;
    }
    return ranges;
}

template <typename Fn>
void parallelForRanges(const std::vector<WorkRange>& ranges, Fn&& fn) {
    if (ranges.empty()) {
        return;
    }
    if (ranges.size() == 1) {
        fn(0, ranges[0].begin, ranges[0].end);
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(ranges.size() - 1);
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        workers.emplace_back([&, i]() {
            fn(i, ranges[i].begin, ranges[i].end);
        });
    }
    fn(0, ranges[0].begin, ranges[0].end);
    for (std::thread& worker : workers) {
        worker.join();
    }
}

RenderSource buildRenderSource(const std::vector<Vec3>& positions,
                               const std::vector<MeshBlock::Hex>& cells,
                               RenderSourceMode mode) {
    RenderSource source;
    source.cells = &cells;
    if (positions.empty() || cells.empty()) {
        return source;
    }

    source.positions.reserve(positions.size());
    source.originalVertexIds.reserve(positions.size());
    for (const Vec3& p : positions) {
        const glm::vec3 gp = toGlm(p);
        source.positions.push_back(gp);
        source.originalVertexIds.push_back(static_cast<uint32_t>(source.originalVertexIds.size()));
        source.bounds.min = glm::min(source.bounds.min, gp);
        source.bounds.max = glm::max(source.bounds.max, gp);
    }

    if (mode == RenderSourceMode::SurfaceOnly) {
        struct BoundaryFace {
            std::array<uint32_t, 4> verts{};
            uint32_t cell = std::numeric_limits<uint32_t>::max();
        };

        std::unordered_map<FaceKey, BoundaryFace, FaceKeyHash> boundaryFaces;
        boundaryFaces.reserve(cells.size());

        for (uint32_t cellId = 0; cellId < cells.size(); ++cellId) {
            const MeshBlock::Hex& cell = cells[cellId];
            for (const auto& face : kHexFaces) {
                std::array<uint32_t, 4> faceVerts{};
                for (uint32_t i = 0; i < 4; ++i) {
                    const uint32_t v = cell[face[i]];
                    if (v >= source.positions.size()) {
                        throw std::runtime_error("Cell vertex index out of range while building render source");
                    }
                    faceVerts[i] = v;
                }

                const FaceKey key = makeFaceKey(faceVerts);
                const auto found = boundaryFaces.find(key);
                if (found == boundaryFaces.end()) {
                    boundaryFaces.emplace(key, BoundaryFace{faceVerts, cellId});
                } else {
                    boundaryFaces.erase(found);
                }
            }
        }

        source.faces.reserve(boundaryFaces.size());
        for (const auto& item : boundaryFaces) {
            SourceFace face;
            face.verts = item.second.verts;
            face.incidentOffset = 0;
            face.incidentCount = 1;
            face.sourceCell = item.second.cell;
            source.faces.push_back(face);
        }
        return source;
    }

    std::unordered_map<FaceKey, uint32_t, FaceKeyHash> faceMap;
    std::vector<FaceOccurrence> occurrences;
    std::vector<FaceIncidentNode> incidentNodes;
    faceMap.reserve(cells.size() * kHexFaces.size());
    occurrences.reserve(cells.size() * 3);
    if (mode == RenderSourceMode::FullClipping) {
        incidentNodes.reserve(cells.size() * kHexFaces.size());
    }

    for (uint32_t cellId = 0; cellId < cells.size(); ++cellId) {
        const MeshBlock::Hex& cell = cells[cellId];
        for (const auto& face : kHexFaces) {
            std::array<uint32_t, 4> faceVerts{};
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t v = cell[face[i]];
                if (v >= source.positions.size()) {
                    throw std::runtime_error("Cell vertex index out of range while building render source");
                }
                faceVerts[i] = v;
            }

            const FaceKey key = makeFaceKey(faceVerts);
            const auto found = faceMap.find(key);
            if (found == faceMap.end()) {
                const uint32_t faceId = static_cast<uint32_t>(occurrences.size());
                faceMap.emplace(key, faceId);
                FaceOccurrence occurrence;
                occurrence.verts = faceVerts;
                occurrence.sourceCell = cellId;
                if (mode == RenderSourceMode::FullClipping) {
                    occurrence.incidentHead = static_cast<uint32_t>(incidentNodes.size());
                    incidentNodes.push_back(FaceIncidentNode{cellId, std::numeric_limits<uint32_t>::max()});
                }
                occurrence.incidentCount = 1;
                occurrences.push_back(occurrence);
            } else {
                FaceOccurrence& occurrence = occurrences[found->second];
                if (mode == RenderSourceMode::FullClipping) {
                    incidentNodes.push_back(FaceIncidentNode{
                        cellId,
                        occurrence.incidentHead,
                    });
                    occurrence.incidentHead = static_cast<uint32_t>(incidentNodes.size() - 1);
                }
                ++occurrence.incidentCount;
            }
        }
    }

    source.faces.reserve(occurrences.size());
    if (mode == RenderSourceMode::FullClipping) {
        uint64_t incidentTotal = 0;
        for (const FaceOccurrence& occurrence : occurrences) {
            incidentTotal += occurrence.incidentCount;
        }
        if (incidentTotal > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Render source face incidence exceeds 32-bit indexing");
        }
        source.faceCells.reserve(static_cast<std::size_t>(incidentTotal));
    }

    for (const FaceOccurrence& occurrence : occurrences) {
        SourceFace face;
        face.verts = occurrence.verts;
        face.incidentOffset = mode == RenderSourceMode::FullClipping
            ? static_cast<uint32_t>(source.faceCells.size())
            : 0;
        face.incidentCount = occurrence.incidentCount;
        face.sourceCell = occurrence.sourceCell;
        if (mode == RenderSourceMode::FullClipping) {
            for (uint32_t node = occurrence.incidentHead;
                 node != std::numeric_limits<uint32_t>::max();
                 node = incidentNodes[node].next) {
                source.faceCells.push_back(incidentNodes[node].cell);
            }
        }
        source.faces.push_back(face);
    }

    return source;
}

RenderSource buildRenderSourceFromBoundaryFaces(
    const std::vector<Vec3>& positions,
    const std::vector<std::array<uint32_t, 4>>& boundaryFaces) {
    RenderSource source;
    if (positions.empty() || boundaryFaces.empty()) {
        return source;
    }

    std::unordered_map<uint32_t, uint32_t> boundaryVertexToLocal;
    boundaryVertexToLocal.reserve(boundaryFaces.size() * 2);
    source.positions.reserve(boundaryFaces.size() * 2);
    source.originalVertexIds.reserve(boundaryFaces.size() * 2);
    source.faces.reserve(boundaryFaces.size());

    for (const auto& boundaryFace : boundaryFaces) {
        SourceFace face;
        face.incidentOffset = 0;
        face.incidentCount = 1;
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t globalVertex = boundaryFace[i];
            if (globalVertex >= positions.size()) {
                throw std::runtime_error("Boundary face vertex index out of range while building render source");
            }
            const auto found = boundaryVertexToLocal.find(globalVertex);
            if (found != boundaryVertexToLocal.end()) {
                face.verts[i] = found->second;
                continue;
            }

            const uint32_t localVertex = static_cast<uint32_t>(source.positions.size());
            boundaryVertexToLocal.emplace(globalVertex, localVertex);
            const glm::vec3 gp = toGlm(positions[globalVertex]);
            source.positions.push_back(gp);
            source.originalVertexIds.push_back(globalVertex);
            source.bounds.min = glm::min(source.bounds.min, gp);
            source.bounds.max = glm::max(source.bounds.max, gp);
            face.verts[i] = localVertex;
        }
        source.faces.push_back(face);
    }
    return source;
}

void rebuildRenderMesh(const RenderSource& source,
                       const ClipPlane& clip,
                       RenderMesh& render,
                       std::vector<uint8_t>& visibleCells,
                       const std::vector<float>* cellScalars,
                       const std::vector<uint8_t>* cellMask) {
    render.vertices.clear();
    render.triangleIndices.clear();
    render.lineIndices.clear();
    render.boundaryFaces = 0;
    render.visibleCells = 0;
    render.bounds = source.bounds;

    if (source.positions.empty() || source.faces.empty()) {
        return;
    }
    if (clip.enabled && source.faceCells.empty()) {
        throw std::runtime_error("Clip rendering requires a full clipping render source");
    }

    const bool hasCells = source.cells != nullptr;
    if (!hasCells && clip.enabled) {
        throw std::runtime_error("Clip rendering requires source cells");
    }

    if (clip.enabled) {
        const auto& cells = *source.cells;
        visibleCells.assign(cells.size(), 0);
        const glm::vec3 meshCenter = 0.5f * (source.bounds.min + source.bounds.max);
        const std::vector<WorkRange> cellRanges = makeWorkRanges(cells.size(), 32768);
        std::vector<uint32_t> visibleCellCounts(cellRanges.size(), 0);
        parallelForRanges(cellRanges, [&](std::size_t rangeId, std::size_t begin, std::size_t end) {
            uint32_t localVisibleCells = 0;
            for (std::size_t cellId = begin; cellId < end; ++cellId) {
                const MeshBlock::Hex& cell = cells[cellId];
                bool visible = cellPassesMask(static_cast<uint32_t>(cellId), cellMask);
                for (uint32_t v : cell) {
                    if (!visible) {
                        break;
                    }
                    const float signedDistance = glm::dot(source.positions[v] - meshCenter, clip.normal) - clip.offset;
                    if (signedDistance < 0.0f) {
                        visible = false;
                        break;
                    }
                }
                visibleCells[cellId] = visible ? 1 : 0;
                localVisibleCells += visible ? 1u : 0u;
            }
            visibleCellCounts[rangeId] = localVisibleCells;
        });

        for (uint32_t count : visibleCellCounts) {
            render.visibleCells += count;
        }
    } else {
        if (hasCells && cellMask != nullptr) {
            visibleCells.assign(source.cells->size(), 0);
            for (std::size_t cellId = 0; cellId < source.cells->size(); ++cellId) {
                if (cellPassesMask(static_cast<uint32_t>(cellId), cellMask)) {
                    visibleCells[cellId] = 1;
                    ++render.visibleCells;
                }
            }
        } else {
            visibleCells.clear();
            render.visibleCells = hasCells ? static_cast<uint32_t>(source.cells->size()) : 0;
        }
    }

    const auto visibleIncidentCountForFace = [&](const SourceFace& face) {
        uint32_t visibleIncidentCount = 0;
        if (clip.enabled) {
            for (uint32_t i = 0; i < face.incidentCount; ++i) {
                const uint32_t cellId = source.faceCells[face.incidentOffset + i];
                visibleIncidentCount += visibleCells[cellId] ? 1u : 0u;
                if (visibleIncidentCount > 1) {
                    break;
                }
            }
        } else if (cellMask != nullptr) {
            if (!source.faceCells.empty()) {
                for (uint32_t i = 0; i < face.incidentCount; ++i) {
                    const uint32_t cellId = source.faceCells[face.incidentOffset + i];
                    visibleIncidentCount += cellPassesMask(cellId, cellMask) ? 1u : 0u;
                    if (visibleIncidentCount > 1) {
                        break;
                    }
                }
            } else if (face.sourceCell != std::numeric_limits<uint32_t>::max()) {
                visibleIncidentCount = cellPassesMask(face.sourceCell, cellMask) ? 1u : 0u;
            }
        } else {
            visibleIncidentCount = face.incidentCount;
        }
        return visibleIncidentCount;
    };

    const std::vector<WorkRange> faceRanges = makeWorkRanges(source.faces.size(), 32768);
    std::vector<uint32_t> visibleFaceCounts(faceRanges.size(), 0);
    parallelForRanges(faceRanges, [&](std::size_t rangeId, std::size_t begin, std::size_t end) {
        uint32_t localVisibleFaces = 0;
        for (std::size_t faceId = begin; faceId < end; ++faceId) {
            localVisibleFaces += visibleIncidentCountForFace(source.faces[faceId]) == 1 ? 1u : 0u;
        }
        visibleFaceCounts[rangeId] = localVisibleFaces;
    });

    uint64_t visibleFaceCount64 = 0;
    for (uint32_t count : visibleFaceCounts) {
        visibleFaceCount64 += count;
    }
    if (visibleFaceCount64 > std::numeric_limits<uint32_t>::max() / 8) {
        throw std::runtime_error("Visible render mesh exceeds 32-bit index limits");
    }
    const uint32_t visibleFaceCount = static_cast<uint32_t>(visibleFaceCount64);
    render.boundaryFaces = visibleFaceCount;

    const std::size_t vertexCount = static_cast<std::size_t>(visibleFaceCount) * 4;
    const std::size_t triangleIndexCount = static_cast<std::size_t>(visibleFaceCount) * 6;
    const std::size_t lineIndexCount = static_cast<std::size_t>(visibleFaceCount) * 8;
    if (render.vertices.capacity() < vertexCount) {
        render.vertices.reserve(vertexCount);
    }
    if (render.triangleIndices.capacity() < triangleIndexCount) {
        render.triangleIndices.reserve(triangleIndexCount);
    }
    if (render.lineIndices.capacity() < lineIndexCount) {
        render.lineIndices.reserve(lineIndexCount);
    }
    render.vertices.resize(vertexCount);
    render.triangleIndices.resize(triangleIndexCount);
    render.lineIndices.resize(lineIndexCount);

    std::vector<uint32_t> faceWriteOffsets(faceRanges.size(), 0);
    uint32_t faceWriteOffset = 0;
    for (std::size_t i = 0; i < faceRanges.size(); ++i) {
        faceWriteOffsets[i] = faceWriteOffset;
        faceWriteOffset += visibleFaceCounts[i];
    }

    parallelForRanges(faceRanges, [&](std::size_t rangeId, std::size_t begin, std::size_t end) {
        uint32_t outputFace = faceWriteOffsets[rangeId];
        for (std::size_t faceId = begin; faceId < end; ++faceId) {
            const SourceFace& face = source.faces[faceId];
            if (visibleIncidentCountForFace(face) != 1) {
                continue;
            }

            std::array<glm::vec3, 4> p{};
            for (uint32_t i = 0; i < 4; ++i) {
                p[i] = source.positions[face.verts[i]];
            }

            const glm::vec3 n = faceNormal(p);
            const glm::vec3 color = colorForFace(face, cellScalars);
            const uint32_t base = outputFace * 4;
            for (uint32_t i = 0; i < 4; ++i) {
                render.vertices[base + i] = RenderVertex{p[i], n, color};
            }

            const uint32_t triangleBase = outputFace * 6;
            render.triangleIndices[triangleBase + 0] = base + 0;
            render.triangleIndices[triangleBase + 1] = base + 1;
            render.triangleIndices[triangleBase + 2] = base + 2;
            render.triangleIndices[triangleBase + 3] = base + 0;
            render.triangleIndices[triangleBase + 4] = base + 2;
            render.triangleIndices[triangleBase + 5] = base + 3;

            const uint32_t lineBase = outputFace * 8;
            render.lineIndices[lineBase + 0] = base + 0;
            render.lineIndices[lineBase + 1] = base + 1;
            render.lineIndices[lineBase + 2] = base + 1;
            render.lineIndices[lineBase + 3] = base + 2;
            render.lineIndices[lineBase + 4] = base + 2;
            render.lineIndices[lineBase + 5] = base + 3;
            render.lineIndices[lineBase + 6] = base + 3;
            render.lineIndices[lineBase + 7] = base + 0;

            ++outputFace;
        }
    });
}

void rebuildLargeClipRenderMesh(const RenderSource& surfaceSource,
                                const std::vector<Vec3>& positions,
                                const std::vector<MeshBlock::Hex>& cells,
                                const ClipPlane& clip,
                                RenderMesh& render,
                                const std::vector<float>* cellScalars,
                                const std::vector<uint8_t>* cellMask) {
    render.vertices.clear();
    render.triangleIndices.clear();
    render.lineIndices.clear();
    render.boundaryFaces = 0;
    render.visibleCells = 0;
    render.bounds = surfaceSource.bounds;

    if (!clip.enabled || surfaceSource.positions.empty()) {
        return;
    }

    const glm::vec3 meshCenter = 0.5f * (surfaceSource.bounds.min + surfaceSource.bounds.max);
    const auto signedDistance = [&](const glm::vec3& p) {
        return glm::dot(p - meshCenter, clip.normal) - clip.offset;
    };
    const auto globalSignedDistance = [&](uint32_t vertexId) {
        return signedDistance(toGlm(positions[vertexId]));
    };

    std::unordered_map<FaceKey, uint8_t, FaceKeyHash> surfaceFaceKeys;
    surfaceFaceKeys.reserve(surfaceSource.faces.size() * 2 + 1);
    for (const SourceFace& face : surfaceSource.faces) {
        std::array<uint32_t, 4> globalFaceVerts{};
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t localVertex = face.verts[i];
            if (localVertex >= surfaceSource.originalVertexIds.size()) {
                throw std::runtime_error("Render source is missing original vertex ids for large clipping");
            }
            globalFaceVerts[i] = surfaceSource.originalVertexIds[localVertex];
        }
        surfaceFaceKeys.emplace(makeFaceKey(globalFaceVerts), 1);
    }

    const std::vector<WorkRange> cellRanges = makeWorkRanges(cells.size(), 32768);
    std::vector<uint32_t> visibleCellCounts(cellRanges.size(), 0);
    std::vector<std::vector<FaceKey>> candidateFaceKeys(cellRanges.size());

    parallelForRanges(cellRanges, [&](std::size_t rangeId, std::size_t begin, std::size_t end) {
        std::vector<FaceKey>& localCandidates = candidateFaceKeys[rangeId];
        localCandidates.reserve((end - begin) / 8);
        uint32_t localVisibleCells = 0;
        for (std::size_t cellId = begin; cellId < end; ++cellId) {
            if (!cellPassesMask(static_cast<uint32_t>(cellId), cellMask)) {
                continue;
            }
            const MeshBlock::Hex& cell = cells[cellId];
            std::array<float, 8> distances{};
            bool allFront = true;
            bool anyFront = false;
            bool anyBack = false;
            for (uint32_t i = 0; i < 8; ++i) {
                distances[i] = globalSignedDistance(cell[i]);
                allFront = allFront && distances[i] >= 0.0f;
                anyFront = anyFront || distances[i] >= 0.0f;
                anyBack = anyBack || distances[i] < 0.0f;
            }

            if (allFront) {
                ++localVisibleCells;
                continue;
            }
            if (!anyFront || !anyBack) {
                continue;
            }

            for (const auto& face : kHexFaces) {
                bool faceFront = true;
                std::array<uint32_t, 4> faceVerts{};
                for (uint32_t i = 0; i < 4; ++i) {
                    const uint32_t corner = face[i];
                    faceFront = faceFront && distances[corner] >= 0.0f;
                    faceVerts[i] = cell[corner];
                }
                if (faceFront) {
                    localCandidates.push_back(makeFaceKey(faceVerts));
                }
            }
        }
        visibleCellCounts[rangeId] = localVisibleCells;
    });

    uint64_t candidateCount = 0;
    for (const auto& localCandidates : candidateFaceKeys) {
        candidateCount += localCandidates.size();
    }

    std::unordered_map<FaceKey, uint8_t, FaceKeyHash> candidateFaces;
    candidateFaces.reserve(static_cast<std::size_t>(candidateCount * 2 + 1));
    for (const auto& localCandidates : candidateFaceKeys) {
        for (const FaceKey& key : localCandidates) {
            candidateFaces.emplace(key, 1);
        }
    }

    for (uint32_t count : visibleCellCounts) {
        render.visibleCells += count;
    }

    std::vector<std::vector<VisibleFaceSource>> localVisibleFaces(cellRanges.size());
    if (!candidateFaces.empty() || !surfaceFaceKeys.empty()) {
        parallelForRanges(cellRanges, [&](std::size_t rangeId, std::size_t begin, std::size_t end) {
            std::vector<VisibleFaceSource>& out = localVisibleFaces[rangeId];
            out.reserve((end - begin) / 8);
            for (std::size_t cellId = begin; cellId < end; ++cellId) {
                if (!cellPassesMask(static_cast<uint32_t>(cellId), cellMask)) {
                    continue;
                }
                const MeshBlock::Hex& cell = cells[cellId];
                bool allFront = true;
                for (uint32_t vertexId : cell) {
                    if (globalSignedDistance(vertexId) < 0.0f) {
                        allFront = false;
                        break;
                    }
                }
                if (!allFront) {
                    continue;
                }

                for (const auto& face : kHexFaces) {
                    std::array<uint32_t, 4> faceVerts{};
                    for (uint32_t i = 0; i < 4; ++i) {
                        faceVerts[i] = cell[face[i]];
                    }
                    const FaceKey key = makeFaceKey(faceVerts);
                    if (surfaceFaceKeys.find(key) != surfaceFaceKeys.end() ||
                        candidateFaces.find(key) != candidateFaces.end()) {
                        out.push_back(VisibleFaceSource{faceVerts, static_cast<uint32_t>(cellId)});
                    }
                }
            }
        });
    }

    std::unordered_map<FaceKey, VisibleFaceCandidate, FaceKeyHash> visibleFaces;
    std::size_t visibleFaceEstimate = 0;
    for (const auto& faces : localVisibleFaces) {
        visibleFaceEstimate += faces.size();
    }
    visibleFaces.reserve(visibleFaceEstimate * 2 + 1);
    for (const auto& faces : localVisibleFaces) {
        for (const VisibleFaceSource& sourceFace : faces) {
            VisibleFaceCandidate& face = visibleFaces[makeFaceKey(sourceFace.verts)];
            if (face.visibleIncidentCount == 0) {
                face.verts = sourceFace.verts;
                face.sourceCell = sourceFace.cell;
            }
            ++face.visibleIncidentCount;
        }
    }

    std::size_t visibleFaceCount = 0;
    for (const auto& item : visibleFaces) {
        visibleFaceCount += item.second.visibleIncidentCount == 1 ? 1u : 0u;
    }
    if (visibleFaceCount > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max() / 8)) {
        throw std::runtime_error("Visible render mesh exceeds 32-bit index limits");
    }
    render.boundaryFaces = static_cast<uint32_t>(visibleFaceCount);

    const std::size_t vertexCount = visibleFaceCount * 4;
    render.vertices.resize(vertexCount);
    render.triangleIndices.resize(visibleFaceCount * 6);
    render.lineIndices.resize(visibleFaceCount * 8);

    const auto writeFace = [&](std::size_t outputFace, const std::array<glm::vec3, 4>& p, const glm::vec3& color) {
        const glm::vec3 n = faceNormal(p);
        const uint32_t base = static_cast<uint32_t>(outputFace * 4);
        for (uint32_t i = 0; i < 4; ++i) {
            render.vertices[base + i] = RenderVertex{p[i], n, color};
        }

        const uint32_t triangleBase = static_cast<uint32_t>(outputFace * 6);
        render.triangleIndices[triangleBase + 0] = base + 0;
        render.triangleIndices[triangleBase + 1] = base + 1;
        render.triangleIndices[triangleBase + 2] = base + 2;
        render.triangleIndices[triangleBase + 3] = base + 0;
        render.triangleIndices[triangleBase + 4] = base + 2;
        render.triangleIndices[triangleBase + 5] = base + 3;

        const uint32_t lineBase = static_cast<uint32_t>(outputFace * 8);
        render.lineIndices[lineBase + 0] = base + 0;
        render.lineIndices[lineBase + 1] = base + 1;
        render.lineIndices[lineBase + 2] = base + 1;
        render.lineIndices[lineBase + 3] = base + 2;
        render.lineIndices[lineBase + 4] = base + 2;
        render.lineIndices[lineBase + 5] = base + 3;
        render.lineIndices[lineBase + 6] = base + 3;
        render.lineIndices[lineBase + 7] = base + 0;
    };

    std::size_t outputFace = 0;
    for (const auto& item : visibleFaces) {
        if (item.second.visibleIncidentCount != 1) {
            continue;
        }
        std::array<glm::vec3, 4> p{};
        for (uint32_t i = 0; i < 4; ++i) {
            p[i] = toGlm(positions[item.second.verts[i]]);
        }
        const SourceFace colorFace{{}, 0, 0, item.second.sourceCell};
        writeFace(outputFace++, p, colorForFace(colorFace, cellScalars));
    }
}


GLuint compileShader(GLenum type, const char* source) {
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint length = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
        std::string log(static_cast<std::size_t>(length), '\0');
        glGetShaderInfoLog(shader, length, nullptr, log.data());
        glDeleteShader(shader);
        throw std::runtime_error("Shader compile failed: " + log);
    }

    return shader;
}


GLuint createComputeProgram(const char* source) {
    const GLuint shader = compileShader(GL_COMPUTE_SHADER, source);
    const GLuint program = glCreateProgram();
    glAttachShader(program, shader);
    glLinkProgram(program);
    glDeleteShader(shader);

    GLint ok = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint length = 0;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
        std::string log(static_cast<std::size_t>(length), '\0');
        glGetProgramInfoLog(program, length, nullptr, log.data());
        glDeleteProgram(program);
        throw std::runtime_error("Compute program link failed: " + log);
    }

    return program;
}

template <typename T>
GLuint createStorageBuffer(const std::vector<T>& data) {
    GLuint buffer = 0;
    glCreateBuffers(1, &buffer);
    glNamedBufferData(buffer,
                      static_cast<GLsizeiptr>(data.size() * sizeof(T)),
                      data.empty() ? nullptr : data.data(),
                      GL_STATIC_DRAW);
    return buffer;
}

GpuMesh uploadRenderMesh(const RenderMesh& render) {
    GpuMesh gpu;
    gpu.triangleIndexCount = static_cast<GLsizei>(render.triangleIndices.size());
    gpu.lineIndexCount = static_cast<GLsizei>(render.lineIndices.size());

    glCreateVertexArrays(1, &gpu.vao);
    glCreateBuffers(1, &gpu.vbo);
    glNamedBufferData(gpu.vbo,
                      static_cast<GLsizeiptr>(render.vertices.size() * sizeof(RenderVertex)),
                      render.vertices.data(),
                      GL_STATIC_DRAW);

    glVertexArrayVertexBuffer(gpu.vao, 0, gpu.vbo, 0, sizeof(RenderVertex));
    glEnableVertexArrayAttrib(gpu.vao, 0);
    glVertexArrayAttribFormat(gpu.vao, 0, 3, GL_FLOAT, GL_FALSE, offsetof(RenderVertex, position));
    glVertexArrayAttribBinding(gpu.vao, 0, 0);
    glEnableVertexArrayAttrib(gpu.vao, 1);
    glVertexArrayAttribFormat(gpu.vao, 1, 3, GL_FLOAT, GL_FALSE, offsetof(RenderVertex, normal));
    glVertexArrayAttribBinding(gpu.vao, 1, 0);
    glEnableVertexArrayAttrib(gpu.vao, 2);
    glVertexArrayAttribFormat(gpu.vao, 2, 3, GL_FLOAT, GL_FALSE, offsetof(RenderVertex, color));
    glVertexArrayAttribBinding(gpu.vao, 2, 0);

    glCreateBuffers(1, &gpu.triangleEbo);
    glNamedBufferData(gpu.triangleEbo,
                      static_cast<GLsizeiptr>(render.triangleIndices.size() * sizeof(uint32_t)),
                      render.triangleIndices.data(),
                      GL_STATIC_DRAW);

    glCreateBuffers(1, &gpu.lineEbo);
    glNamedBufferData(gpu.lineEbo,
                      static_cast<GLsizeiptr>(render.lineIndices.size() * sizeof(uint32_t)),
                      render.lineIndices.data(),
                      GL_STATIC_DRAW);

    return gpu;
}

void updateGpuMesh(GpuMesh& gpu, const RenderMesh& render) {
    gpu.triangleIndexCount = static_cast<GLsizei>(render.triangleIndices.size());
    gpu.lineIndexCount = static_cast<GLsizei>(render.lineIndices.size());
    glNamedBufferData(gpu.vbo,
                      static_cast<GLsizeiptr>(render.vertices.size() * sizeof(RenderVertex)),
                      render.vertices.empty() ? nullptr : render.vertices.data(),
                      GL_DYNAMIC_DRAW);
    glNamedBufferData(gpu.triangleEbo,
                      static_cast<GLsizeiptr>(render.triangleIndices.size() * sizeof(uint32_t)),
                      render.triangleIndices.empty() ? nullptr : render.triangleIndices.data(),
                      GL_DYNAMIC_DRAW);
    glNamedBufferData(gpu.lineEbo,
                      static_cast<GLsizeiptr>(render.lineIndices.size() * sizeof(uint32_t)),
                      render.lineIndices.empty() ? nullptr : render.lineIndices.data(),
                      GL_DYNAMIC_DRAW);
}

void destroyGpuMesh(GpuMesh& gpu) {
    glDeleteBuffers(1, &gpu.lineEbo);
    glDeleteBuffers(1, &gpu.triangleEbo);
    glDeleteBuffers(1, &gpu.vbo);
    glDeleteVertexArrays(1, &gpu.vao);
    gpu = {};
}


const char* kVisibilityComputeShader = R"GLSL(
#version 450 core
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer Positions { vec4 positions[]; };
layout(std430, binding = 1) readonly buffer Cells { uint cells[]; };
layout(std430, binding = 2) writeonly buffer VisibleCells { uint visibleCells[]; };
layout(std430, binding = 3) buffer Counters { uint counters[]; };

uniform uint uCellCount;
uniform vec3 uClipNormal;
uniform float uClipOffset;
uniform vec3 uMeshCenter;

void main() {
    uint cellId = gl_GlobalInvocationID.x;
    if (cellId >= uCellCount) {
        return;
    }

    bool visible = true;
    uint cellBase = cellId * 8u;
    for (uint i = 0u; i < 8u; ++i) {
        uint vertexId = cells[cellBase + i];
        vec3 p = positions[vertexId].xyz;
        float signedDistance = dot(p - uMeshCenter, uClipNormal) - uClipOffset;
        if (signedDistance < 0.0) {
            visible = false;
            break;
        }
    }

    visibleCells[cellId] = visible ? 1u : 0u;
    if (visible) {
        atomicAdd(counters[1], 1u);
    }
}
)GLSL";

const char* kFaceCountComputeShader = R"GLSL(
#version 450 core
layout(local_size_x = 256) in;

layout(std430, binding = 2) readonly buffer VisibleCells { uint visibleCells[]; };
layout(std430, binding = 3) buffer Counters { uint counters[]; };
layout(std430, binding = 4) readonly buffer FaceVerts { uint faceVerts[]; };
layout(std430, binding = 5) readonly buffer FaceIncidents { uint faceIncidents[]; };
layout(std430, binding = 6) readonly buffer FaceCells { uint faceCells[]; };

uniform uint uFaceCount;

uint visibleIncidentCount(uint faceId) {
    uint offset = faceIncidents[faceId * 2u + 0u];
    uint count = faceIncidents[faceId * 2u + 1u];
    uint visibleCount = 0u;
    for (uint i = 0u; i < count; ++i) {
        uint cellId = faceCells[offset + i];
        visibleCount += visibleCells[cellId] != 0u ? 1u : 0u;
        if (visibleCount > 1u) {
            break;
        }
    }
    return visibleCount;
}

void main() {
    uint faceId = gl_GlobalInvocationID.x;
    if (faceId >= uFaceCount) {
        return;
    }
    if (visibleIncidentCount(faceId) == 1u) {
        atomicAdd(counters[0], 1u);
    }
}
)GLSL";

const char* kFaceEmitComputeShader = R"GLSL(
#version 450 core
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer Positions { vec4 positions[]; };
layout(std430, binding = 2) readonly buffer VisibleCells { uint visibleCells[]; };
layout(std430, binding = 3) buffer Counters { uint counters[]; };
layout(std430, binding = 4) readonly buffer FaceVerts { uint faceVerts[]; };
layout(std430, binding = 5) readonly buffer FaceIncidents { uint faceIncidents[]; };
layout(std430, binding = 6) readonly buffer FaceCells { uint faceCells[]; };
layout(std430, binding = 7) writeonly buffer OutVertices { float outVertices[]; };
layout(std430, binding = 8) writeonly buffer OutTriangles { uint outTriangles[]; };
layout(std430, binding = 9) writeonly buffer OutLines { uint outLines[]; };
layout(std430, binding = 10) readonly buffer QualityValues { float qualityValues[]; };

uniform uint uFaceCount;
uniform int uUseQuality;

uint visibleIncidentCell(uint faceId, out uint visibleCount) {
    uint offset = faceIncidents[faceId * 2u + 0u];
    uint count = faceIncidents[faceId * 2u + 1u];
    visibleCount = 0u;
    uint visibleCell = 0xffffffffu;
    for (uint i = 0u; i < count; ++i) {
        uint cellId = faceCells[offset + i];
        if (visibleCells[cellId] != 0u) {
            visibleCell = cellId;
            ++visibleCount;
            if (visibleCount > 1u) {
                break;
            }
        }
    }
    return visibleCell;
}

vec3 qualityColor(float value) {
    if (value < 0.0) {
        return vec3(0.45, 0.12, 0.58);
    }

    float t = clamp(value, 0.0, 1.0);
    if (t <= 0.30) {
        float u = t / 0.30;
        return mix(vec3(0.98, 0.88, 0.18), vec3(0.76, 0.64, 0.10), u);
    }
    if (t <= 0.55) {
        float u = (t - 0.30) / 0.25;
        return mix(vec3(0.76, 0.64, 0.10), vec3(0.22, 0.72, 0.32), u);
    }
    if (t <= 0.78) {
        float u = (t - 0.55) / 0.23;
        return mix(vec3(0.22, 0.72, 0.32), vec3(0.12, 0.70, 0.86), u);
    }

    float u = (t - 0.78) / 0.22;
    return mix(vec3(0.12, 0.70, 0.86), vec3(0.12, 0.20, 0.78), u);
}

vec3 faceNormal(vec3 p0, vec3 p1, vec3 p2, vec3 p3) {
    vec3 n = cross(p1 - p0, p2 - p0);
    if (dot(n, n) < 1.0e-20) {
        n = cross(p2 - p0, p3 - p0);
    }
    if (dot(n, n) < 1.0e-20) {
        return vec3(0.0, 0.0, 1.0);
    }
    return normalize(n);
}

void writeVertex(uint vertexSlot, vec3 p, vec3 n, vec3 color) {
    uint base = vertexSlot * 9u;
    outVertices[base + 0u] = p.x;
    outVertices[base + 1u] = p.y;
    outVertices[base + 2u] = p.z;
    outVertices[base + 3u] = n.x;
    outVertices[base + 4u] = n.y;
    outVertices[base + 5u] = n.z;
    outVertices[base + 6u] = color.r;
    outVertices[base + 7u] = color.g;
    outVertices[base + 8u] = color.b;
}

void main() {
    uint faceId = gl_GlobalInvocationID.x;
    if (faceId >= uFaceCount) {
        return;
    }
    uint visibleCount = 0u;
    uint visibleCell = visibleIncidentCell(faceId, visibleCount);
    if (visibleCount != 1u) {
        return;
    }

    uint outputFace = atomicAdd(counters[0], 1u);
    uint faceBase = faceId * 4u;
    uint v0 = faceVerts[faceBase + 0u];
    uint v1 = faceVerts[faceBase + 1u];
    uint v2 = faceVerts[faceBase + 2u];
    uint v3 = faceVerts[faceBase + 3u];

    vec3 p0 = positions[v0].xyz;
    vec3 p1 = positions[v1].xyz;
    vec3 p2 = positions[v2].xyz;
    vec3 p3 = positions[v3].xyz;
    vec3 n = faceNormal(p0, p1, p2, p3);
    vec3 color = uUseQuality != 0 ? qualityColor(qualityValues[visibleCell]) : vec3(1.0);

    uint vertexBase = outputFace * 4u;
    writeVertex(vertexBase + 0u, p0, n, color);
    writeVertex(vertexBase + 1u, p1, n, color);
    writeVertex(vertexBase + 2u, p2, n, color);
    writeVertex(vertexBase + 3u, p3, n, color);

    uint triangleBase = outputFace * 6u;
    outTriangles[triangleBase + 0u] = vertexBase + 0u;
    outTriangles[triangleBase + 1u] = vertexBase + 1u;
    outTriangles[triangleBase + 2u] = vertexBase + 2u;
    outTriangles[triangleBase + 3u] = vertexBase + 0u;
    outTriangles[triangleBase + 4u] = vertexBase + 2u;
    outTriangles[triangleBase + 5u] = vertexBase + 3u;

    uint lineBase = outputFace * 8u;
    outLines[lineBase + 0u] = vertexBase + 0u;
    outLines[lineBase + 1u] = vertexBase + 1u;
    outLines[lineBase + 2u] = vertexBase + 1u;
    outLines[lineBase + 3u] = vertexBase + 2u;
    outLines[lineBase + 4u] = vertexBase + 2u;
    outLines[lineBase + 5u] = vertexBase + 3u;
    outLines[lineBase + 6u] = vertexBase + 3u;
    outLines[lineBase + 7u] = vertexBase + 0u;
}
)GLSL";

const char* kQualityComputeShader = R"GLSL(
#version 450 core
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer Positions { vec4 positions[]; };
layout(std430, binding = 1) readonly buffer Cells { uint cells[]; };
layout(std430, binding = 10) writeonly buffer QualityValues { float qualityValues[]; };
layout(std430, binding = 11) writeonly buffer RawQualityValues { float rawQualityValues[]; };

uniform uint uCellCount;
uniform uint uMetric;

const float kDegenerateEdgeEpsilon = 1.0e-14;

vec3 edge(uint cellBase, uint corner, uint neighbor) {
    return positions[cells[cellBase + neighbor]].xyz - positions[cells[cellBase + corner]].xyz;
}

uint cornerNeighbor(uint corner, uint slot) {
    const uint table[24] = uint[24](
        1u, 3u, 4u,
        2u, 0u, 5u,
        3u, 1u, 6u,
        0u, 2u, 7u,
        7u, 5u, 0u,
        4u, 6u, 1u,
        5u, 7u, 2u,
        6u, 4u, 3u
    );
    return table[corner * 3u + slot];
}

uint edgeVertex(uint edgeId, uint slot) {
    const uint table[24] = uint[24](
        0u, 1u, 1u, 2u, 2u, 3u, 3u, 0u,
        4u, 5u, 5u, 6u, 6u, 7u, 7u, 4u,
        0u, 4u, 1u, 5u, 2u, 6u, 3u, 7u
    );
    return table[edgeId * 2u + slot];
}

float scaledJacobian(uint cellBase) {
    float value = 2.0;
    for (uint corner = 0u; corner < 8u; ++corner) {
        vec3 e0 = edge(cellBase, corner, cornerNeighbor(corner, 0u));
        vec3 e1 = edge(cellBase, corner, cornerNeighbor(corner, 1u));
        vec3 e2 = edge(cellBase, corner, cornerNeighbor(corner, 2u));
        float denom = length(e0) * length(e1) * length(e2);
        float cornerValue = denom <= kDegenerateEdgeEpsilon
            ? 0.0
            : clamp(dot(cross(e0, e1), e2) / denom, -1.0, 1.0);
        value = min(value, cornerValue);
    }
    return value == 2.0 ? 0.0 : value;
}

float aspectRatio(uint cellBase) {
    float minLength = 3.402823466e+38;
    float maxLength = 0.0;
    for (uint e = 0u; e < 12u; ++e) {
        vec3 a = positions[cells[cellBase + edgeVertex(e, 0u)]].xyz;
        vec3 b = positions[cells[cellBase + edgeVertex(e, 1u)]].xyz;
        float len = length(b - a);
        minLength = min(minLength, len);
        maxLength = max(maxLength, len);
    }
    return minLength <= kDegenerateEdgeEpsilon ? 1.0e20 : maxLength / minLength;
}

float skewness(uint cellBase) {
    float value = 0.0;
    for (uint corner = 0u; corner < 8u; ++corner) {
        vec3 e[3] = vec3[3](
            edge(cellBase, corner, cornerNeighbor(corner, 0u)),
            edge(cellBase, corner, cornerNeighbor(corner, 1u)),
            edge(cellBase, corner, cornerNeighbor(corner, 2u))
        );
        for (uint a = 0u; a < 3u; ++a) {
            for (uint b = a + 1u; b < 3u; ++b) {
                float denom = length(e[a]) * length(e[b]);
                if (denom <= kDegenerateEdgeEpsilon) {
                    return 1.0;
                }
                value = max(value, abs(clamp(dot(e[a], e[b]) / denom, -1.0, 1.0)));
            }
        }
    }
    return clamp(value, 0.0, 1.0);
}

void main() {
    uint cellId = gl_GlobalInvocationID.x;
    if (cellId >= uCellCount) {
        return;
    }

    uint cellBase = cellId * 8u;
    float raw = 0.0;
    float display = 0.0;
    if (uMetric == 1u) {
        raw = scaledJacobian(cellBase);
        display = raw;
    } else if (uMetric == 2u) {
        raw = aspectRatio(cellBase);
        display = clamp((5.0 - raw) / 4.0, 0.0, 1.0);
    } else {
        raw = skewness(cellBase);
        display = clamp(1.0 - raw, 0.0, 1.0);
    }
    rawQualityValues[cellId] = raw;
    qualityValues[cellId] = display;
}
)GLSL";

uint32_t dispatchGroupCount(uint32_t itemCount) {
    return (itemCount + 255u) / 256u;
}

meshblock::quality::HexQualityResult summarizeQualityValues(std::vector<float> displayValues,
                                                            std::vector<float> rawValues,
                                                            GpuQualityMetric metric) {
    meshblock::quality::HexQualityResult result;
    result.values = std::move(displayValues);
    result.rawValues = std::move(rawValues);
    if (result.rawValues.empty()) {
        return result;
    }

    result.minValue = std::numeric_limits<float>::max();
    result.maxValue = std::numeric_limits<float>::lowest();
    double sum = 0.0;
    for (float raw : result.rawValues) {
        result.minValue = std::min(result.minValue, raw);
        result.maxValue = std::max(result.maxValue, raw);
        sum += raw;
        if (metric == GpuQualityMetric::ScaledJacobian) {
            if (raw < 0.0f) {
                ++result.invertedCount;
            }
            if (std::abs(raw) <= 1.0e-6f) {
                ++result.degenerateCount;
            }
        } else if (!std::isfinite(raw) ||
                   (metric == GpuQualityMetric::Skewness && raw >= 1.0f) ||
                   (metric == GpuQualityMetric::AspectRatio && raw >= 1.0e19f)) {
            ++result.degenerateCount;
        }
    }
    result.meanValue = sum / static_cast<double>(result.rawValues.size());
    return result;
}

GpuClipper createGpuClipper(const RenderSource& source) {
    GLint maxStorageBindings = 0;
    glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &maxStorageBindings);
    if (maxStorageBindings < 12) {
        throw std::runtime_error("OpenGL driver exposes fewer than 12 shader storage buffer bindings");
    }

    GpuClipper clipper;
    clipper.cellCount = static_cast<uint32_t>(source.cells->size());
    clipper.faceCount = static_cast<uint32_t>(source.faces.size());

    std::vector<glm::vec4> positions;
    positions.reserve(source.positions.size());
    for (const glm::vec3& p : source.positions) {
        positions.emplace_back(p, 1.0f);
    }

    std::vector<uint32_t> cells;
    cells.reserve(source.cells->size() * 8);
    for (const MeshBlock::Hex& cell : *source.cells) {
        cells.insert(cells.end(), cell.begin(), cell.end());
    }

    std::vector<uint32_t> faceVerts;
    faceVerts.reserve(source.faces.size() * 4);
    std::vector<uint32_t> faceIncidents;
    faceIncidents.reserve(source.faces.size() * 2);
    for (const SourceFace& face : source.faces) {
        faceVerts.insert(faceVerts.end(), face.verts.begin(), face.verts.end());
        faceIncidents.push_back(face.incidentOffset);
        faceIncidents.push_back(face.incidentCount);
    }

    clipper.visibilityProgram = createComputeProgram(kVisibilityComputeShader);
    clipper.countProgram = createComputeProgram(kFaceCountComputeShader);
    clipper.emitProgram = createComputeProgram(kFaceEmitComputeShader);
    clipper.qualityProgram = createComputeProgram(kQualityComputeShader);
    clipper.positionsSsbo = createStorageBuffer(positions);
    clipper.cellsSsbo = createStorageBuffer(cells);
    clipper.facesSsbo = createStorageBuffer(faceVerts);
    clipper.faceIncidentsSsbo = createStorageBuffer(faceIncidents);
    clipper.faceCellsSsbo = createStorageBuffer(source.faceCells);

    glCreateBuffers(1, &clipper.visibleCellsSsbo);
    glNamedBufferData(clipper.visibleCellsSsbo,
                      static_cast<GLsizeiptr>(source.cells->size() * sizeof(uint32_t)),
                      nullptr,
                      GL_DYNAMIC_DRAW);

    const uint32_t zeroCounters[2] = {0, 0};
    glCreateBuffers(1, &clipper.countersSsbo);
    glNamedBufferData(clipper.countersSsbo, sizeof(zeroCounters), zeroCounters, GL_DYNAMIC_DRAW);

    const float zeroQuality = 0.0f;
    glCreateBuffers(1, &clipper.qualitySsbo);
    glNamedBufferData(clipper.qualitySsbo, sizeof(zeroQuality), &zeroQuality, GL_DYNAMIC_DRAW);
    glCreateBuffers(1, &clipper.rawQualitySsbo);
    glNamedBufferData(clipper.rawQualitySsbo, sizeof(zeroQuality), &zeroQuality, GL_DYNAMIC_DRAW);
    clipper.qualityCellCount = 0;

    return clipper;
}

void destroyGpuClipper(GpuClipper& clipper) {
    glDeleteBuffers(1, &clipper.rawQualitySsbo);
    glDeleteBuffers(1, &clipper.qualitySsbo);
    glDeleteBuffers(1, &clipper.countersSsbo);
    glDeleteBuffers(1, &clipper.visibleCellsSsbo);
    glDeleteBuffers(1, &clipper.faceCellsSsbo);
    glDeleteBuffers(1, &clipper.faceIncidentsSsbo);
    glDeleteBuffers(1, &clipper.facesSsbo);
    glDeleteBuffers(1, &clipper.cellsSsbo);
    glDeleteBuffers(1, &clipper.positionsSsbo);
    glDeleteProgram(clipper.emitProgram);
    glDeleteProgram(clipper.qualityProgram);
    glDeleteProgram(clipper.countProgram);
    glDeleteProgram(clipper.visibilityProgram);
    clipper = {};
}

void bindGpuClipperSourceBuffers(const GpuClipper& clipper) {
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, clipper.positionsSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, clipper.cellsSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, clipper.visibleCellsSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, clipper.countersSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, clipper.facesSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, clipper.faceIncidentsSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, clipper.faceCellsSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, clipper.qualitySsbo);
}

meshblock::quality::HexQualityResult computeGpuClipperQuality(GpuClipper& clipper,
                                                              GpuQualityMetric metric) {
    if (clipper.cellCount == 0) {
        return {};
    }

    const GLsizeiptr qualityBytes = static_cast<GLsizeiptr>(clipper.cellCount * sizeof(float));
    if (clipper.qualityCellCount != clipper.cellCount) {
        glNamedBufferData(clipper.qualitySsbo, qualityBytes, nullptr, GL_DYNAMIC_DRAW);
        glNamedBufferData(clipper.rawQualitySsbo, qualityBytes, nullptr, GL_DYNAMIC_DRAW);
        clipper.qualityCellCount = clipper.cellCount;
    }

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, clipper.positionsSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, clipper.cellsSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, clipper.qualitySsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, clipper.rawQualitySsbo);

    glUseProgram(clipper.qualityProgram);
    glUniform1ui(glGetUniformLocation(clipper.qualityProgram, "uCellCount"), clipper.cellCount);
    glUniform1ui(glGetUniformLocation(clipper.qualityProgram, "uMetric"), static_cast<uint32_t>(metric));
    glDispatchCompute(dispatchGroupCount(clipper.cellCount), 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

    std::vector<float> displayValues(clipper.cellCount, 0.0f);
    std::vector<float> rawValues(clipper.cellCount, 0.0f);
    glGetNamedBufferSubData(clipper.qualitySsbo, 0, qualityBytes, displayValues.data());
    glGetNamedBufferSubData(clipper.rawQualitySsbo, 0, qualityBytes, rawValues.data());
    clipper.residentQualityMetric = static_cast<uint32_t>(metric);
    return summarizeQualityValues(std::move(displayValues), std::move(rawValues), metric);
}

uint32_t countGpuClipFaces(GpuClipper& clipper, const ClipPlane& clip, const Bounds& bounds, uint32_t& visibleCells) {
    const uint32_t zeroCounters[2] = {0, 0};
    glNamedBufferSubData(clipper.countersSsbo, 0, sizeof(zeroCounters), zeroCounters);
    bindGpuClipperSourceBuffers(clipper);

    const glm::vec3 meshCenter = 0.5f * (bounds.min + bounds.max);
    glUseProgram(clipper.visibilityProgram);
    glUniform1ui(glGetUniformLocation(clipper.visibilityProgram, "uCellCount"), clipper.cellCount);
    glUniform3fv(glGetUniformLocation(clipper.visibilityProgram, "uClipNormal"), 1, glm::value_ptr(clip.normal));
    glUniform1f(glGetUniformLocation(clipper.visibilityProgram, "uClipOffset"), clip.offset);
    glUniform3fv(glGetUniformLocation(clipper.visibilityProgram, "uMeshCenter"), 1, glm::value_ptr(meshCenter));
    glDispatchCompute(dispatchGroupCount(clipper.cellCount), 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    glUseProgram(clipper.countProgram);
    glUniform1ui(glGetUniformLocation(clipper.countProgram, "uFaceCount"), clipper.faceCount);
    glDispatchCompute(dispatchGroupCount(clipper.faceCount), 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

    uint32_t counters[2] = {0, 0};
    glGetNamedBufferSubData(clipper.countersSsbo, 0, sizeof(counters), counters);
    visibleCells = counters[1];
    return counters[0];
}

void updateGpuClipperQuality(GpuClipper& clipper, const std::vector<float>* cellScalars) {
    if (cellScalars == nullptr) {
        clipper.qualityCellCount = 0;
        clipper.residentQualityMetric = 0;
        return;
    }
    if (cellScalars->size() < clipper.cellCount) {
        throw std::runtime_error("Quality scalar buffer is smaller than GPU clipper cell count");
    }
    const GLsizeiptr qualityBytes = static_cast<GLsizeiptr>(clipper.cellCount * sizeof(float));
    if (clipper.qualityCellCount == clipper.cellCount) {
        glNamedBufferSubData(clipper.qualitySsbo,
                             0,
                             qualityBytes,
                             cellScalars->data());
    } else {
        glNamedBufferData(clipper.qualitySsbo,
                          qualityBytes,
                          cellScalars->data(),
                          GL_DYNAMIC_DRAW);
        clipper.qualityCellCount = clipper.cellCount;
    }
    clipper.residentQualityMetric = 0;
}

void emitGpuClipMesh(GpuClipper& clipper, GpuMesh& gpu, uint32_t visibleFaces, bool useQuality) {
    const uint32_t zeroFaceCounter = 0;
    glNamedBufferSubData(clipper.countersSsbo, 0, sizeof(zeroFaceCounter), &zeroFaceCounter);

    const std::size_t vertexCount = static_cast<std::size_t>(visibleFaces) * 4;
    const std::size_t triangleIndexCount = static_cast<std::size_t>(visibleFaces) * 6;
    const std::size_t lineIndexCount = static_cast<std::size_t>(visibleFaces) * 8;
    if (triangleIndexCount > static_cast<std::size_t>(std::numeric_limits<GLsizei>::max()) ||
        lineIndexCount > static_cast<std::size_t>(std::numeric_limits<GLsizei>::max())) {
        throw std::runtime_error("Visible render mesh exceeds OpenGL draw count limits");
    }

    glNamedBufferData(gpu.vbo,
                      static_cast<GLsizeiptr>(vertexCount * sizeof(RenderVertex)),
                      nullptr,
                      GL_DYNAMIC_DRAW);
    glNamedBufferData(gpu.triangleEbo,
                      static_cast<GLsizeiptr>(triangleIndexCount * sizeof(uint32_t)),
                      nullptr,
                      GL_DYNAMIC_DRAW);
    glNamedBufferData(gpu.lineEbo,
                      static_cast<GLsizeiptr>(lineIndexCount * sizeof(uint32_t)),
                      nullptr,
                      GL_DYNAMIC_DRAW);

    gpu.triangleIndexCount = static_cast<GLsizei>(triangleIndexCount);
    gpu.lineIndexCount = static_cast<GLsizei>(lineIndexCount);

    bindGpuClipperSourceBuffers(clipper);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, gpu.vbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, gpu.triangleEbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, gpu.lineEbo);

    glUseProgram(clipper.emitProgram);
    glUniform1ui(glGetUniformLocation(clipper.emitProgram, "uFaceCount"), clipper.faceCount);
    glUniform1i(glGetUniformLocation(clipper.emitProgram, "uUseQuality"), useQuality ? 1 : 0);
    glDispatchCompute(dispatchGroupCount(clipper.faceCount), 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                    GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT |
                    GL_ELEMENT_ARRAY_BARRIER_BIT);
}

void updateGpuMeshWithClipCompute(GpuClipper& clipper,
                                  GpuMesh& gpu,
                                  RenderMesh& render,
                                  const ClipPlane& clip,
                                  const std::vector<float>* cellScalars) {
    updateGpuClipperQuality(clipper, cellScalars);
    uint32_t visibleCells = 0;
    const uint32_t visibleFaces = countGpuClipFaces(clipper, clip, render.bounds, visibleCells);
    if (visibleFaces > std::numeric_limits<uint32_t>::max() / 8) {
        throw std::runtime_error("Visible render mesh exceeds 32-bit index limits");
    }
    const bool useQuality = cellScalars != nullptr && clipper.qualityCellCount == clipper.cellCount;
    emitGpuClipMesh(clipper, gpu, visibleFaces, useQuality);
    render.visibleCells = visibleCells;
    render.boundaryFaces = visibleFaces;
}

void updateGpuMeshWithClipComputeResidentQuality(GpuClipper& clipper,
                                                 GpuMesh& gpu,
                                                 RenderMesh& render,
                                                 const ClipPlane& clip) {
    uint32_t visibleCells = 0;
    const uint32_t visibleFaces = countGpuClipFaces(clipper, clip, render.bounds, visibleCells);
    if (visibleFaces > std::numeric_limits<uint32_t>::max() / 8) {
        throw std::runtime_error("Visible render mesh exceeds 32-bit index limits");
    }
    const bool useQuality =
        clipper.qualityCellCount == clipper.cellCount && clipper.residentQualityMetric != 0;
    emitGpuClipMesh(clipper, gpu, visibleFaces, useQuality);
    render.visibleCells = visibleCells;
    render.boundaryFaces = visibleFaces;
}


} // namespace meshblock::viewer
