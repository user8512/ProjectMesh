#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "ViewerRender.h"

#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <iostream>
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

glm::vec3 changeColor(float value) {
    if (!std::isfinite(value)) return glm::vec3(0.68f, 0.18f, 0.86f);
    const auto end = value < 0 ? glm::vec3(0.92f, 0.12f, 0.08f) : glm::vec3(0.06f, 0.38f, 0.95f);
    return glm::mix(glm::vec3(0.94f), end, std::sqrt(std::abs(value)));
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

glm::vec3 colorForFace(const SourceFace& face, const std::vector<float>* cellScalars, bool changes) {
    if (cellScalars == nullptr ||
        face.sourceCell == std::numeric_limits<uint32_t>::max() ||
        face.sourceCell >= cellScalars->size()) {
        return glm::vec3(1.0f);
    }
    const float value = (*cellScalars)[face.sourceCell];
    return changes ? changeColor(value) : qualityColor(value);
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

void rebuildSurfaceMesh(const RenderSource& source,
                        RenderMesh& render,
                        const std::vector<float>* cellScalars, bool changes) {
    render.bounds = source.bounds;
    render.visibleCells = source.cells != nullptr ? static_cast<uint32_t>(source.cells->size()) : 0;
    if (source.faces.size() > std::numeric_limits<uint32_t>::max() / 8) {
        throw std::runtime_error("Surface mesh exceeds 32-bit index limits");
    }
    const uint32_t visibleFaceCount = static_cast<uint32_t>(source.faces.size());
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

    const auto faceRanges = makeWorkRanges(source.faces.size(), 32768);
    parallelForRanges(faceRanges, [&](std::size_t, std::size_t begin, std::size_t end) {
        for (std::size_t faceId = begin; faceId < end; ++faceId) {
            const SourceFace& face = source.faces[faceId];
            const uint32_t outputFace = static_cast<uint32_t>(faceId);
            std::array<glm::vec3, 4> p{};
            for (uint32_t i = 0; i < 4; ++i) {
                p[i] = source.positions[face.verts[i]];
            }

            const glm::vec3 n = faceNormal(p);
            const glm::vec3 color = colorForFace(face, cellScalars, changes);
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

        }
    });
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

void setClipBufferData(GLuint buffer, std::size_t bytes, const void* data, GLenum usage) {
    GLint64 maxBytes = 0;
    glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxBytes);
    if (bytes > static_cast<std::size_t>(maxBytes)) {
        throw std::runtime_error("Mesh exceeds the OpenGL storage buffer size limit for clipping");
    }
    glNamedBufferData(buffer, static_cast<GLsizeiptr>(bytes), data, usage);
    if (glGetError() != GL_NO_ERROR) {
        throw std::runtime_error("OpenGL could not allocate a clipping buffer");
    }
}

GLuint createClipBuffer(std::size_t bytes, const void* data, GLenum usage) {
    GLuint buffer = 0;
    glCreateBuffers(1, &buffer);
    try {
        setClipBufferData(buffer, bytes, data, usage);
    } catch (...) {
        glDeleteBuffers(1, &buffer);
        throw;
    }
    return buffer;
}

template <typename T>
GLuint createStorageBuffer(const std::vector<T>& data) {
    return createClipBuffer(data.size() * sizeof(T), data.data(), GL_STATIC_DRAW);
}

SingularGraph buildSingularGraph(const std::vector<Vec3>& positions, const std::vector<MeshBlock::Hex>& cells,
                                 const RenderSource& surface) {
    auto key = [](uint32_t a, uint32_t b) {
        return (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
    };
    // Boundary-only previews after subdivision use local vertex numbering.
    std::vector<uint64_t> boundary;
    boundary.reserve(surface.faces.size() * 4);
    for (const auto& face : surface.faces) {
        if (face.incidentCount != 1) continue;
        for (int i = 0; i < 4; ++i) {
            boundary.push_back(key(surface.originalVertexIds[face.verts[i]],
                                   surface.originalVertexIds[face.verts[(i + 1) % 4]]));
        }
    }
    std::sort(boundary.begin(), boundary.end());

    std::vector<uint64_t> edges;
    edges.reserve(cells.size() * 12);
    for (const auto& c : cells) {
        const size_t start = edges.size();
        for (int i = 0; i < 4; ++i) {
            const int j = (i + 1) % 4;
            edges.push_back(key(c[i], c[j]));
            edges.push_back(key(c[i + 4], c[j + 4]));
            edges.push_back(key(c[i], c[i + 4]));
        }
        // A collapsed hex must not count multiple times towards an edge's valence.
        auto ids = c;
        std::sort(ids.begin(), ids.end());
        if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
            std::sort(edges.begin() + start, edges.end());
            edges.erase(std::unique(edges.begin() + start, edges.end()), edges.end());
        }
    }
    std::sort(edges.begin(), edges.end());
    struct Junction {
        size_t type = 0;
        uint32_t degree = 0;
        bool changesType = false;
    };
    std::unordered_map<uint32_t, Junction> nodes;
    std::array<std::vector<uint32_t>, singularKindCount> groups;
    auto surfaceEdge = boundary.begin();
    for (size_t first = 0, end = 0; first < edges.size(); first = end) {
        const auto edge = edges[first];
        while (end < edges.size() && edges[end] == edge) ++end;
        const auto a = static_cast<uint32_t>(edge >> 32);
        const auto b = static_cast<uint32_t>(edge);
        if (a == b) continue;
        while (surfaceEdge != boundary.end() && *surfaceEdge < edge) ++surfaceEdge;
        const bool outer = surfaceEdge != boundary.end() && *surfaceEdge == edge;
        const auto valence = end - first;
        if (valence == (outer ? 2 : 4)) continue;
        const auto kind = outer ? (valence == 1 ? SingularKind::Boundary1 : SingularKind::BoundaryOther)
            : valence == 3 ? SingularKind::Interior3
            : valence == 5 ? SingularKind::Interior5 : SingularKind::InteriorOther;
        for (auto id : {a, b}) {
            groups[static_cast<size_t>(kind)].push_back(id);
            auto& node = nodes[id];
            const size_t type = 2 * valence + outer;
            if (node.degree && node.type != type) node.changesType = true;
            node.type = type;
            ++node.degree;
        }
    }
    for (const auto& [id, node] : nodes) {
        if (node.degree != 2 || node.changesType) {
            groups[static_cast<size_t>(SingularKind::Node)].push_back(id);
        }
    }
    SingularGraph graph;
    size_t total = 0;
    for (const auto& group : groups) total += group.size();
    if (total > std::numeric_limits<GLsizei>::max()) throw std::runtime_error("Singularity graph too large");
    graph.vertices.reserve(total);
    for (size_t i = 0; i < groups.size(); ++i) {
        graph.counts[i] = static_cast<GLsizei>(groups[i].size());
        for (auto id : groups[i]) graph.vertices.push_back(toGlm(positions.at(id)));
    }
    return graph;
}

void destroySingularGraph(GpuSingularGraph& gpu) {
    glDeleteVertexArrays(1, &gpu.vao);
    glDeleteBuffers(1, &gpu.vbo);
    gpu = {};
}

void uploadSingularGraph(GpuSingularGraph& gpu, const SingularGraph& graph) {
    destroySingularGraph(gpu);
    glCreateVertexArrays(1, &gpu.vao);
    glCreateBuffers(1, &gpu.vbo);
    glNamedBufferData(gpu.vbo, graph.vertices.size() * sizeof(glm::vec3), graph.vertices.data(), GL_STATIC_DRAW);
    glVertexArrayVertexBuffer(gpu.vao, 0, gpu.vbo, 0, sizeof(glm::vec3));
    glEnableVertexArrayAttrib(gpu.vao, 0);
    glVertexArrayAttribFormat(gpu.vao, 0, 3, GL_FLOAT, GL_FALSE, 0);
    if (glGetError() != GL_NO_ERROR) {
        destroySingularGraph(gpu);
        throw std::runtime_error("Failed to upload singularity graph");
    }
    gpu.counts = graph.counts;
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
layout(std430, binding = 4) readonly buffer CellMask { uint cellMask[]; };

uniform uint uCellCount;
layout(std430, binding = 5) readonly buffer PeelDepths { uint peelDepths[]; };
uniform uint uPeelLayers;
uniform bool uUseCellMask;
uniform bool uUseClipPlane;
uniform vec3 uClipNormal;
uniform float uClipOffset;
uniform vec3 uMeshCenter;

void main() {
    uint cellId = gl_GlobalInvocationID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    if (cellId >= uCellCount) {
        return;
    }

    bool visible = !uUseCellMask || cellMask[cellId] != 0u;
    if (uPeelLayers > 0u && peelDepths[cellId] < uPeelLayers) {
        visible = false;
    }
    uint cellBase = cellId * 8u;
    for (uint i = 0u; uUseClipPlane && visible && i < 8u; ++i) {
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
    uint faceId = gl_GlobalInvocationID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x * gl_WorkGroupSize.x;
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
    if (uUseQuality == 2) {
        if (isnan(value) || isinf(value)) return vec3(0.68, 0.18, 0.86);
        vec3 endpoint = value < 0.0 ? vec3(0.92, 0.12, 0.08) : vec3(0.06, 0.38, 0.95);
        return mix(vec3(0.94), endpoint, sqrt(abs(value)));
    }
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
    uint faceId = gl_GlobalInvocationID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x * gl_WorkGroupSize.x;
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

void dispatchClipWork(uint32_t itemCount) {
    if (itemCount == 0) {
        return;
    }
    constexpr uint32_t maxGroupsX = 65535;
    const uint32_t groups = (itemCount - 1) / 256u + 1;
    const uint32_t groupsX = std::min(groups, maxGroupsX);
    glDispatchCompute(groupsX, (groups - 1) / groupsX + 1, 1);
}

PeelData computePeelData(const RenderSource& source) {
    if (!source.cells || source.faceCells.size() != source.cells->size() * 6) {
        throw std::runtime_error("Peeling requires full hex face incidence");
    }
    const auto count = source.cells->size();
    constexpr uint32_t unseen = std::numeric_limits<uint32_t>::max();
    PeelData data;
    auto& depths = data.depths;
    depths.assign(count, unseen);
    std::vector<std::array<uint32_t, 6>> cellFaces(count);
    std::vector<uint8_t> degree(count, 0);
    std::vector<uint32_t> queue;
    queue.reserve(count);
    for (uint32_t id = 0; id < source.faces.size(); ++id) {
        const auto& face = source.faces[id];
        for (uint32_t j = 0; j < face.incidentCount; ++j) {
            const auto cell = source.faceCells[face.incidentOffset + j];
            if (face.incidentCount == 1) {
                const auto& v = face.verts;
                data.shellIndices.insert(data.shellIndices.end(), {v[0], v[1], v[2], v[0], v[2], v[3]});
                if (depths[cell] == unseen) {
                    depths[cell] = 0;
                    queue.push_back(cell);
                }
            } else {
                cellFaces[cell][degree[cell]++] = id;
            }
        }
    }

    // Visit each shared face from its shallowest incident cell only.
    std::vector<bool> visited(source.faces.size(), false);
    for (size_t head = 0; head < queue.size(); ++head) {
        const auto cell = queue[head];
        for (unsigned i = 0; i < degree[cell]; ++i) {
            const auto id = cellFaces[cell][i];
            if (visited[id]) continue;
            visited[id] = true;
            const auto& face = source.faces[id];
            for (uint32_t j = 0; j < face.incidentCount; ++j) {
                const auto next = source.faceCells[face.incidentOffset + j];
                if (depths[next] == unseen) {
                    depths[next] = depths[cell] + 1;
                    queue.push_back(next);
                }
            }
        }
    }
    if (queue.size() != count) {
        throw std::runtime_error("Mesh contains a component with no boundary faces");
    }
    return data;
}

void uploadPeelData(GpuClipper& clipper, const PeelData& data) {
    const auto& depths = data.depths;
    if (depths.empty() || depths.size() != clipper.cellCount) {
        throw std::runtime_error("Invalid peel depth count");
    }
    if (data.shellIndices.size() > std::numeric_limits<GLsizei>::max()) {
        throw std::runtime_error("Peel shell exceeds OpenGL draw count limits");
    }
    // Reuse the clipper's original positions, independent of the filtered mesh.
    GLuint vao = 0, indices = 0, buffer = 0;
    try {
        buffer = createStorageBuffer(depths);
        indices = createStorageBuffer(data.shellIndices);
        glCreateVertexArrays(1, &vao);
        glVertexArrayVertexBuffer(vao, 0, clipper.positionsSsbo, 0, sizeof(glm::vec4));
        glEnableVertexArrayAttrib(vao, 0);
        glVertexArrayAttribFormat(vao, 0, 3, GL_FLOAT, GL_FALSE, 0);
        glVertexArrayElementBuffer(vao, indices);
        if (glGetError() != GL_NO_ERROR) {
            throw std::runtime_error("OpenGL could not initialize the peel shell");
        }
    } catch (...) {
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &indices);
        glDeleteBuffers(1, &buffer);
        throw;
    }
    glDeleteVertexArrays(1, &clipper.shellVao);
    glDeleteBuffers(1, &clipper.shellEbo);
    glDeleteBuffers(1, &clipper.peelDepthSsbo);
    clipper.shellVao = vao;
    clipper.shellEbo = indices;
    clipper.shellIndexCount = static_cast<GLsizei>(data.shellIndices.size());
    clipper.peelDepthSsbo = buffer;
    clipper.maxPeelDepth = static_cast<int>(*std::max_element(depths.begin(), depths.end()));
}

void QualityGlTrace::mark(Mark point) {
    glGenQueries(1, &queries[point]);
    glQueryCounter(queries[point], GL_TIMESTAMP);
}

void QualityGlTrace::writeAndRelease(uint64_t requestId) {
    std::cout << "QUALITY_GL," << requestId;
    for (std::size_t i = 0; i < Count; i += 2) {
        std::cout << ',';
        if (!queries[i] || !queries[i + 1]) continue;
        GLuint64 start = 0, end = 0;
        glGetQueryObjectui64v(queries[i], GL_QUERY_RESULT, &start);
        glGetQueryObjectui64v(queries[i + 1], GL_QUERY_RESULT, &end);
        if (end >= start) std::cout << double(end - start) / 1e6;
    }
    std::cout << '\n';
    glDeleteQueries(Count, queries.data());
    queries = {};
}

ClipUpload packClipUpload(const RenderSource& source) {
    ClipUpload upload;
    upload.positions.reserve(source.positions.size());
    for (const auto& p : source.positions) upload.positions.emplace_back(p, 1.0f);
    upload.faceVerts.reserve(source.faces.size());
    upload.faceIncidents.reserve(source.faces.size());
    for (const auto& face : source.faces) {
        upload.faceVerts.push_back(face.verts);
        upload.faceIncidents.push_back({face.incidentOffset, face.incidentCount});
    }
    return upload;
}

GpuClipper createGpuClipper(const RenderSource& source, QualityGlTrace* trace, const ClipUpload* prepared) {
    GLint maxStorageBindings = 0;
    glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &maxStorageBindings);
    if (maxStorageBindings < 11) {
        throw std::runtime_error("OpenGL driver exposes fewer than 11 shader storage buffer bindings");
    }

    if (source.cells == nullptr ||
        source.cells->size() > std::numeric_limits<uint32_t>::max() / 8 ||
        source.faces.size() > std::numeric_limits<uint32_t>::max() / 4) {
        throw std::runtime_error("Clip mesh exceeds 32-bit indexing limits");
    }
    GLint64 maxBytes = 0;
    glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxBytes);
    const auto limit = static_cast<std::size_t>(maxBytes);
    if (source.cells->size() > limit / sizeof(MeshBlock::Hex) ||
        source.positions.size() > limit / sizeof(glm::vec4) ||
        source.faces.size() > limit / (4 * sizeof(uint32_t)) ||
        source.faceCells.size() > limit / sizeof(uint32_t)) {
        throw std::runtime_error("Mesh exceeds the OpenGL storage buffer size limit for clipping");
    }

    GpuClipper clipper;
    clipper.cellCount = static_cast<uint32_t>(source.cells->size());
    clipper.faceCount = static_cast<uint32_t>(source.faces.size());

    static_assert(sizeof(MeshBlock::Hex) == 8 * sizeof(uint32_t), "Expected packed hex indices");
    ClipUpload local;
    if (!prepared) {
        local = packClipUpload(source);
        prepared = &local;
    }
    if (prepared->positions.size() != source.positions.size() ||
        prepared->faceVerts.size() != source.faces.size() ||
        prepared->faceIncidents.size() != source.faces.size()) {
        throw std::runtime_error("Clip buffers do not match render source");
    }

    try {
        clipper.visibilityProgram = createComputeProgram(kVisibilityComputeShader);
        clipper.countProgram = createComputeProgram(kFaceCountComputeShader);
        clipper.emitProgram = createComputeProgram(kFaceEmitComputeShader);
        if (trace) trace->mark(QualityGlTrace::SourceBegin);
        clipper.positionsSsbo = createStorageBuffer(prepared->positions);
        clipper.cellsSsbo = createStorageBuffer(*source.cells);
        clipper.facesSsbo = createStorageBuffer(prepared->faceVerts);
        clipper.faceIncidentsSsbo = createStorageBuffer(prepared->faceIncidents);
        clipper.faceCellsSsbo = createStorageBuffer(source.faceCells);

        clipper.visibleCellsSsbo = createClipBuffer(
            source.cells->size() * sizeof(uint32_t), nullptr, GL_DYNAMIC_DRAW);
        const uint32_t zeroCounters[2] = {0, 0};
        clipper.countersSsbo = createClipBuffer(sizeof(zeroCounters), zeroCounters, GL_DYNAMIC_DRAW);
        const float zeroQuality = 0.0f;
        clipper.qualitySsbo = createClipBuffer(sizeof(zeroQuality), &zeroQuality, GL_DYNAMIC_DRAW);
        const uint32_t zeroMask = 0;
        clipper.cellMaskSsbo = createClipBuffer(sizeof(zeroMask), &zeroMask, GL_DYNAMIC_DRAW);
        if (trace) trace->mark(QualityGlTrace::SourceEnd);
    } catch (...) {
        destroyGpuClipper(clipper);
        throw;
    }

    return clipper;
}

void destroyGpuClipper(GpuClipper& clipper) {
    glDeleteVertexArrays(1, &clipper.shellVao);
    glDeleteBuffers(1, &clipper.shellEbo);
    glDeleteBuffers(1, &clipper.peelDepthSsbo);
    glDeleteBuffers(1, &clipper.cellMaskSsbo);
    glDeleteBuffers(1, &clipper.qualitySsbo);
    glDeleteBuffers(1, &clipper.countersSsbo);
    glDeleteBuffers(1, &clipper.visibleCellsSsbo);
    glDeleteBuffers(1, &clipper.faceCellsSsbo);
    glDeleteBuffers(1, &clipper.faceIncidentsSsbo);
    glDeleteBuffers(1, &clipper.facesSsbo);
    glDeleteBuffers(1, &clipper.cellsSsbo);
    glDeleteBuffers(1, &clipper.positionsSsbo);
    glDeleteProgram(clipper.emitProgram);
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

uint32_t countGpuClipFaces(GpuClipper& clipper, const ClipPlane& clip, const Bounds& bounds, uint32_t& visibleCells,
                           const std::vector<uint32_t>* cellMask, int peelLayers, uint64_t maskVersion,
                           QualityGlTrace* trace) {
    const uint32_t zeroCounters[2] = {0, 0};
    glNamedBufferSubData(clipper.countersSsbo, 0, sizeof(zeroCounters), zeroCounters);
    bindGpuClipperSourceBuffers(clipper);

    const glm::vec3 meshCenter = 0.5f * (bounds.min + bounds.max);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, clipper.cellMaskSsbo);
    if (cellMask != nullptr) {
        if (cellMask->size() != clipper.cellCount) {
            throw std::runtime_error("Quality filter size does not match the clipper cell count");
        }
        if (!maskVersion || maskVersion != clipper.uploaded.mask) {
            setClipBufferData(clipper.cellMaskSsbo, cellMask->size() * sizeof(uint32_t),
                              cellMask->data(), GL_DYNAMIC_DRAW);
            clipper.uploaded.mask = maskVersion;
        }
    }

    if (trace) {
        trace->mark(QualityGlTrace::UploadEnd);
        trace->mark(QualityGlTrace::ComputeBegin);
    }
    if (peelLayers > 0) {
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, clipper.peelDepthSsbo);
    }
    glUseProgram(clipper.visibilityProgram);
    glUniform1ui(glGetUniformLocation(clipper.visibilityProgram, "uPeelLayers"), peelLayers);
    glUniform1ui(glGetUniformLocation(clipper.visibilityProgram, "uCellCount"), clipper.cellCount);
    glUniform1i(glGetUniformLocation(clipper.visibilityProgram, "uUseCellMask"), cellMask != nullptr);
    glUniform1i(glGetUniformLocation(clipper.visibilityProgram, "uUseClipPlane"), clip.enabled);
    glUniform3fv(glGetUniformLocation(clipper.visibilityProgram, "uClipNormal"), 1, glm::value_ptr(clip.normal));
    glUniform1f(glGetUniformLocation(clipper.visibilityProgram, "uClipOffset"), clip.offset);
    glUniform3fv(glGetUniformLocation(clipper.visibilityProgram, "uMeshCenter"), 1, glm::value_ptr(meshCenter));
    dispatchClipWork(clipper.cellCount);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, clipper.facesSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, clipper.faceIncidentsSsbo);
    glUseProgram(clipper.countProgram);
    glUniform1ui(glGetUniformLocation(clipper.countProgram, "uFaceCount"), clipper.faceCount);
    dispatchClipWork(clipper.faceCount);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

    uint32_t counters[2] = {0, 0};
    glGetNamedBufferSubData(clipper.countersSsbo, 0, sizeof(counters), counters);
    visibleCells = counters[1];
    return counters[0];
}

void updateGpuClipperQuality(GpuClipper& clipper, const std::vector<float>* cellScalars) {
    if (cellScalars == nullptr) {
        clipper.qualityCellCount = 0;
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
        setClipBufferData(clipper.qualitySsbo, qualityBytes, cellScalars->data(), GL_DYNAMIC_DRAW);
        clipper.qualityCellCount = clipper.cellCount;
    }
}

void emitGpuClipMesh(GpuClipper& clipper, GpuMesh& gpu, uint32_t visibleFaces, bool useQuality, bool changes) {
    const uint32_t zeroFaceCounter = 0;
    glNamedBufferSubData(clipper.countersSsbo, 0, sizeof(zeroFaceCounter), &zeroFaceCounter);

    const std::size_t vertexCount = static_cast<std::size_t>(visibleFaces) * 4;
    const std::size_t triangleIndexCount = static_cast<std::size_t>(visibleFaces) * 6;
    const std::size_t lineIndexCount = static_cast<std::size_t>(visibleFaces) * 8;
    if (triangleIndexCount > static_cast<std::size_t>(std::numeric_limits<GLsizei>::max()) ||
        lineIndexCount > static_cast<std::size_t>(std::numeric_limits<GLsizei>::max())) {
        throw std::runtime_error("Visible render mesh exceeds OpenGL draw count limits");
    }

    setClipBufferData(gpu.vbo, vertexCount * sizeof(RenderVertex), nullptr, GL_DYNAMIC_DRAW);
    setClipBufferData(gpu.triangleEbo, triangleIndexCount * sizeof(uint32_t), nullptr, GL_DYNAMIC_DRAW);
    setClipBufferData(gpu.lineEbo, lineIndexCount * sizeof(uint32_t), nullptr, GL_DYNAMIC_DRAW);

    gpu.triangleIndexCount = static_cast<GLsizei>(triangleIndexCount);
    gpu.lineIndexCount = static_cast<GLsizei>(lineIndexCount);

    bindGpuClipperSourceBuffers(clipper);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, gpu.vbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, gpu.triangleEbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, gpu.lineEbo);

    glUseProgram(clipper.emitProgram);
    glUniform1ui(glGetUniformLocation(clipper.emitProgram, "uFaceCount"), clipper.faceCount);
    glUniform1i(glGetUniformLocation(clipper.emitProgram, "uUseQuality"), useQuality ? (changes ? 2 : 1) : 0);
    dispatchClipWork(clipper.faceCount);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                    GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT |
                    GL_ELEMENT_ARRAY_BARRIER_BIT);
}

void updateGpuMeshWithClipCompute(GpuClipper& clipper,
                                  GpuMesh& gpu,
                                  RenderMesh& render,
                                  const ClipPlane& clip,
                                  const std::vector<float>* cellScalars,
                                  const std::vector<uint32_t>* cellMask,
                                  int peelLayers,
                                  ClipInputVersions versions,
                                  QualityGlTrace* trace) {
    if (trace) trace->mark(QualityGlTrace::UploadBegin);
    if (!cellScalars || !versions.scalars || versions.scalars != clipper.uploaded.scalars) {
        updateGpuClipperQuality(clipper, cellScalars);
        clipper.uploaded.scalars = cellScalars ? versions.scalars : 0;
    }
    uint32_t visibleCells = 0;
    const uint32_t visibleFaces = countGpuClipFaces(clipper, clip, render.bounds, visibleCells,
                                                    cellMask, peelLayers, versions.mask, trace);
    if (visibleFaces > std::numeric_limits<uint32_t>::max() / 8) {
        throw std::runtime_error("Visible render mesh exceeds 32-bit index limits");
    }
    const bool useQuality = cellScalars != nullptr && clipper.qualityCellCount == clipper.cellCount;
    emitGpuClipMesh(clipper, gpu, visibleFaces, useQuality, versions.changes);
    if (trace) trace->mark(QualityGlTrace::ComputeEnd);
    render.visibleCells = visibleCells;
    render.boundaryFaces = visibleFaces;
}


} // namespace meshblock::viewer
