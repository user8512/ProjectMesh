#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <glad/glad.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include "Mesh.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <glm/glm.hpp>
#include <glm/ext/matrix_projection.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using meshblock::MeshBlock;
using meshblock::Vec3;

struct Bounds {
    glm::vec3 min = glm::vec3(std::numeric_limits<float>::max());
    glm::vec3 max = glm::vec3(std::numeric_limits<float>::lowest());
};

struct RenderVertex {
    glm::vec3 position;
    glm::vec3 normal;
};

struct RenderMesh {
    std::vector<RenderVertex> vertices;
    std::vector<uint32_t> triangleIndices;
    std::vector<uint32_t> lineIndices;
    uint32_t boundaryFaces = 0;
    uint32_t visibleCells = 0;
    Bounds bounds;
};

struct SourceFace {
    std::array<uint32_t, 4> verts{};
    uint32_t incidentOffset = 0;
    uint32_t incidentCount = 0;
};

struct RenderSource {
    std::vector<glm::vec3> positions;
    const std::vector<MeshBlock::Hex>* cells = nullptr;
    std::vector<SourceFace> faces;
    std::vector<uint32_t> faceCells;
    Bounds bounds;
};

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
};

struct FaceIncidentNode {
    uint32_t cell = 0;
    uint32_t next = std::numeric_limits<uint32_t>::max();
};

struct ClipPlane {
    bool enabled = false;
    glm::vec3 normal = glm::vec3(0.0f, 0.0f, 1.0f);
    float offset = 0.0f;
};

struct GpuMesh {
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint triangleEbo = 0;
    GLuint lineEbo = 0;
    GLsizei triangleIndexCount = 0;
    GLsizei lineIndexCount = 0;
};

struct GpuClipper {
    GLuint visibilityProgram = 0;
    GLuint countProgram = 0;
    GLuint emitProgram = 0;
    GLuint positionsSsbo = 0;
    GLuint cellsSsbo = 0;
    GLuint facesSsbo = 0;
    GLuint faceIncidentsSsbo = 0;
    GLuint faceCellsSsbo = 0;
    GLuint visibleCellsSsbo = 0;
    GLuint countersSsbo = 0;
    uint32_t cellCount = 0;
    uint32_t faceCount = 0;
};

struct Camera {
    glm::vec3 target = glm::vec3(0.0f);
    float distance = 1.0f;
    float yaw = 0.75f;
    float pitch = 0.45f;

    glm::vec3 position() const {
        const float cp = std::cos(pitch);
        return target + distance * glm::vec3(
            cp * std::sin(yaw),
            std::sin(pitch),
            cp * std::cos(yaw));
    }
};

struct ViewerState {
    Camera camera;
    glm::quat modelRotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    bool showSurface = true;
    bool showWireframe = true;
    bool showStats = true;
    bool enableClip = false;
    float clipPosition = -1.1f;
    float lineWidth = 1.0f;
    glm::vec3 surfaceColor = glm::vec3(0.70f, 0.76f, 0.82f);
    glm::vec3 wireColor = glm::vec3(0.05f, 0.07f, 0.09f);
};

struct ClipCacheKey {
    bool enabled = false;
    float offset = 0.0f;
    glm::vec3 objectNormal = glm::vec3(0.0f);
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

void glfwErrorCallback(int error, const char* description) {
    std::cerr << "GLFW error " << error << ": " << description << '\n';
}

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
                               const std::vector<MeshBlock::Hex>& cells) {
    RenderSource source;
    source.cells = &cells;
    if (positions.empty() || cells.empty()) {
        return source;
    }

    source.positions.reserve(positions.size());
    for (const Vec3& p : positions) {
        const glm::vec3 gp = toGlm(p);
        source.positions.push_back(gp);
        source.bounds.min = glm::min(source.bounds.min, gp);
        source.bounds.max = glm::max(source.bounds.max, gp);
    }

    std::unordered_map<FaceKey, uint32_t, FaceKeyHash> faceMap;
    std::vector<FaceOccurrence> occurrences;
    std::vector<FaceIncidentNode> incidentNodes;
    faceMap.reserve(cells.size() * kHexFaces.size());
    occurrences.reserve(cells.size() * 3);
    incidentNodes.reserve(cells.size() * kHexFaces.size());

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
                occurrence.incidentHead = static_cast<uint32_t>(incidentNodes.size());
                occurrence.incidentCount = 1;
                incidentNodes.push_back(FaceIncidentNode{cellId, std::numeric_limits<uint32_t>::max()});
                occurrences.push_back(occurrence);
            } else {
                FaceOccurrence& occurrence = occurrences[found->second];
                incidentNodes.push_back(FaceIncidentNode{
                    cellId,
                    occurrence.incidentHead,
                });
                occurrence.incidentHead = static_cast<uint32_t>(incidentNodes.size() - 1);
                ++occurrence.incidentCount;
            }
        }
    }

    source.faces.reserve(occurrences.size());
    uint64_t incidentTotal = 0;
    for (const FaceOccurrence& occurrence : occurrences) {
        incidentTotal += occurrence.incidentCount;
    }
    if (incidentTotal > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Render source face incidence exceeds 32-bit indexing");
    }
    source.faceCells.reserve(static_cast<std::size_t>(incidentTotal));

    for (const FaceOccurrence& occurrence : occurrences) {
        SourceFace face;
        face.verts = occurrence.verts;
        face.incidentOffset = static_cast<uint32_t>(source.faceCells.size());
        face.incidentCount = occurrence.incidentCount;
        for (uint32_t node = occurrence.incidentHead;
             node != std::numeric_limits<uint32_t>::max();
             node = incidentNodes[node].next) {
            source.faceCells.push_back(incidentNodes[node].cell);
        }
        source.faces.push_back(face);
    }

    return source;
}

void rebuildRenderMesh(const RenderSource& source,
                       const ClipPlane& clip,
                       RenderMesh& render,
                       std::vector<uint8_t>& visibleCells) {
    render.vertices.clear();
    render.triangleIndices.clear();
    render.lineIndices.clear();
    render.boundaryFaces = 0;
    render.visibleCells = 0;
    render.bounds = source.bounds;

    const auto& cells = *source.cells;
    if (source.positions.empty() || cells.empty()) {
        return;
    }

    if (clip.enabled) {
        visibleCells.assign(cells.size(), 0);
        const glm::vec3 meshCenter = 0.5f * (source.bounds.min + source.bounds.max);
        const std::vector<WorkRange> cellRanges = makeWorkRanges(cells.size(), 32768);
        std::vector<uint32_t> visibleCellCounts(cellRanges.size(), 0);
        parallelForRanges(cellRanges, [&](std::size_t rangeId, std::size_t begin, std::size_t end) {
            uint32_t localVisibleCells = 0;
            for (std::size_t cellId = begin; cellId < end; ++cellId) {
                const MeshBlock::Hex& cell = cells[cellId];
                bool visible = true;
                for (uint32_t v : cell) {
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
        visibleCells.clear();
        render.visibleCells = static_cast<uint32_t>(cells.size());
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
            const uint32_t base = outputFace * 4;
            for (uint32_t i = 0; i < 4; ++i) {
                render.vertices[base + i] = RenderVertex{p[i], n};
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

GLuint createProgram(const char* vertexSource, const char* fragmentSource) {
    const GLuint vertexShader = compileShader(GL_VERTEX_SHADER, vertexSource);
    const GLuint fragmentShader = compileShader(GL_FRAGMENT_SHADER, fragmentSource);
    const GLuint program = glCreateProgram();
    glAttachShader(program, vertexShader);
    glAttachShader(program, fragmentShader);
    glLinkProgram(program);
    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);

    GLint ok = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint length = 0;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
        std::string log(static_cast<std::size_t>(length), '\0');
        glGetProgramInfoLog(program, length, nullptr, log.data());
        glDeleteProgram(program);
        throw std::runtime_error("Program link failed: " + log);
    }

    return program;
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

void resetCameraToBounds(ViewerState& state, const Bounds& bounds) {
    const glm::vec3 center = 0.5f * (bounds.min + bounds.max);
    const float radius = std::max(0.001f, 0.5f * glm::length(bounds.max - bounds.min));
    state.camera.target = center;
    state.camera.distance = radius * 2.7f;
    state.camera.yaw = 0.75f;
    state.camera.pitch = 0.45f;
    state.modelRotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

float boundsRadius(const Bounds& bounds) {
    return std::max(0.001f, 0.5f * glm::length(bounds.max - bounds.min));
}

ClipPlane makeViewClipPlane(const ViewerState& state, const Bounds& bounds) {
    const glm::vec3 cameraForward = glm::normalize(state.camera.target - state.camera.position());
    const glm::vec3 objectNormal = glm::normalize(glm::inverse(state.modelRotation) * cameraForward);
    return ClipPlane{
        state.enableClip,
        objectNormal,
        state.clipPosition * boundsRadius(bounds),
    };
}

ClipCacheKey makeClipCacheKey(const ClipPlane& clip) {
    return ClipCacheKey{clip.enabled, clip.offset, clip.normal};
}

bool clipCacheChanged(const ClipCacheKey& a, const ClipCacheKey& b) {
    if (a.enabled != b.enabled) {
        return true;
    }
    if (!a.enabled) {
        return false;
    }
    return std::abs(a.offset - b.offset) > 1.0e-5f ||
           glm::length(a.objectNormal - b.objectNormal) > 1.0e-5f;
}

void updateCameraFromInput(GLFWwindow* window, ViewerState& state, float viewportWidth, float viewportHeight) {
    static bool hadCursor = false;
    static double lastX = 0.0;
    static double lastY = 0.0;

    double x = 0.0;
    double y = 0.0;
    glfwGetCursorPos(window, &x, &y);
    const double oldX = lastX;
    const double oldY = lastY;

    ImGuiIO& io = ImGui::GetIO();
    if (!hadCursor) {
        lastX = x;
        lastY = y;
        hadCursor = true;
    }

    const double dx = x - lastX;
    const double dy = y - lastY;
    lastX = x;
    lastY = y;

    if (io.WantCaptureMouse) {
        return;
    }

    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
        const glm::vec3 eye = state.camera.position();
        const glm::vec3 forward = glm::normalize(state.camera.target - eye);
        glm::vec3 right = glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f));
        if (glm::dot(right, right) < 1.0e-12f) {
            right = glm::vec3(1.0f, 0.0f, 0.0f);
        } else {
            right = glm::normalize(right);
        }
        const glm::vec3 up = glm::normalize(glm::cross(right, forward));
        const glm::quat rotateHorizontal = glm::angleAxis(static_cast<float>(dx) * 0.006f, up);
        const glm::quat rotateVertical = glm::angleAxis(static_cast<float>(dy) * 0.006f, right);
        state.modelRotation = glm::normalize(rotateVertical * rotateHorizontal * state.modelRotation);
    }

    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS) {
        const glm::vec3 eye = state.camera.position();
        const glm::mat4 view = glm::lookAt(eye, state.camera.target, glm::vec3(0.0f, 1.0f, 0.0f));
        const glm::mat4 proj = glm::perspective(glm::radians(45.0f),
                                                viewportWidth / std::max(1.0f, viewportHeight),
                                                0.001f,
                                                std::max(1000.0f, state.camera.distance * 20.0f));
        const glm::vec4 viewport(0.0f, 0.0f, viewportWidth, viewportHeight);
        const float targetDepth = glm::project(state.camera.target, view, proj, viewport).z;
        const glm::vec3 oldWorld = glm::unProject(
            glm::vec3(static_cast<float>(oldX),
                      viewportHeight - static_cast<float>(oldY),
                      targetDepth),
            view,
            proj,
            viewport);
        const glm::vec3 newWorld = glm::unProject(
            glm::vec3(static_cast<float>(x),
                      viewportHeight - static_cast<float>(y),
                      targetDepth),
            view,
            proj,
            viewport);
        state.camera.target += oldWorld - newWorld;
    }

    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
        const float factor = std::pow(1.01f, static_cast<float>(dy));
        state.camera.distance = std::max(0.001f, state.camera.distance * factor);
    }
}

void scrollCallback(GLFWwindow* window, double, double yOffset) {
    auto* state = static_cast<ViewerState*>(glfwGetWindowUserPointer(window));
    if (!state || ImGui::GetIO().WantCaptureMouse) {
        return;
    }
    const float factor = std::pow(0.88f, static_cast<float>(yOffset));
    state->camera.distance = std::max(0.001f, state->camera.distance * factor);
}

const char* kVertexShader = R"GLSL(
#version 450 core
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;

uniform mat4 uMvp;
uniform mat4 uModel;

out vec3 vWorldPosition;
out vec3 vNormal;

void main() {
    vec4 worldPosition = uModel * vec4(inPosition, 1.0);
    vWorldPosition = worldPosition.xyz;
    vNormal = mat3(uModel) * inNormal;
    gl_Position = uMvp * vec4(inPosition, 1.0);
}
)GLSL";

const char* kFragmentShader = R"GLSL(
#version 450 core
in vec3 vWorldPosition;
in vec3 vNormal;

uniform vec3 uColor;
uniform vec3 uCameraPosition;
uniform int uUseLighting;

out vec4 outColor;

void main() {
    if (uUseLighting == 0) {
        outColor = vec4(uColor, 1.0);
        return;
    }

    vec3 n = normalize(vNormal);
    vec3 viewDir = normalize(uCameraPosition - vWorldPosition);
    n = faceforward(n, -viewDir, n);
    vec3 lightDir = normalize(vec3(0.35, 0.75, 0.55));
    float diffuse = max(dot(n, lightDir), 0.0);
    float rim = pow(max(1.0 - abs(dot(n, viewDir)), 0.0), 2.0);
    vec3 color = uColor * (0.38 + 0.62 * diffuse) + vec3(0.18, 0.22, 0.26) * rim;
    outColor = vec4(color, 1.0);
}
)GLSL";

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

void writeVertex(uint vertexSlot, vec3 p, vec3 n) {
    uint base = vertexSlot * 6u;
    outVertices[base + 0u] = p.x;
    outVertices[base + 1u] = p.y;
    outVertices[base + 2u] = p.z;
    outVertices[base + 3u] = n.x;
    outVertices[base + 4u] = n.y;
    outVertices[base + 5u] = n.z;
}

void main() {
    uint faceId = gl_GlobalInvocationID.x;
    if (faceId >= uFaceCount) {
        return;
    }
    if (visibleIncidentCount(faceId) != 1u) {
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

    uint vertexBase = outputFace * 4u;
    writeVertex(vertexBase + 0u, p0, n);
    writeVertex(vertexBase + 1u, p1, n);
    writeVertex(vertexBase + 2u, p2, n);
    writeVertex(vertexBase + 3u, p3, n);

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

uint32_t dispatchGroupCount(uint32_t itemCount) {
    return (itemCount + 255u) / 256u;
}

GpuClipper createGpuClipper(const RenderSource& source) {
    GLint maxStorageBindings = 0;
    glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &maxStorageBindings);
    if (maxStorageBindings < 10) {
        throw std::runtime_error("OpenGL driver exposes fewer than 10 shader storage buffer bindings");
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

    return clipper;
}

void destroyGpuClipper(GpuClipper& clipper) {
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

void emitGpuClipMesh(GpuClipper& clipper, GpuMesh& gpu, uint32_t visibleFaces) {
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
    glDispatchCompute(dispatchGroupCount(clipper.faceCount), 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                    GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT |
                    GL_ELEMENT_ARRAY_BARRIER_BIT);
}

void updateGpuMeshWithClipCompute(GpuClipper& clipper,
                                  GpuMesh& gpu,
                                  RenderMesh& render,
                                  const ClipPlane& clip) {
    uint32_t visibleCells = 0;
    const uint32_t visibleFaces = countGpuClipFaces(clipper, clip, render.bounds, visibleCells);
    if (visibleFaces > std::numeric_limits<uint32_t>::max() / 8) {
        throw std::runtime_error("Visible render mesh exceeds 32-bit index limits");
    }
    emitGpuClipMesh(clipper, gpu, visibleFaces);
    render.visibleCells = visibleCells;
    render.boundaryFaces = visibleFaces;
}

} // namespace

int main(int argc, char** argv) {
    const std::string meshPath = argc > 1 ? argv[1] : "input/cow.mesh";
    const auto hasArgument = [&](const std::string& argument) {
        for (int i = 2; i < argc; ++i) {
            if (argv[i] != nullptr && argument == argv[i]) {
                return true;
            }
        }
        return false;
    };
    const bool extractOnly = hasArgument("--extract-only");
    const bool clipComputeSmoke = hasArgument("--clip-compute-smoke");

    try {
        meshblock::Mesh mesh(meshPath);
        const RenderSource renderSource = buildRenderSource(mesh.positions(), mesh.cells());
        RenderMesh render;
        std::vector<uint8_t> visibleCells;
        rebuildRenderMesh(renderSource, ClipPlane{}, render, visibleCells);
        if (render.vertices.empty()) {
            throw std::runtime_error("No boundary faces were extracted from the mesh");
        }

        if (extractOnly) {
            std::cout << "Mesh render extraction\n";
            std::cout << "  file: " << meshPath << '\n';
            std::cout << "  vertices: " << mesh.positions().size() << '\n';
            std::cout << "  cells: " << mesh.cells().size() << '\n';
            std::cout << "  boundary faces: " << render.boundaryFaces << '\n';
            std::cout << "  render vertices: " << render.vertices.size() << '\n';
            std::cout << "  triangle indices: " << render.triangleIndices.size() << '\n';
            std::cout << "  line indices: " << render.lineIndices.size() << '\n';
            return 0;
        }

        glfwSetErrorCallback(glfwErrorCallback);
        if (!glfwInit()) {
            throw std::runtime_error("Failed to initialize GLFW");
        }

        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, GLFW_TRUE);
        if (clipComputeSmoke) {
            glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        }

        GLFWwindow* window = glfwCreateWindow(1280, 800, "ProjectMesh Viewer", nullptr, nullptr);
        if (!window) {
            glfwTerminate();
            throw std::runtime_error("Failed to create GLFW window");
        }

        glfwMakeContextCurrent(window);
        glfwSwapInterval(1);

        if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
            glfwDestroyWindow(window);
            glfwTerminate();
            throw std::runtime_error("Failed to load OpenGL with GLAD");
        }

        ViewerState state;
        resetCameraToBounds(state, renderSource.bounds);
        glfwSetWindowUserPointer(window, &state);
        glfwSetScrollCallback(window, scrollCallback);

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::GetIO().FontGlobalScale = 2.0f;
        ImGui::StyleColorsDark();
        ImGui_ImplGlfw_InitForOpenGL(window, true);
        ImGui_ImplOpenGL3_Init("#version 450");

        const GLuint program = createProgram(kVertexShader, kFragmentShader);
        GpuMesh gpu = uploadRenderMesh(render);
        GpuClipper gpuClipper;
        bool gpuClipperAvailable = false;
        try {
            gpuClipper = createGpuClipper(renderSource);
            gpuClipperAvailable = true;
        } catch (const std::exception& e) {
            std::cerr << "GPU clipping disabled: " << e.what() << '\n';
        }
        ClipCacheKey lastClipKey = makeClipCacheKey(ClipPlane{});

        if (clipComputeSmoke) {
            if (!gpuClipperAvailable) {
                throw std::runtime_error("GPU clipping compute path is not available");
            }
            state.enableClip = true;
            state.clipPosition = 0.0f;
            const ClipPlane smokeClip = makeViewClipPlane(state, renderSource.bounds);
            updateGpuMeshWithClipCompute(gpuClipper, gpu, render, smokeClip);
            std::cout << "GPU clip compute smoke\n";
            std::cout << "  file: " << meshPath << '\n';
            std::cout << "  visible cells: " << render.visibleCells << '\n';
            std::cout << "  visible faces: " << render.boundaryFaces << '\n';
            std::cout << "  triangle indices: " << gpu.triangleIndexCount << '\n';
            std::cout << "  line indices: " << gpu.lineIndexCount << '\n';

            destroyGpuClipper(gpuClipper);
            destroyGpuMesh(gpu);
            glDeleteProgram(program);
            ImGui_ImplOpenGL3_Shutdown();
            ImGui_ImplGlfw_Shutdown();
            ImGui::DestroyContext();
            glfwDestroyWindow(window);
            glfwTerminate();
            return 0;
        }

        glEnable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);

        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();

            int width = 0;
            int height = 0;
            glfwGetFramebufferSize(window, &width, &height);
            height = std::max(height, 1);
            width = std::max(width, 1);
            updateCameraFromInput(window, state, static_cast<float>(width), static_cast<float>(height));

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();

            if (state.showStats) {
                ImGui::Begin("Mesh", &state.showStats);
                ImGui::Text("File: %s", meshPath.c_str());
                ImGui::Text("Vertices: %zu", mesh.positions().size());
                ImGui::Text("Hex cells: %zu", mesh.cells().size());
                ImGui::Text("Visible cells: %u", render.visibleCells);
                ImGui::Text("Visible faces: %u", render.boundaryFaces);
                ImGui::Separator();
                ImGui::Checkbox("Surface", &state.showSurface);
                bool hideWire = !state.showWireframe;
                if (ImGui::Checkbox("Hide wire", &hideWire)) {
                    state.showWireframe = !hideWire;
                }
                if (ImGui::Checkbox("View clip", &state.enableClip) && state.enableClip) {
                    state.clipPosition = -1.1f;
                }
                if (state.enableClip) {
                    ImGui::SliderFloat("Clip position", &state.clipPosition, -1.1f, 1.1f, "%.3f");
                }
                ImGui::SliderFloat("Line width", &state.lineWidth, 1.0f, 4.0f, "%.1f");
                ImGui::ColorEdit3("Surface color", glm::value_ptr(state.surfaceColor));
                ImGui::ColorEdit3("Wire color", glm::value_ptr(state.wireColor));
                if (ImGui::Button("Reset camera")) {
                    resetCameraToBounds(state, renderSource.bounds);
                }
                ImGui::End();
            }

            const ClipPlane currentClip = state.enableClip ? makeViewClipPlane(state, renderSource.bounds) : ClipPlane{};
            const ClipCacheKey currentClipKey = makeClipCacheKey(currentClip);
            if (clipCacheChanged(lastClipKey, currentClipKey)) {
                if (currentClip.enabled && gpuClipperAvailable) {
                    updateGpuMeshWithClipCompute(gpuClipper, gpu, render, currentClip);
                } else {
                    rebuildRenderMesh(renderSource, currentClip, render, visibleCells);
                    updateGpuMesh(gpu, render);
                }
                lastClipKey = currentClipKey;
            }

            const glm::vec3 eye = state.camera.position();
            const glm::mat4 view = glm::lookAt(eye, state.camera.target, glm::vec3(0.0f, 1.0f, 0.0f));
            const glm::mat4 proj = glm::perspective(glm::radians(45.0f),
                                                    static_cast<float>(width) / static_cast<float>(height),
                                                    0.001f,
                                                    std::max(1000.0f, state.camera.distance * 20.0f));
            const glm::vec3 modelCenter = 0.5f * (renderSource.bounds.min + renderSource.bounds.max);
            const glm::mat4 model =
                glm::translate(glm::mat4(1.0f), modelCenter) *
                glm::mat4_cast(state.modelRotation) *
                glm::translate(glm::mat4(1.0f), -modelCenter);
            const glm::mat4 mvp = proj * view * model;

            glViewport(0, 0, width, height);
            glClearColor(0.12f, 0.14f, 0.16f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

            glUseProgram(program);
            glUniformMatrix4fv(glGetUniformLocation(program, "uMvp"), 1, GL_FALSE, glm::value_ptr(mvp));
            glUniformMatrix4fv(glGetUniformLocation(program, "uModel"), 1, GL_FALSE, glm::value_ptr(model));
            glUniform3fv(glGetUniformLocation(program, "uCameraPosition"), 1, glm::value_ptr(eye));
            glBindVertexArray(gpu.vao);

            if (state.showSurface) {
                glUniform3fv(glGetUniformLocation(program, "uColor"), 1, glm::value_ptr(state.surfaceColor));
                glUniform1i(glGetUniformLocation(program, "uUseLighting"), 1);
                glVertexArrayElementBuffer(gpu.vao, gpu.triangleEbo);
                glEnable(GL_POLYGON_OFFSET_FILL);
                glPolygonOffset(1.0f, 1.0f);
                glDrawElements(GL_TRIANGLES, gpu.triangleIndexCount, GL_UNSIGNED_INT, nullptr);
                glDisable(GL_POLYGON_OFFSET_FILL);
            }

            if (state.showWireframe) {
                glUniform3fv(glGetUniformLocation(program, "uColor"), 1, glm::value_ptr(state.wireColor));
                glUniform1i(glGetUniformLocation(program, "uUseLighting"), 0);
                glLineWidth(state.lineWidth);
                glDepthFunc(GL_LEQUAL);
                glVertexArrayElementBuffer(gpu.vao, gpu.lineEbo);
                glDrawElements(GL_LINES, gpu.lineIndexCount, GL_UNSIGNED_INT, nullptr);
                glDepthFunc(GL_LESS);
            }

            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            glfwSwapBuffers(window);
        }

        destroyGpuMesh(gpu);
        if (gpuClipperAvailable) {
            destroyGpuClipper(gpuClipper);
        }
        glDeleteProgram(program);
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        glfwDestroyWindow(window);
        glfwTerminate();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
