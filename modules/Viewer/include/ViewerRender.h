#pragma once

#include <glad/glad.h>

#include "MeshBlock.h"

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace meshblock::viewer {

struct Bounds {
    glm::vec3 min = glm::vec3(std::numeric_limits<float>::max());
    glm::vec3 max = glm::vec3(std::numeric_limits<float>::lowest());
};

struct RenderVertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec3 color = glm::vec3(1.0f);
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
    uint32_t sourceCell = std::numeric_limits<uint32_t>::max();
};

struct RenderSource {
    std::vector<glm::vec3> positions;
    std::vector<uint32_t> originalVertexIds;
    const std::vector<MeshBlock::Hex>* cells = nullptr;
    std::vector<SourceFace> faces;
    std::vector<uint32_t> faceCells;
    Bounds bounds;
};

enum class SingularKind : size_t { Interior3, Interior5, InteriorOther, Boundary1, BoundaryOther, Node, Count };
constexpr size_t singularKindCount = static_cast<size_t>(SingularKind::Count);
using SingularSelection = std::array<bool, singularKindCount>;

struct SingularGraph {
    std::vector<glm::vec3> vertices;
    std::array<GLsizei, singularKindCount> counts{};
};

struct GpuSingularGraph {
    GLuint vao = 0;
    GLuint vbo = 0;
    std::array<GLsizei, singularKindCount> counts{};
};

SingularGraph buildSingularGraph(const std::vector<Vec3>& positions, const std::vector<MeshBlock::Hex>& cells,
                                 const RenderSource& surface);
void uploadSingularGraph(GpuSingularGraph& gpu, const SingularGraph& graph);
void destroySingularGraph(GpuSingularGraph& gpu);

struct ClipPlane {
    bool enabled = false;
    glm::vec3 normal = glm::vec3(0.0f, 0.0f, 1.0f);
    float offset = 0.0f;
};

enum class RenderSourceMode {
    SurfaceOnly,
    FullClipping,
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
    GLuint qualitySsbo = 0;
    GLuint cellMaskSsbo = 0;
    GLuint peelDepthSsbo = 0;
    GLuint shellVao = 0;
    GLuint shellEbo = 0;
    GLsizei shellIndexCount = 0;
    int maxPeelDepth = 0;
    uint32_t cellCount = 0;
    uint32_t faceCount = 0;
    uint32_t qualityCellCount = 0;
};

RenderSource buildRenderSource(const std::vector<Vec3>& positions,
                               const std::vector<MeshBlock::Hex>& cells,
                               RenderSourceMode mode = RenderSourceMode::FullClipping);
RenderSource buildRenderSourceFromBoundaryFaces(
    const std::vector<Vec3>& positions,
    const std::vector<std::array<uint32_t, 4>>& boundaryFaces);
void rebuildSurfaceMesh(const RenderSource& source,
                        RenderMesh& render,
                        const std::vector<float>* cellScalars = nullptr);

GpuMesh uploadRenderMesh(const RenderMesh& render);
void updateGpuMesh(GpuMesh& gpu, const RenderMesh& render);
void destroyGpuMesh(GpuMesh& gpu);

struct PeelData {
    std::vector<uint32_t> depths;
    std::vector<uint32_t> shellIndices;
};

PeelData computePeelData(const RenderSource& source);
void uploadPeelData(GpuClipper& clipper, const PeelData& data);
GpuClipper createGpuClipper(const RenderSource& source);
void destroyGpuClipper(GpuClipper& clipper);
void updateGpuClipperQuality(GpuClipper& clipper, const std::vector<float>* cellScalars);
void updateGpuMeshWithClipCompute(GpuClipper& clipper,
                                  GpuMesh& gpu,
                                  RenderMesh& render,
                                  const ClipPlane& clip,
                                  const std::vector<float>* cellScalars = nullptr,
                                  const std::vector<uint32_t>* cellMask = nullptr,
                                  int peelLayers = 0);

} // namespace meshblock::viewer
