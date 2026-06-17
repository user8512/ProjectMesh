#pragma once

#include <glad/glad.h>

#include "MeshBlock.h"
#include "MeshQuality.h"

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
    GLuint qualityProgram = 0;
    GLuint positionsSsbo = 0;
    GLuint cellsSsbo = 0;
    GLuint facesSsbo = 0;
    GLuint faceIncidentsSsbo = 0;
    GLuint faceCellsSsbo = 0;
    GLuint visibleCellsSsbo = 0;
    GLuint countersSsbo = 0;
    GLuint qualitySsbo = 0;
    GLuint rawQualitySsbo = 0;
    uint32_t cellCount = 0;
    uint32_t faceCount = 0;
    uint32_t qualityCellCount = 0;
    uint32_t residentQualityMetric = 0;
};

enum class GpuQualityMetric : uint32_t {
    ScaledJacobian = 1,
    AspectRatio = 2,
    Skewness = 3,
};

RenderSource buildRenderSource(const std::vector<Vec3>& positions,
                               const std::vector<MeshBlock::Hex>& cells,
                               RenderSourceMode mode = RenderSourceMode::FullClipping);
RenderSource buildRenderSourceFromBoundaryFaces(
    const std::vector<Vec3>& positions,
    const std::vector<std::array<uint32_t, 4>>& boundaryFaces);
void rebuildRenderMesh(const RenderSource& source,
                       const ClipPlane& clip,
                       RenderMesh& render,
                       std::vector<uint8_t>& visibleCells,
                       const std::vector<float>* cellScalars = nullptr,
                       const std::vector<uint8_t>* cellMask = nullptr);
void rebuildLargeClipRenderMesh(const RenderSource& surfaceSource,
                                const std::vector<Vec3>& positions,
                                const std::vector<MeshBlock::Hex>& cells,
                                const ClipPlane& clip,
                                RenderMesh& render,
                                const std::vector<float>* cellScalars = nullptr,
                                const std::vector<uint8_t>* cellMask = nullptr);

GpuMesh uploadRenderMesh(const RenderMesh& render);
void updateGpuMesh(GpuMesh& gpu, const RenderMesh& render);
void destroyGpuMesh(GpuMesh& gpu);

GpuClipper createGpuClipper(const RenderSource& source);
void destroyGpuClipper(GpuClipper& clipper);
meshblock::quality::HexQualityResult computeGpuClipperQuality(GpuClipper& clipper,
                                                              GpuQualityMetric metric);
void updateGpuClipperQuality(GpuClipper& clipper, const std::vector<float>* cellScalars);
void updateGpuMeshWithClipCompute(GpuClipper& clipper,
                                  GpuMesh& gpu,
                                  RenderMesh& render,
                                  const ClipPlane& clip,
                                  const std::vector<float>* cellScalars = nullptr);
void updateGpuMeshWithClipComputeResidentQuality(GpuClipper& clipper,
                                                 GpuMesh& gpu,
                                                 RenderMesh& render,
                                                 const ClipPlane& clip);

} // namespace meshblock::viewer
