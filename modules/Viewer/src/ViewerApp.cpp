#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "ViewerRender.h"

#include <glad/glad.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include "Mesh.h"
#include "MeshDocument.h"
#include "MeshQuality.h"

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
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#include <commdlg.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

namespace {

using meshblock::MeshBlock;
using meshblock::Vec3;
using namespace meshblock::viewer;

enum class QualityMetric {
    None,
    ScaledJacobian,
    AspectRatio,
    Skewness,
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
    bool lockClipPlane = false;
    float clipPosition = -1.1f;
    float pendingClipPosition = -1.1f;
    glm::vec3 lockedClipNormal = glm::vec3(0.0f, 0.0f, 1.0f);
    float lineWidth = 1.0f;
    glm::vec3 surfaceColor = glm::vec3(1.0f);
    glm::vec3 wireColor = glm::vec3(0.0f);
    bool qualityEnabled = false;
    QualityMetric activeQualityMetric = QualityMetric::None;
    bool qualityThresholdEnabled = false;
    float qualityThreshold = 0.5f;
    bool smoothBoundary = false;
    std::string operationStatus = "Ready";
    std::string viewParameters;
};

struct ClipCacheKey {
    bool enabled = false;
    float offset = 0.0f;
    glm::vec3 objectNormal = glm::vec3(0.0f);
};

struct ViewerRebuildTiming {
    double totalMs = 0.0;
    double buildSurfaceSourceMs = 0.0;
    double rebuildSurfaceMeshMs = 0.0;
    double uploadSurfaceMeshMs = 0.0;
    double buildClipSourceMs = 0.0;
    double createGpuClipperMs = 0.0;
};

struct SubdivisionJobResult {
    meshblock::MeshSubdivisionWithBoundary subdivided;
    meshblock::MeshSubdivisionTiming timing;
    std::size_t sourceVertexCount = 0;
    std::size_t sourceCellCount = 0;
    double subdivideWallMs = 0.0;
};

struct SmoothingJobResult {
    meshblock::Mesh smoothed;
    meshblock::MeshSmoothingTiming timing;
    std::vector<std::array<uint32_t, 4>> boundaryFaces;
    std::size_t sourceVertexCount = 0;
    std::size_t sourceCellCount = 0;
    bool smoothBoundary = false;
    bool qualityOptimize = false;
    double smoothWallMs = 0.0;
};

struct ClipWarmupResult {
    RenderSource source;
    double buildSourceMs = 0.0;
};

enum class ViewResetMode {
    Reset,
    Retarget,
};

double elapsedMs(std::chrono::steady_clock::time_point begin,
                 std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void glfwErrorCallback(int error, const char* description) {
    std::cerr << "GLFW error " << error << ": " << description << '\n';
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

void resetCameraToBounds(ViewerState& state, const Bounds& bounds) {
    const glm::vec3 center = 0.5f * (bounds.min + bounds.max);
    const float radius = std::max(0.001f, 0.5f * glm::length(bounds.max - bounds.min));
    state.camera.target = center;
    state.camera.distance = radius * 2.7f;
    state.camera.yaw = 0.75f;
    state.camera.pitch = 0.45f;
    state.modelRotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

void resetDisplaySettings(ViewerState& state) {
    state.showSurface = true;
    state.showWireframe = true;
    state.enableClip = false;
    state.lockClipPlane = false;
    state.clipPosition = -1.1f;
    state.pendingClipPosition = state.clipPosition;
    state.lineWidth = 1.0f;
    state.surfaceColor = glm::vec3(1.0f);
    state.wireColor = glm::vec3(0.0f);
    state.qualityEnabled = false;
    state.activeQualityMetric = QualityMetric::None;
    state.qualityThresholdEnabled = false;
    state.qualityThreshold = 0.5f;
}

float defaultQualityThreshold(QualityMetric metric) {
    switch (metric) {
    case QualityMetric::AspectRatio:
        return 3.0f;
    case QualityMetric::ScaledJacobian:
    case QualityMetric::Skewness:
        return 0.5f;
    case QualityMetric::None:
    default:
        return 0.5f;
    }
}

bool isWorseThanQualityThreshold(QualityMetric metric, float rawValue, float threshold) {
    switch (metric) {
    case QualityMetric::ScaledJacobian:
        return rawValue < threshold;
    case QualityMetric::AspectRatio:
    case QualityMetric::Skewness:
        return rawValue > threshold;
    case QualityMetric::None:
    default:
        return false;
    }
}

void retargetCameraToBounds(ViewerState& state, const Bounds& bounds) {
    const glm::vec3 center = 0.5f * (bounds.min + bounds.max);
    const float radius = std::max(0.001f, 0.5f * glm::length(bounds.max - bounds.min));
    state.camera.target = center;
    state.camera.distance = std::max(state.camera.distance, radius * 2.7f);
}

float boundsRadius(const Bounds& bounds) {
    return std::max(0.001f, 0.5f * glm::length(bounds.max - bounds.min));
}

glm::vec3 makeViewClipNormal(const ViewerState& state) {
    const glm::vec3 cameraForward = glm::normalize(state.camera.target - state.camera.position());
    return glm::normalize(glm::inverse(state.modelRotation) * cameraForward);
}

ClipPlane makeActiveClipPlane(const ViewerState& state, const Bounds& bounds) {
    const glm::vec3 objectNormal = state.lockClipPlane
        ? state.lockedClipNormal
        : makeViewClipNormal(state);
    return ClipPlane{
        state.enableClip,
        objectNormal,
        state.clipPosition * boundsRadius(bounds),
    };
}

std::string formatVec3Csv(const glm::vec3& value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6)
        << value.x << ',' << value.y << ',' << value.z;
    return out.str();
}

std::string formatQuatCsv(const glm::quat& value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6)
        << value.w << ',' << value.x << ',' << value.y << ',' << value.z;
    return out.str();
}

std::string formatViewParameters(const ViewerState& state) {
    const glm::vec3 eye = state.camera.position();
    const glm::vec3 viewUp(0.0f, 1.0f, 0.0f);
    const glm::vec3 eulerDegrees = glm::degrees(glm::eulerAngles(state.modelRotation));

    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    out << "--camera-position " << formatVec3Csv(eye)
        << " --camera-focal-point " << formatVec3Csv(state.camera.target)
        << " --camera-view-up " << formatVec3Csv(viewUp)
        << " --model-quat " << formatQuatCsv(state.modelRotation);
    out << "\n";
    out << "camera: yaw " << glm::degrees(state.camera.yaw)
        << " deg, pitch " << glm::degrees(state.camera.pitch)
        << " deg, distance " << state.camera.distance;
    out << "\n";
    out << "model euler xyz: "
        << eulerDegrees.x << ", " << eulerDegrees.y << ", " << eulerDegrees.z << " deg";
    return out.str();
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

uint64_t largeClipCellThreshold() {
    const char* env = std::getenv("PROJECTMESH_VIEWER_LARGE_CLIP_CELLS");
    if (env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const unsigned long long value = std::strtoull(env, &end, 10);
        if (end != env && value > 0) {
            return static_cast<uint64_t>(value);
        }
    }
    return 20000000ull;
}

bool shouldUseLargeClipPath(const meshblock::Mesh& mesh) {
    return mesh.cells().size() >= largeClipCellThreshold();
}

bool recreateGpuClipper(const RenderSource& source, GpuClipper& clipper, bool& available) {
    if (available) {
        destroyGpuClipper(clipper);
        available = false;
    }

    try {
        clipper = createGpuClipper(source);
        available = true;
    } catch (const std::exception& e) {
        std::cerr << "GPU clipping disabled: " << e.what() << '\n';
    }
    return available;
}

GpuMesh uploadOrUpdateGpuMesh(GpuMesh gpu, const RenderMesh& render) {
    if (gpu.vao == 0) {
        return uploadRenderMesh(render);
    }
    updateGpuMesh(gpu, render);
    return gpu;
}

void releaseRenderCaches(RenderSource& source,
                         RenderSource& clipSource,
                         RenderMesh& render,
                         std::vector<uint8_t>& visibleCells,
                         GpuMesh& gpu,
                         GpuClipper& clipper,
                         bool& clipperAvailable) {
    if (clipperAvailable) {
        destroyGpuClipper(clipper);
        clipperAvailable = false;
    }
    destroyGpuMesh(gpu);

    source = {};
    clipSource = {};
    RenderMesh emptyRender;
    render = std::move(emptyRender);

    std::vector<uint8_t>().swap(visibleCells);
}

void releaseSubdivisionCpuCaches(RenderSource& source,
                                 RenderSource& clipSource,
                                 std::vector<uint8_t>& visibleCells,
                                 GpuClipper& clipper,
                                 bool& clipperAvailable) {
    if (clipperAvailable) {
        destroyGpuClipper(clipper);
        clipperAvailable = false;
    }

    source = {};
    clipSource = {};
    std::vector<uint8_t>().swap(visibleCells);
}

std::vector<std::array<uint32_t, 4>> boundaryFacesFromRenderSource(const RenderSource& source) {
    std::vector<std::array<uint32_t, 4>> boundaryFaces;
    boundaryFaces.reserve(source.faces.size());
    for (const SourceFace& face : source.faces) {
        std::array<uint32_t, 4> quad{};
        bool valid = true;
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t compactVertex = face.verts[i];
            if (compactVertex >= source.originalVertexIds.size()) {
                valid = false;
                break;
            }
            quad[i] = source.originalVertexIds[compactVertex];
        }
        if (valid) {
            boundaryFaces.push_back(quad);
        }
    }
    return boundaryFaces;
}

void rebuildViewerCaches(const meshblock::Mesh& mesh,
                         ViewerState& state,
                         ViewResetMode viewReset,
                         RenderSource& source,
                         RenderMesh& render,
                         std::vector<uint8_t>& visibleCells,
                         GpuMesh& gpu,
                         GpuClipper& clipper,
                         bool& clipperAvailable,
                         ClipCacheKey& lastClipKey,
                         ViewerRebuildTiming* timing = nullptr,
                         const std::vector<std::array<uint32_t, 4>>* boundaryFaces = nullptr) {
    const auto totalBegin = std::chrono::steady_clock::now();

    const auto sourceBegin = std::chrono::steady_clock::now();
    source = boundaryFaces != nullptr
        ? buildRenderSourceFromBoundaryFaces(mesh.positions(), *boundaryFaces)
        : buildRenderSource(mesh.positions(), mesh.cells(), RenderSourceMode::SurfaceOnly);
    const auto sourceEnd = std::chrono::steady_clock::now();

    const auto renderBegin = std::chrono::steady_clock::now();
    rebuildRenderMesh(source, ClipPlane{}, render, visibleCells);
    const auto renderEnd = std::chrono::steady_clock::now();
    if (render.vertices.empty()) {
        throw std::runtime_error("No boundary faces were extracted from the mesh");
    }

    if (viewReset == ViewResetMode::Reset) {
        resetCameraToBounds(state, source.bounds);
    } else {
        retargetCameraToBounds(state, source.bounds);
    }

    const auto uploadBegin = std::chrono::steady_clock::now();
    gpu = uploadOrUpdateGpuMesh(gpu, render);
    const auto uploadEnd = std::chrono::steady_clock::now();

    if (clipperAvailable) {
        destroyGpuClipper(clipper);
        clipperAvailable = false;
    }
    state.enableClip = false;
    state.lockClipPlane = false;
    lastClipKey = makeClipCacheKey(ClipPlane{});

    if (timing != nullptr) {
        timing->buildSurfaceSourceMs = elapsedMs(sourceBegin, sourceEnd);
        timing->rebuildSurfaceMeshMs = elapsedMs(renderBegin, renderEnd);
        timing->uploadSurfaceMeshMs = elapsedMs(uploadBegin, uploadEnd);
        timing->totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
    }
}

bool ensureClipResources(const meshblock::Mesh& mesh,
                         RenderSource& clipSource,
                         GpuClipper& clipper,
                         bool& clipperAvailable,
                         ViewerRebuildTiming* timing = nullptr) {
    if (clipperAvailable) {
        return true;
    }

    const auto sourceBegin = std::chrono::steady_clock::now();
    clipSource = buildRenderSource(mesh.positions(), mesh.cells(), RenderSourceMode::FullClipping);
    const auto sourceEnd = std::chrono::steady_clock::now();

    const auto clipperBegin = std::chrono::steady_clock::now();
    const bool available = recreateGpuClipper(clipSource, clipper, clipperAvailable);
    const auto clipperEnd = std::chrono::steady_clock::now();

    if (timing != nullptr) {
        timing->buildClipSourceMs += elapsedMs(sourceBegin, sourceEnd);
        timing->createGpuClipperMs += elapsedMs(clipperBegin, clipperEnd);
    }
    return available;
}

bool hasFileExtension(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    const std::size_t dot = path.find_last_of('.');
    return dot != std::string::npos && (slash == std::string::npos || dot > slash);
}

std::string withMeshExtension(std::string path) {
    if (!path.empty() && !hasFileExtension(path)) {
        path += ".mesh";
    }
    return path;
}

void makeDirectoryIfNeeded(const std::string& path) {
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

std::string timestampForFileName() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t time = std::chrono::system_clock::to_time_t(now);
    std::tm localTime{};
#ifdef _WIN32
    localtime_s(&localTime, &time);
#else
    localtime_r(&time, &localTime);
#endif

    std::ostringstream out;
    out << std::put_time(&localTime, "%Y%m%d_%H%M%S");
    return out.str();
}

std::string writeSubdivisionTimingLog(const std::filesystem::path& startupDirectory,
                                      const std::string& meshPath,
                                      std::size_t sourceVertexCount,
                                      std::size_t sourceCellCount,
                                      std::size_t subdividedVertexCount,
                                      std::size_t subdividedCellCount,
                                      std::size_t boundaryFaceCount,
                                      double subdivideWallMs,
                                      const meshblock::MeshSubdivisionTiming& timing) {
    const std::filesystem::path logDirectory = startupDirectory / "output" / "subdiv_log";
    std::filesystem::create_directories(logDirectory);

    const std::string logPath =
        (logDirectory / ("gui_subdiv_" + timestampForFileName() + ".log")).string();
    std::ofstream out(logPath);
    if (!out) {
        throw std::runtime_error("Failed to open subdivision log for writing: " + logPath);
    }

    const meshblock::MeshBlockSubdivisionTiming& blocks = timing.blocks;
    out << "Mesh summary\n";
    out << "  file: " << meshPath << '\n';
    out << "  source vertices: " << sourceVertexCount << '\n';
    out << "  source cells:    " << sourceCellCount << '\n';
    out << "Timing\n";
    out << "  source mesh output: skipped\n";
    out << "  blocks output: skipped\n";
    out << "  validation: PASS\n";
    out << "  subdivided vertices: " << subdividedVertexCount << '\n';
    out << "  subdivided cells:    " << subdividedCellCount << '\n';
    out << "  boundary faces:      " << boundaryFaceCount << '\n';
    out << "  subdivided mesh output: skipped\n";
    if (timing.processedBlocks > 1) {
        out << "  compute cell centroids: " << timing.computeCellCentroidsMs << " ms\n";
        out << "  AABB clustering:        " << timing.aabbClusteringMs << " ms\n";
        out << "  build block structures: " << timing.buildBlocksMs << " ms\n";
    }
    out << "  subdivide mesh:   " << subdivideWallMs << " ms\n";
    out << "  subdivide detail\n";
    out << "    processed blocks:        " << timing.processedBlocks << '\n';
    out << "    pipeline depth:          " << timing.pipelineDepth << '\n';
    out << "    compute cell centroids:  " << timing.computeCellCentroidsMs << " ms\n";
    out << "    AABB clustering:         " << timing.aabbClusteringMs << " ms\n";
    out << "    build block structures:  " << timing.buildBlocksMs << " ms\n";
    out << "    block total:             " << blocks.totalMs << " ms\n";
    out << "    block point compute:     " << blocks.pointComputeMs << " ms\n";
    out << "    block child topology:    " << blocks.childTopologyMs << " ms\n";
    out << "    block GPU download:      " << blocks.gpuDownloadMs << " ms\n";
    out << "    block build TCSR/TCSC:   " << blocks.buildTcsrTcscMs << " ms\n";
    out << "    block local/global remap: " << blocks.localGlobalRemapMs << " ms\n";
    out << "    merge/dedup:             " << timing.mergeDedupMs << " ms\n";
    out << "    final raw assembly:      " << timing.finalRawAssemblyMs << " ms\n";
    out << "    after block build:       " << timing.afterBlockBuildToFinishMs << " ms\n";
    out << "    total measured:          " << timing.totalMs << " ms\n";

    return logPath;
}

std::string writeSmoothingTimingLog(const std::filesystem::path& startupDirectory,
                                    const std::string& meshPath,
                                    std::size_t sourceVertexCount,
                                    std::size_t sourceCellCount,
                                    std::size_t smoothedVertexCount,
                                    std::size_t smoothedCellCount,
                                    std::size_t boundaryFaceCount,
                                    bool smoothBoundary,
                                    bool qualityOptimize,
                                    double smoothWallMs,
                                    const meshblock::MeshSmoothingTiming& timing) {
    const std::filesystem::path logDirectory =
        startupDirectory / "output" / (qualityOptimize ? "optimize_log" : "smooth_log");
    std::filesystem::create_directories(logDirectory);

    const std::string logPath =
        (logDirectory / ((qualityOptimize ? "gui_cae_optimize_" : "gui_laplacian_") +
                         timestampForFileName() + ".log")).string();
    std::ofstream out(logPath);
    if (!out) {
        throw std::runtime_error("Failed to open optimization log for writing: " + logPath);
    }

    out << "Mesh summary\n";
    out << "  file: " << meshPath << '\n';
    out << "  source vertices: " << sourceVertexCount << '\n';
    out << "  source cells:    " << sourceCellCount << '\n';
    out << "  smooth surface:  " << (smoothBoundary ? "true" : "false") << '\n';
    out << "Timing\n";
    out << "  source mesh output: skipped\n";
    out << "  blocks output: skipped\n";
    out << "  validation: PASS\n";
    out << (qualityOptimize ? "  optimized vertices: " : "  smoothed vertices: ") << smoothedVertexCount << '\n';
    out << (qualityOptimize ? "  optimized cells:    " : "  smoothed cells:    ") << smoothedCellCount << '\n';
    out << "  boundary faces:    " << boundaryFaceCount << '\n';
    out << (qualityOptimize ? "  optimized mesh output: skipped\n" : "  smoothed mesh output: skipped\n");
    out << (qualityOptimize ? "  optimize mesh:   " : "  smooth mesh:     ") << smoothWallMs << " ms\n";
    out << (qualityOptimize ? "  optimize detail\n" : "  smooth detail\n");
    out << "    iterations:              " << timing.iterations << '\n';
    out << "    processed blocks:        " << timing.processedBlocks << '\n';
    out << "    build boundary:          " << timing.buildBoundaryMs << " ms\n";
    out << "    build block structures:  " << timing.buildBlocksMs << " ms\n";
    out << (qualityOptimize ? "    optimize vertices:       " : "    smooth vertices:         ")
        << timing.smoothMs << " ms\n";
    out << "    merge blocks:            " << timing.mergeMs << " ms\n";
    out << "    total measured:          " << timing.totalMs << " ms\n";

    return logPath;
}

void appendViewerRebuildTimingLog(const std::string& logPath,
                                  const ViewerRebuildTiming& timing,
                                  const char* sectionName = "Viewer post-subdiv") {
    if (logPath.empty()) {
        return;
    }

    std::ofstream out(logPath, std::ios::app);
    if (!out) {
        std::cerr << "Failed to append viewer timing log: " << logPath << '\n';
        return;
    }

    out << sectionName << '\n';
    out << "  build surface source: " << timing.buildSurfaceSourceMs << " ms\n";
    out << "  rebuild surface mesh: " << timing.rebuildSurfaceMeshMs << " ms\n";
    out << "  upload surface mesh:  " << timing.uploadSurfaceMeshMs << " ms\n";
    if (timing.buildClipSourceMs > 0.0 || timing.createGpuClipperMs > 0.0) {
        out << "  build clip source:    " << timing.buildClipSourceMs << " ms\n";
        out << "  create GPU clipper:   " << timing.createGpuClipperMs << " ms\n";
    }
    out << "  viewer cache total:   " << timing.totalMs << " ms\n";
}

std::string chooseImportMeshFile() {
#ifdef _WIN32
    std::array<char, 4096> fileName{};
    OPENFILENAMEA ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFile = fileName.data();
    ofn.nMaxFile = static_cast<DWORD>(fileName.size());
    ofn.lpstrFilter = "Mesh files (*.mesh)\0*.mesh\0All files (*.*)\0*.*\0";
    ofn.nFilterIndex = 1;
    ofn.Flags = OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameA(&ofn) != FALSE) {
        return fileName.data();
    }
    return {};
#else
    return {};
#endif
}

std::string chooseExportMeshFile() {
#ifdef _WIN32
    std::array<char, 4096> fileName{};
    OPENFILENAMEA ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFile = fileName.data();
    ofn.nMaxFile = static_cast<DWORD>(fileName.size());
    ofn.lpstrFilter = "Mesh files (*.mesh)\0*.mesh\0All files (*.*)\0*.*\0";
    ofn.lpstrDefExt = "mesh";
    ofn.nFilterIndex = 1;
    ofn.Flags = OFN_EXPLORER | OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetSaveFileNameA(&ofn) != FALSE) {
        return withMeshExtension(fileName.data());
    }
    return {};
#else
    return {};
#endif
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

void drawAxisOverlay(const glm::mat4& view, const glm::quat& modelRotation, int width, int height) {
    struct Axis {
        glm::vec3 direction;
        const char* label;
        ImU32 color;
    };

    const std::array<Axis, 3> axes{{
        {glm::vec3(1.0f, 0.0f, 0.0f), "X", IM_COL32(230, 72, 72, 255)},
        {glm::vec3(0.0f, 1.0f, 0.0f), "Y", IM_COL32(90, 200, 100, 255)},
        {glm::vec3(0.0f, 0.0f, 1.0f), "Z", IM_COL32(90, 145, 245, 255)},
    }};

    const glm::mat3 orientation = glm::mat3(view) * glm::mat3_cast(modelRotation);
    const ImVec2 origin(static_cast<float>(width) - 72.0f, static_cast<float>(height) - 70.0f);
    const float axisLength = 42.0f;

    ImDrawList* drawList = ImGui::GetForegroundDrawList();
    drawList->AddCircleFilled(origin, 3.0f, IM_COL32(240, 240, 240, 220));

    std::array<std::pair<float, Axis>, 3> ordered{};
    for (std::size_t i = 0; i < axes.size(); ++i) {
        const glm::vec3 direction = glm::normalize(orientation * axes[i].direction);
        ordered[i] = {direction.z, axes[i]};
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    for (const auto& item : ordered) {
        const Axis& axis = item.second;
        const glm::vec3 direction = glm::normalize(orientation * axis.direction);
        const ImVec2 end(origin.x + direction.x * axisLength, origin.y - direction.y * axisLength);
        drawList->AddLine(origin, end, axis.color, 2.5f);
        drawList->AddCircleFilled(end, 3.0f, axis.color);
        drawList->AddText(ImVec2(end.x + 5.0f, end.y - 7.0f), axis.color, axis.label);
    }
}

ImU32 legendColor(float value) {
    glm::vec3 color;
    if (value < 0.0f) {
        color = glm::vec3(0.45f, 0.12f, 0.58f);
    } else {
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
        color = stops.back().color;
        for (std::size_t i = 1; i < stops.size(); ++i) {
            if (t <= stops[i].x) {
                const float u = (t - stops[i - 1].x) / (stops[i].x - stops[i - 1].x);
                color = glm::mix(stops[i - 1].color, stops[i].color, u);
                break;
            }
        }
    }
    return ImGui::ColorConvertFloat4ToU32(ImVec4(color.r, color.g, color.b, 1.0f));
}

void drawQualityLegend(QualityMetric metric, int width, int height) {
    if (metric == QualityMetric::None) {
        return;
    }

    const float x = static_cast<float>(width) - 116.0f;
    const float y = 24.0f;
    const float barWidth = 16.0f;
    const float bottomReserve = 150.0f;
    const float barHeight = std::max(140.0f, static_cast<float>(height) - y - bottomReserve);

    ImDrawList* drawList = ImGui::GetForegroundDrawList();
    drawList->AddRectFilled(ImVec2(x - 10.0f, y - 10.0f),
                            ImVec2(x + 92.0f, y + barHeight + 26.0f),
                            IM_COL32(18, 22, 26, 190),
                            4.0f);

    constexpr int kSteps = 160;
    for (int i = 0; i < kSteps; ++i) {
        const float t0 = static_cast<float>(i) / static_cast<float>(kSteps);
        const float t1 = static_cast<float>(i + 1) / static_cast<float>(kSteps);
        const float value = 1.0f - t0;
        drawList->AddRectFilled(
            ImVec2(x, y + t0 * barHeight),
            ImVec2(x + barWidth, y + t1 * barHeight + 1.0f),
            legendColor(value));
    }
    drawList->AddRect(ImVec2(x, y), ImVec2(x + barWidth, y + barHeight), IM_COL32(245, 245, 245, 180));
    for (int tick = 0; tick <= 10; ++tick) {
        const float score = static_cast<float>(tick) * 0.1f;
        const float tickY = y + (1.0f - score) * barHeight;
        drawList->AddLine(ImVec2(x + barWidth + 2.0f, tickY),
                          ImVec2(x + barWidth + 7.0f, tickY),
                          IM_COL32(235, 235, 235, 190),
                          1.0f);
        float labelValue = score;
        if (metric == QualityMetric::Skewness) {
            labelValue = 1.0f - score;
        } else if (metric == QualityMetric::AspectRatio) {
            labelValue = 5.0f - score * 4.0f;
        }
        char label[16];
        if (metric == QualityMetric::AspectRatio && tick == 0) {
            std::snprintf(label, sizeof(label), "5+");
        } else {
            std::snprintf(label, sizeof(label), "%.1f", labelValue);
        }
        drawList->AddText(ImVec2(x + 12.0f + barWidth, tickY - 7.0f),
                          IM_COL32(235, 235, 235, 255),
                          label);
    }
    if (metric == QualityMetric::ScaledJacobian) {
        drawList->AddRectFilled(ImVec2(x, y + barHeight + 8.0f),
                                ImVec2(x + barWidth, y + barHeight + 20.0f),
                                legendColor(-1.0f));
        drawList->AddText(ImVec2(x + 24.0f, y + barHeight + 4.0f), IM_COL32(235, 235, 235, 255), "<0");
    }
}

const char* kVertexShader = R"GLSL(
#version 450 core
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inColor;

uniform mat4 uMvp;
uniform mat4 uModel;

out vec3 vWorldPosition;
out vec3 vNormal;
out vec3 vColor;

void main() {
    vec4 worldPosition = uModel * vec4(inPosition, 1.0);
    vWorldPosition = worldPosition.xyz;
    vNormal = mat3(uModel) * inNormal;
    vColor = inColor;
    gl_Position = uMvp * vec4(inPosition, 1.0);
}
)GLSL";

const char* kFragmentShader = R"GLSL(
#version 450 core
in vec3 vWorldPosition;
in vec3 vNormal;
in vec3 vColor;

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
    vec3 baseColor = uColor * vColor;
    vec3 color = baseColor * (0.38 + 0.62 * diffuse) + vec3(0.18, 0.22, 0.26) * rim;
    outColor = vec4(color, 1.0);
}
)GLSL";

} // namespace

int main(int argc, char** argv) {
    std::string currentMeshPath;
    const auto hasArgument = [&](const std::string& argument) {
        for (int i = 1; i < argc; ++i) {
            if (argv[i] != nullptr && argument == argv[i]) {
                return true;
            }
        }
        return false;
    };
    for (int i = 1; i < argc; ++i) {
        if (argv[i] != nullptr && argv[i][0] != '-') {
            currentMeshPath = argv[i];
            break;
        }
    }
    const bool extractOnly = hasArgument("--extract-only");
    const bool clipComputeSmoke = hasArgument("--clip-compute-smoke");
    const bool subdivExtractSmoke = hasArgument("--subdiv-extract-smoke");
    int guiClusterBlocks = 32;
    auto viewerClusteringParams = [&]() {
        meshblock::ClusteringParams params;
        params.clusterCount = static_cast<uint32_t>(std::max(guiClusterBlocks, 1));
        params.singleBlockFastPathMaxCells = 0;
        return params;
    };

    try {
        const std::filesystem::path startupDirectory = std::filesystem::current_path();
        if (currentMeshPath.empty() && (extractOnly || clipComputeSmoke || subdivExtractSmoke)) {
            throw std::runtime_error("Smoke/extract modes require an input mesh path");
        }

        meshblock::workbench::MeshDocument document =
            currentMeshPath.empty()
                ? meshblock::workbench::MeshDocument()
                : meshblock::workbench::MeshDocument(
                    meshblock::Mesh(currentMeshPath, viewerClusteringParams()),
                    currentMeshPath);
        RenderSource renderSource = currentMeshPath.empty()
            ? RenderSource{}
            : buildRenderSource(
                document.mesh().positions(),
                document.mesh().cells(),
                RenderSourceMode::SurfaceOnly);
        RenderSource clipSource;
        RenderMesh render;
        std::vector<uint8_t> visibleCells;
        if (!currentMeshPath.empty()) {
            rebuildRenderMesh(renderSource, ClipPlane{}, render, visibleCells);
        }
        if (!currentMeshPath.empty() && render.vertices.empty()) {
            throw std::runtime_error("No boundary faces were extracted from the mesh");
        }

        if (extractOnly) {
            std::cout << "Mesh render extraction\n";
            std::cout << "  file: " << document.path() << '\n';
            std::cout << "  vertices: " << document.mesh().positions().size() << '\n';
            std::cout << "  cells: " << document.mesh().cells().size() << '\n';
            std::cout << "  boundary faces: " << render.boundaryFaces << '\n';
            std::cout << "  render vertices: " << render.vertices.size() << '\n';
            std::cout << "  triangle indices: " << render.triangleIndices.size() << '\n';
            std::cout << "  line indices: " << render.lineIndices.size() << '\n';
            return 0;
        }

        if (subdivExtractSmoke) {
            meshblock::MeshSubdivisionTiming timing;
            meshblock::MeshSubdivisionWithBoundary subdivided =
                document.mesh().catmullClarkSubdivideGpuWithBoundary(&timing);
            RenderSource subdivSource = buildRenderSourceFromBoundaryFaces(
                subdivided.mesh.positions(),
                subdivided.boundaryFaces);
            RenderMesh subdivRender;
            std::vector<uint8_t> subdivVisibleCells;
            rebuildRenderMesh(subdivSource, ClipPlane{}, subdivRender, subdivVisibleCells);
            std::cout << "Subdivision render extraction\n";
            std::cout << "  file: " << document.path() << '\n';
            std::cout << "  source cells: " << document.mesh().cells().size() << '\n';
            std::cout << "  subdivided vertices: " << subdivided.mesh.positions().size() << '\n';
            std::cout << "  subdivided cells: " << subdivided.mesh.cells().size() << '\n';
            std::cout << "  boundary faces: " << subdivRender.boundaryFaces << '\n';
            std::cout << "  render vertices: " << subdivRender.vertices.size() << '\n';
            std::cout << "  triangle indices: " << subdivRender.triangleIndices.size() << '\n';
            std::cout << "  line indices: " << subdivRender.lineIndices.size() << '\n';
            std::cout << "  subdivide mesh: " << timing.totalMs << " ms\n";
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
        state.operationStatus = currentMeshPath.empty() ? "No mesh loaded" : "Ready";
        if (!currentMeshPath.empty()) {
            resetCameraToBounds(state, renderSource.bounds);
        }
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
        ClipCacheKey lastClipKey = makeClipCacheKey(ClipPlane{});
        std::future<SubdivisionJobResult> subdivisionJob;
        bool subdivisionInProgress = false;
        std::future<SmoothingJobResult> smoothingJob;
        bool smoothingInProgress = false;
        std::future<ClipWarmupResult> clipWarmupJob;
        bool clipWarmupInProgress = false;
        std::future<std::vector<uint32_t>> partitionJob;
        bool partitionInProgress = false;
        std::vector<uint32_t> partitionLabels;
        meshblock::quality::ScaledJacobianResult scaledJacobian;
        meshblock::quality::AspectRatioResult aspectRatio;
        meshblock::quality::SkewnessResult skewness;
        bool hasScaledJacobian = false;
        bool hasAspectRatio = false;
        bool hasSkewness = false;
        std::vector<uint8_t> qualityThresholdMask;

        auto clearQualityCache = [&]() {
            partitionLabels.clear();
            scaledJacobian = {};
            aspectRatio = {};
            skewness = {};
            hasScaledJacobian = false;
            hasAspectRatio = false;
            hasSkewness = false;
            qualityThresholdMask.clear();
            state.qualityThresholdEnabled = false;
        };

        auto activeQualityRawValues = [&]() -> const std::vector<float>* {
            if (!state.qualityEnabled) {
                return nullptr;
            }
            if (state.activeQualityMetric == QualityMetric::ScaledJacobian && hasScaledJacobian) {
                return &scaledJacobian.rawValues;
            }
            if (state.activeQualityMetric == QualityMetric::AspectRatio && hasAspectRatio) {
                return &aspectRatio.rawValues;
            }
            if (state.activeQualityMetric == QualityMetric::Skewness && hasSkewness) {
                return &skewness.rawValues;
            }
            return nullptr;
        };

        auto activeQualityDisplayValues = [&]() -> const std::vector<float>* {
            if (!state.qualityEnabled) {
                return nullptr;
            }
            if (state.activeQualityMetric == QualityMetric::ScaledJacobian && hasScaledJacobian) {
                return &scaledJacobian.values;
            }
            if (state.activeQualityMetric == QualityMetric::AspectRatio && hasAspectRatio) {
                return &aspectRatio.values;
            }
            if (state.activeQualityMetric == QualityMetric::Skewness && hasSkewness) {
                return &skewness.values;
            }
            return nullptr;
        };

        auto refreshQualityThresholdMask = [&]() -> const std::vector<uint8_t>* {
            if (!state.qualityThresholdEnabled || state.activeQualityMetric == QualityMetric::None) {
                qualityThresholdMask.clear();
                return nullptr;
            }
            const std::vector<float>* rawValues = activeQualityRawValues();
            if (rawValues == nullptr) {
                qualityThresholdMask.clear();
                return nullptr;
            }
            qualityThresholdMask.assign(rawValues->size(), 0);
            for (std::size_t cellId = 0; cellId < rawValues->size(); ++cellId) {
                qualityThresholdMask[cellId] = isWorseThanQualityThreshold(
                    state.activeQualityMetric,
                    (*rawValues)[cellId],
                    state.qualityThreshold) ? 1u : 0u;
            }
            return &qualityThresholdMask;
        };

        auto ensureThresholdClipSource = [&]() {
            if (clipSource.positions.empty() || clipSource.cells != &document.mesh().cells()) {
                clipSource = buildRenderSource(
                    document.mesh().positions(),
                    document.mesh().cells(),
                    RenderSourceMode::FullClipping);
            }
        };

        auto applyQualityValues = [&](const std::vector<float>& values) {
            state.surfaceColor = glm::vec3(1.0f);
            const std::vector<uint8_t>* thresholdMask = refreshQualityThresholdMask();
            if (state.enableClip) {
                const ClipPlane qualityClip = makeActiveClipPlane(state, renderSource.bounds);
                if (thresholdMask != nullptr) {
                    ensureThresholdClipSource();
                    rebuildRenderMesh(
                        clipSource,
                        qualityClip,
                        render,
                        visibleCells,
                        &values,
                        thresholdMask);
                    updateGpuMesh(gpu, render);
                } else if (shouldUseLargeClipPath(document.mesh())) {
                    if (gpuClipperAvailable) {
                        destroyGpuClipper(gpuClipper);
                        gpuClipperAvailable = false;
                    }
                    clipSource = {};
                    rebuildLargeClipRenderMesh(
                        renderSource,
                        document.mesh().positions(),
                        document.mesh().cells(),
                        qualityClip,
                        render,
                        &values);
                    updateGpuMesh(gpu, render);
                } else {
                    ensureClipResources(document.mesh(), clipSource, gpuClipper, gpuClipperAvailable);
                    if (gpuClipperAvailable) {
                        updateGpuMeshWithClipCompute(
                            gpuClipper,
                            gpu,
                            render,
                            qualityClip,
                            &values);
                    } else {
                        rebuildRenderMesh(
                            clipSource,
                            qualityClip,
                            render,
                            visibleCells,
                            &values);
                        updateGpuMesh(gpu, render);
                    }
                }
            } else {
                if (thresholdMask != nullptr) {
                    ensureThresholdClipSource();
                    rebuildRenderMesh(clipSource, ClipPlane{}, render, visibleCells, &values, thresholdMask);
                } else {
                    renderSource = buildRenderSource(
                        document.mesh().positions(),
                        document.mesh().cells(),
                        RenderSourceMode::SurfaceOnly);
                    rebuildRenderMesh(renderSource, ClipPlane{}, render, visibleCells, &values);
                }
                updateGpuMesh(gpu, render);
            }
        };

        auto applyResidentClipperQuality = [&]() {
            const ClipPlane qualityClip = makeActiveClipPlane(state, renderSource.bounds);
            updateGpuMeshWithClipComputeResidentQuality(
                gpuClipper,
                gpu,
                render,
                qualityClip);
        };

        auto canUseOpenGlQualityCompute = [&]() {
            return state.enableClip &&
                   !shouldUseLargeClipPath(document.mesh());
        };

        if (clipComputeSmoke) {
            state.enableClip = true;
            state.clipPosition = 0.0f;
            const ClipPlane smokeClip = makeActiveClipPlane(state, renderSource.bounds);
            const bool largeClipPath = shouldUseLargeClipPath(document.mesh());
            if (largeClipPath) {
                rebuildLargeClipRenderMesh(
                    renderSource,
                    document.mesh().positions(),
                    document.mesh().cells(),
                    smokeClip,
                    render);
                updateGpuMesh(gpu, render);
            } else {
                ensureClipResources(document.mesh(), clipSource, gpuClipper, gpuClipperAvailable);
                if (!gpuClipperAvailable) {
                    throw std::runtime_error("GPU clipping compute path is not available");
                }
                updateGpuMeshWithClipCompute(gpuClipper, gpu, render, smokeClip);
            }
            std::cout << "GPU clip compute smoke\n";
            std::cout << "  file: " << document.path() << '\n';
            std::cout << "  path: " << (largeClipPath ? "large-on-demand" : "gpu-compute") << '\n';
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

            if (partitionInProgress &&
                partitionJob.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                try {
                    partitionLabels = partitionJob.get();
                    state.enableClip = false;
                    state.lockClipPlane = false;
                    state.qualityEnabled = false;
                    state.activeQualityMetric = QualityMetric::None;
                    state.qualityThresholdEnabled = false;
                    renderSource = buildRenderSource(document.mesh().positions(), document.mesh().cells(),
                                                     RenderSourceMode::SurfaceOnly);
                    rebuildRenderMesh(renderSource, ClipPlane{}, render, visibleCells);
                    // Surface-only sources contain exactly one output quad per boundary face.
                    for (std::size_t i = 0; i < renderSource.faces.size(); ++i) {
                        const uint32_t cell = renderSource.faces[i].sourceCell;
                        if (cell >= partitionLabels.size() || 4 * i + 3 >= render.vertices.size()) continue;
                        const float hue = std::fmod(partitionLabels[cell] * 0.61803398875f, 1.0f);
                        float r, g, b;
                        ImGui::ColorConvertHSVtoRGB(hue, 0.65f, 0.95f, r, g, b);
                        for (std::size_t j = 0; j < 4; ++j) render.vertices[4 * i + j].color = glm::vec3(r, g, b);
                    }
                    updateGpuMesh(gpu, render);
                    lastClipKey = makeClipCacheKey(ClipPlane{});
                    state.operationStatus = "Topology-aware partition complete";
                } catch (const std::exception& e) {
                    partitionLabels.clear();
                    state.operationStatus = std::string("Partition failed: ") + e.what();
                }
                partitionInProgress = false;
            }

            if (subdivisionInProgress &&
                subdivisionJob.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                try {
                    SubdivisionJobResult jobResult = subdivisionJob.get();
                    const std::string logPath = writeSubdivisionTimingLog(
                        startupDirectory,
                        document.path(),
                        jobResult.sourceVertexCount,
                        jobResult.sourceCellCount,
                        jobResult.subdivided.mesh.positions().size(),
                        jobResult.subdivided.mesh.cells().size(),
                        jobResult.subdivided.boundaryFaces.size(),
                        jobResult.subdivideWallMs,
                        jobResult.timing);
                    const std::vector<std::array<uint32_t, 4>>& boundaryFaces =
                        jobResult.subdivided.boundaryFaces;
                    document.replaceCurrent(
                        meshblock::workbench::MeshDocumentState{
                            std::move(jobResult.subdivided.mesh),
                            document.path(),
                            document.subdivisionLevel() + 1},
                        "Subdiv");
                    clearQualityCache();
                    state.qualityEnabled = false;
                    state.activeQualityMetric = QualityMetric::None;
                    ViewerRebuildTiming viewerTiming;
                    rebuildViewerCaches(
                        document.mesh(),
                        state,
                        ViewResetMode::Retarget,
                        renderSource,
                        render,
                        visibleCells,
                        gpu,
                        gpuClipper,
                        gpuClipperAvailable,
                        lastClipKey,
                        &viewerTiming,
                        &boundaryFaces);
                    appendViewerRebuildTimingLog(logPath, viewerTiming);
                    state.operationStatus = "Subdivision complete";
                } catch (const std::exception& e) {
                    if (gpu.vao == 0) {
                        try {
                            rebuildViewerCaches(
                                document.mesh(),
                                state,
                                ViewResetMode::Retarget,
                                renderSource,
                                render,
                                visibleCells,
                                gpu,
                                gpuClipper,
                                gpuClipperAvailable,
                                lastClipKey);
                        } catch (const std::exception& rebuildError) {
                            std::cerr << "Failed to restore render caches: " << rebuildError.what() << '\n';
                        }
                    }
                    state.operationStatus = std::string("Subdivision failed: ") + e.what();
                    std::cerr << state.operationStatus << '\n';
                }
                subdivisionInProgress = false;
            }

            if (smoothingInProgress &&
                smoothingJob.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                try {
                    SmoothingJobResult jobResult = smoothingJob.get();
                    const std::string logPath = writeSmoothingTimingLog(
                        startupDirectory,
                        document.path(),
                        jobResult.sourceVertexCount,
                        jobResult.sourceCellCount,
                        jobResult.smoothed.positions().size(),
                        jobResult.smoothed.cells().size(),
                        jobResult.boundaryFaces.size(),
                        jobResult.smoothBoundary,
                        jobResult.qualityOptimize,
                        jobResult.smoothWallMs,
                        jobResult.timing);
                    const uint32_t currentLevel = document.subdivisionLevel();
                    const char* undoLabel = jobResult.qualityOptimize ? "CAE_Optimize" : "Laplacian";
                    document.replaceCurrent(
                        meshblock::workbench::MeshDocumentState{
                            std::move(jobResult.smoothed),
                            document.path(),
                            currentLevel},
                        undoLabel);
                    clearQualityCache();
                    state.qualityEnabled = false;
                    state.activeQualityMetric = QualityMetric::None;
                    ViewerRebuildTiming viewerTiming;
                    rebuildViewerCaches(
                        document.mesh(),
                        state,
                        ViewResetMode::Retarget,
                        renderSource,
                        render,
                        visibleCells,
                        gpu,
                        gpuClipper,
                        gpuClipperAvailable,
                        lastClipKey,
                        &viewerTiming,
                        jobResult.boundaryFaces.empty() ? nullptr : &jobResult.boundaryFaces);
                    appendViewerRebuildTimingLog(
                        logPath,
                        viewerTiming,
                        jobResult.qualityOptimize ? "Viewer post-cae-optimize" : "Viewer post-laplacian");
                    state.operationStatus =
                        jobResult.qualityOptimize ? "CAE optimize complete" : "Laplacian complete";
                } catch (const std::exception& e) {
                    if (gpu.vao == 0) {
                        try {
                            rebuildViewerCaches(
                                document.mesh(),
                                state,
                                ViewResetMode::Retarget,
                                renderSource,
                                render,
                                visibleCells,
                                gpu,
                                gpuClipper,
                                gpuClipperAvailable,
                                lastClipKey);
                        } catch (const std::exception& rebuildError) {
                            std::cerr << "Failed to restore render caches: " << rebuildError.what() << '\n';
                        }
                    }
                    state.operationStatus = std::string("Optimization failed: ") + e.what();
                    std::cerr << state.operationStatus << '\n';
                }
                smoothingInProgress = false;
            }

            if (clipWarmupInProgress &&
                clipWarmupJob.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                try {
                    ClipWarmupResult warmup = clipWarmupJob.get();
                    clipSource = std::move(warmup.source);
                    const bool available = recreateGpuClipper(clipSource, gpuClipper, gpuClipperAvailable);
                    std::ostringstream status;
                    status << "Clip cache ready";
                    if (available) {
                        status << ", GPU clipper available";
                    } else {
                        status << ", GPU clipper unavailable";
                    }
                    state.operationStatus = status.str();
                } catch (const std::exception& e) {
                    clipSource = {};
                    if (gpuClipperAvailable) {
                        destroyGpuClipper(gpuClipper);
                        gpuClipperAvailable = false;
                    }
                    state.operationStatus = std::string("Clip cache warmup failed: ") + e.what();
                    std::cerr << state.operationStatus << '\n';
                }
                clipWarmupInProgress = false;
            }

            if (state.showStats) {
                ImGui::Begin("Mesh", &state.showStats);
                const bool hasMesh = !document.mesh().positions().empty() && !document.mesh().cells().empty();
                const bool operationBusy = subdivisionInProgress || smoothingInProgress || clipWarmupInProgress || partitionInProgress;
                ImGui::Text("File: %s", hasMesh ? document.path().c_str() : "(none)");
                ImGui::Text("Subdivision level: %u", document.subdivisionLevel());
                ImGui::Text("Vertices: %zu    Hex cells: %zu",
                            document.mesh().positions().size(),
                            document.mesh().cells().size());
                ImGui::Text("Visible faces: %u", render.boundaryFaces);
                int editedClusterBlocks = guiClusterBlocks;
                ImGui::SetNextItemWidth(120.0f);
                if (operationBusy) ImGui::BeginDisabled();
                if (ImGui::InputInt("Cluster blocks", &editedClusterBlocks)) {
                    if (!partitionLabels.empty()) {
                        partitionLabels.clear();
                        rebuildRenderMesh(renderSource, ClipPlane{}, render, visibleCells);
                        updateGpuMesh(gpu, render);
                    }
                    guiClusterBlocks = std::max(1, editedClusterBlocks);
                    if (hasMesh) {
                        document.mesh().setClusteringParams(viewerClusteringParams());
                    }
                }
                ImGui::SameLine();
                ImGui::Checkbox("Smooth surface", &state.smoothBoundary);
                if (operationBusy) ImGui::EndDisabled();
                if (!hasMesh || operationBusy) ImGui::BeginDisabled();
                if (ImGui::Button("Topology-aware partition")) {
                    try {
                        auto positions = document.mesh().positions();
                        auto cells = document.mesh().cells();
                        auto params = viewerClusteringParams();
                        partitionJob = std::async(std::launch::async,
                            [positions = std::move(positions), cells = std::move(cells), params]() {
                                return meshblock::topologyAwarePartitionHexes(positions, cells, params);
                            });
                        partitionInProgress = true;
                        state.operationStatus = "Computing topology-aware partition...";
                    } catch (const std::exception& e) {
                        state.operationStatus = std::string("Partition failed: ") + e.what();
                    }
                }
                if (!hasMesh || operationBusy) ImGui::EndDisabled();
                ImGui::Separator();
                if (operationBusy) {
                    ImGui::BeginDisabled();
                }
                if (ImGui::Button("Import")) {
                    const std::string path = chooseImportMeshFile();
                    if (!path.empty()) {
                        try {
                            meshblock::Mesh imported(path, viewerClusteringParams());
                            RenderSource newSource = buildRenderSource(
                                imported.positions(),
                                imported.cells(),
                                RenderSourceMode::SurfaceOnly);
                            RenderMesh newRender;
                            std::vector<uint8_t> newVisibleCells;
                            rebuildRenderMesh(newSource, ClipPlane{}, newRender, newVisibleCells);
                            if (newRender.vertices.empty()) {
                                throw std::runtime_error("No boundary faces were extracted from the imported mesh");
                            }

                            releaseRenderCaches(
                                renderSource,
                                clipSource,
                                render,
                                visibleCells,
                                gpu,
                                gpuClipper,
                                gpuClipperAvailable);
                            document.replaceCurrent(
                                meshblock::workbench::MeshDocumentState{std::move(imported), path, 0},
                                "Import");
                            clearQualityCache();
                            state.qualityEnabled = false;
                            state.activeQualityMetric = QualityMetric::None;
                            renderSource = std::move(newSource);
                            render = std::move(newRender);
                            visibleCells = std::move(newVisibleCells);
                            render.bounds = renderSource.bounds;
                            resetCameraToBounds(state, renderSource.bounds);
                            state.enableClip = false;
                            state.lockClipPlane = false;
                            gpu = uploadRenderMesh(render);
                            lastClipKey = makeClipCacheKey(ClipPlane{});
                            state.operationStatus = "Imported mesh";
                        } catch (const std::exception& e) {
                            state.operationStatus = std::string("Import failed: ") + e.what();
                            std::cerr << state.operationStatus << '\n';
                        }
                    }
                }
                if (operationBusy) {
                    ImGui::EndDisabled();
                }
                ImGui::SameLine();
                if (!hasMesh || subdivisionInProgress || smoothingInProgress) {
                    ImGui::BeginDisabled();
                }
                if (ImGui::Button("Export")) {
                    const std::string path = chooseExportMeshFile();
                    if (!path.empty()) {
                        try {
                            document.mesh().saveMeshFile(path);
                            state.operationStatus = "Exported mesh";
                        } catch (const std::exception& e) {
                            state.operationStatus = std::string("Export failed: ") + e.what();
                            std::cerr << state.operationStatus << '\n';
                        }
                    }
                }
                if (!hasMesh || subdivisionInProgress || smoothingInProgress) {
                    ImGui::EndDisabled();
                }
                ImGui::SameLine();
                const bool undoDisabled = !document.canUndo() || operationBusy;
                if (undoDisabled) {
                    ImGui::BeginDisabled();
                }
                if (ImGui::Button("Undo")) {
                    try {
                        const std::string undoLabel = document.undoLabel();
                        if (document.undo()) {
                            clearQualityCache();
                            state.qualityEnabled = false;
                            state.activeQualityMetric = QualityMetric::None;
                            releaseRenderCaches(
                                renderSource,
                                clipSource,
                                render,
                                visibleCells,
                                gpu,
                                gpuClipper,
                                gpuClipperAvailable);
                            if (document.mesh().positions().empty() || document.mesh().cells().empty()) {
                                state.enableClip = false;
                                state.lockClipPlane = false;
                                lastClipKey = makeClipCacheKey(ClipPlane{});
                                gpu = uploadRenderMesh(render);
                            } else {
                                rebuildViewerCaches(
                                    document.mesh(),
                                    state,
                                    undoLabel == "Import" ? ViewResetMode::Reset : ViewResetMode::Retarget,
                                    renderSource,
                                    render,
                                    visibleCells,
                                    gpu,
                                    gpuClipper,
                                    gpuClipperAvailable,
                                    lastClipKey);
                            }
                            state.operationStatus = "Undo complete";
                        }
                    } catch (const std::exception& e) {
                        state.operationStatus = std::string("Undo failed: ") + e.what();
                        std::cerr << state.operationStatus << '\n';
                    }
                }
                if (undoDisabled) {
                    ImGui::EndDisabled();
                }
                ImGui::Separator();
                const bool subdivDisabled = !hasMesh || operationBusy;
                if (subdivDisabled) {
                    ImGui::BeginDisabled();
                }
                if (ImGui::Button("CC_Subdiv")) {
                    try {
                        const std::size_t sourceVertexCount = document.mesh().positions().size();
                        const std::size_t sourceCellCount = document.mesh().cells().size();
                        if (state.enableClip && !renderSource.positions.empty()) {
                            rebuildRenderMesh(renderSource, ClipPlane{}, render, visibleCells);
                            updateGpuMesh(gpu, render);
                        }
                        state.enableClip = false;
                        state.lockClipPlane = false;
                        clearQualityCache();
                        state.qualityEnabled = false;
                        state.activeQualityMetric = QualityMetric::None;
                        lastClipKey = makeClipCacheKey(ClipPlane{});
                        releaseSubdivisionCpuCaches(
                            renderSource,
                            clipSource,
                            visibleCells,
                            gpuClipper,
                            gpuClipperAvailable);
                        document.mesh().setClusteringParams(viewerClusteringParams());
                        const meshblock::Mesh* sourceMesh = &document.mesh();
                        subdivisionJob = std::async(
                            std::launch::async,
                            [sourceMesh, sourceVertexCount, sourceCellCount]() {
                                SubdivisionJobResult result;
                                result.sourceVertexCount = sourceVertexCount;
                                result.sourceCellCount = sourceCellCount;
                                const auto subdivideBegin = std::chrono::steady_clock::now();
                                result.subdivided =
                                    sourceMesh->catmullClarkSubdivideGpuWithBoundary(&result.timing);
                                const auto subdivideEnd = std::chrono::steady_clock::now();
                                result.subdivideWallMs =
                                    std::chrono::duration<double, std::milli>(
                                        subdivideEnd - subdivideBegin).count();
                                return result;
                            });
                        subdivisionInProgress = true;
                        state.operationStatus = "Subdividing...";
                    } catch (const std::exception& e) {
                        if (gpu.vao == 0) {
                            try {
                                rebuildViewerCaches(
                                    document.mesh(),
                                    state,
                                    ViewResetMode::Retarget,
                                    renderSource,
                                    render,
                                    visibleCells,
                                    gpu,
                                    gpuClipper,
                                    gpuClipperAvailable,
                                    lastClipKey);
                            } catch (const std::exception& rebuildError) {
                                std::cerr << "Failed to restore render caches: " << rebuildError.what() << '\n';
                            }
                        }
                        state.operationStatus = std::string("Subdivision failed: ") + e.what();
                        std::cerr << state.operationStatus << '\n';
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("Laplacian")) {
                    try {
                        const std::size_t sourceVertexCount = document.mesh().positions().size();
                        const std::size_t sourceCellCount = document.mesh().cells().size();
                        const bool smoothBoundary = state.smoothBoundary;
                        std::vector<std::array<uint32_t, 4>> boundaryFaces =
                            boundaryFacesFromRenderSource(renderSource);
                        if (state.enableClip && !renderSource.positions.empty()) {
                            rebuildRenderMesh(renderSource, ClipPlane{}, render, visibleCells);
                            updateGpuMesh(gpu, render);
                        }
                        state.enableClip = false;
                        state.lockClipPlane = false;
                        clearQualityCache();
                        state.qualityEnabled = false;
                        state.activeQualityMetric = QualityMetric::None;
                        lastClipKey = makeClipCacheKey(ClipPlane{});
                        releaseSubdivisionCpuCaches(
                            renderSource,
                            clipSource,
                            visibleCells,
                            gpuClipper,
                            gpuClipperAvailable);
                        document.mesh().setClusteringParams(viewerClusteringParams());
                        const meshblock::Mesh* sourceMesh = &document.mesh();
                        smoothingJob = std::async(
                            std::launch::async,
                            [sourceMesh,
                             sourceVertexCount,
                             sourceCellCount,
                             smoothBoundary,
                             boundaryFaces = std::move(boundaryFaces)]() mutable {
                                SmoothingJobResult result;
                                result.sourceVertexCount = sourceVertexCount;
                                result.sourceCellCount = sourceCellCount;
                                result.smoothBoundary = smoothBoundary;
                                result.boundaryFaces = std::move(boundaryFaces);
                                const auto smoothBegin = std::chrono::steady_clock::now();
                                result.smoothed = sourceMesh->laplacianSmoothGpu(
                                    1,
                                    0.5f,
                                    !smoothBoundary,
                                    &result.timing);
                                const auto smoothEnd = std::chrono::steady_clock::now();
                                result.smoothWallMs =
                                    std::chrono::duration<double, std::milli>(
                                        smoothEnd - smoothBegin).count();
                                return result;
                            });
                        smoothingInProgress = true;
                        state.operationStatus = "Smoothing...";
                    } catch (const std::exception& e) {
                        if (gpu.vao == 0) {
                            try {
                                rebuildViewerCaches(
                                    document.mesh(),
                                    state,
                                    ViewResetMode::Retarget,
                                    renderSource,
                                    render,
                                    visibleCells,
                                    gpu,
                                    gpuClipper,
                                    gpuClipperAvailable,
                                    lastClipKey);
                            } catch (const std::exception& rebuildError) {
                                std::cerr << "Failed to restore render caches: " << rebuildError.what() << '\n';
                            }
                        }
                        state.operationStatus = std::string("Laplacian failed: ") + e.what();
                        std::cerr << state.operationStatus << '\n';
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("CAE_Optimize")) {
                    try {
                        const std::size_t sourceVertexCount = document.mesh().positions().size();
                        const std::size_t sourceCellCount = document.mesh().cells().size();
                        const bool smoothBoundary = state.smoothBoundary;
                        std::vector<std::array<uint32_t, 4>> boundaryFaces =
                            boundaryFacesFromRenderSource(renderSource);
                        if (state.enableClip && !renderSource.positions.empty()) {
                            rebuildRenderMesh(renderSource, ClipPlane{}, render, visibleCells);
                            updateGpuMesh(gpu, render);
                        }
                        state.enableClip = false;
                        state.lockClipPlane = false;
                        clearQualityCache();
                        state.qualityEnabled = false;
                        state.activeQualityMetric = QualityMetric::None;
                        lastClipKey = makeClipCacheKey(ClipPlane{});
                        releaseSubdivisionCpuCaches(
                            renderSource,
                            clipSource,
                            visibleCells,
                            gpuClipper,
                            gpuClipperAvailable);
                        document.mesh().setClusteringParams(viewerClusteringParams());
                        const meshblock::Mesh* sourceMesh = &document.mesh();
                        smoothingJob = std::async(
                            std::launch::async,
                            [sourceMesh,
                             sourceVertexCount,
                             sourceCellCount,
                             smoothBoundary,
                             boundaryFaces = std::move(boundaryFaces)]() mutable {
                                SmoothingJobResult result;
                                result.sourceVertexCount = sourceVertexCount;
                                result.sourceCellCount = sourceCellCount;
                                result.smoothBoundary = smoothBoundary;
                                result.qualityOptimize = true;
                                result.boundaryFaces = std::move(boundaryFaces);
                                const auto optimizeBegin = std::chrono::steady_clock::now();
                                result.smoothed = sourceMesh->caeOptimizeCpu(
                                    1,
                                    0.5f,
                                    !smoothBoundary,
                                    &result.timing);
                                const auto optimizeEnd = std::chrono::steady_clock::now();
                                result.smoothWallMs =
                                    std::chrono::duration<double, std::milli>(
                                        optimizeEnd - optimizeBegin).count();
                                return result;
                            });
                        smoothingInProgress = true;
                        state.operationStatus = "Optimizing...";
                    } catch (const std::exception& e) {
                        if (gpu.vao == 0) {
                            try {
                                rebuildViewerCaches(
                                    document.mesh(),
                                    state,
                                    ViewResetMode::Retarget,
                                    renderSource,
                                    render,
                                    visibleCells,
                                    gpu,
                                    gpuClipper,
                                    gpuClipperAvailable,
                                    lastClipKey);
                            } catch (const std::exception& rebuildError) {
                                std::cerr << "Failed to restore render caches: " << rebuildError.what() << '\n';
                            }
                        }
                        state.operationStatus = std::string("CAE optimization failed: ") + e.what();
                        std::cerr << state.operationStatus << '\n';
                    }
                }
                if (subdivDisabled) {
                    ImGui::EndDisabled();
                }
                ImGui::Separator();
                const bool qualityDisabled = !hasMesh || operationBusy;
                if (qualityDisabled) {
                    ImGui::BeginDisabled();
                }
                bool qualityEnabled = state.qualityEnabled;
                if (ImGui::Checkbox("Quality", &qualityEnabled)) {
                    try {
                        if (qualityEnabled && !partitionLabels.empty()) {
                            partitionLabels.clear();
                            rebuildRenderMesh(renderSource, ClipPlane{}, render, visibleCells);
                            updateGpuMesh(gpu, render);
                        }
                        state.qualityEnabled = qualityEnabled;
                        if (!state.qualityEnabled) {
                            state.activeQualityMetric = QualityMetric::None;
                            state.qualityThresholdEnabled = false;
                            qualityThresholdMask.clear();
                            if (!state.enableClip) {
                                rebuildRenderMesh(renderSource, ClipPlane{}, render, visibleCells);
                                updateGpuMesh(gpu, render);
                            } else {
                                lastClipKey = ClipCacheKey{false, 999999.0f, glm::vec3(0.0f)};
                            }
                        }
                    } catch (const std::exception& e) {
                        state.qualityEnabled = false;
                        state.activeQualityMetric = QualityMetric::None;
                        state.qualityThresholdEnabled = false;
                        qualityThresholdMask.clear();
                        state.operationStatus = std::string("Quality failed: ") + e.what();
                        std::cerr << state.operationStatus << '\n';
                    }
                }
                if (state.qualityEnabled) {
                    ImGui::SameLine();
                    const char* preview = state.activeQualityMetric == QualityMetric::ScaledJacobian ? "Scaled Jacobian" :
                        state.activeQualityMetric == QualityMetric::Skewness ? "Skewness" :
                        state.activeQualityMetric == QualityMetric::AspectRatio ? "Aspect Ratio" :
                        "Select metric";
                    ImGui::SetNextItemWidth(250.0f);
                    if (ImGui::BeginCombo("##QualityMetric", preview)) {
                        if (ImGui::Selectable("Scaled Jacobian",
                                              state.activeQualityMetric == QualityMetric::ScaledJacobian)) {
                            try {
                                double computeMs = 0.0;
                                bool usedResidentQuality = false;
                                if (!hasScaledJacobian) {
                                    const auto qualityBegin = std::chrono::steady_clock::now();
                                    if (canUseOpenGlQualityCompute()) {
                                        ensureClipResources(document.mesh(), clipSource, gpuClipper, gpuClipperAvailable);
                                        if (gpuClipperAvailable) {
                                            scaledJacobian = computeGpuClipperQuality(
                                                gpuClipper,
                                                GpuQualityMetric::ScaledJacobian);
                                            usedResidentQuality = true;
                                        }
                                    }
                                    if (!usedResidentQuality) {
                                        scaledJacobian = meshblock::quality::computeScaledJacobianGpu(
                                            document.mesh().positions(),
                                            document.mesh().cells());
                                    }
                                    const auto qualityEnd = std::chrono::steady_clock::now();
                                    computeMs = elapsedMs(qualityBegin, qualityEnd);
                                    hasScaledJacobian = true;
                                }

                                if (state.activeQualityMetric != QualityMetric::ScaledJacobian) {
                                    state.qualityThreshold = defaultQualityThreshold(QualityMetric::ScaledJacobian);
                                }
                                state.activeQualityMetric = QualityMetric::ScaledJacobian;
                                if (usedResidentQuality) {
                                    applyResidentClipperQuality();
                                } else {
                                    applyQualityValues(scaledJacobian.values);
                                }

                                std::ostringstream status;
                                status << "Scaled Jacobian " << (computeMs > 0.0 ? "computed" : "cached")
                                       << ": min " << scaledJacobian.minValue
                                       << ", mean " << scaledJacobian.meanValue;
                                if (!state.enableClip &&
                                    !shouldUseLargeClipPath(document.mesh()) &&
                                    !gpuClipperAvailable &&
                                    !clipWarmupInProgress) {
                                    const meshblock::Mesh* sourceMesh = &document.mesh();
                                    clipWarmupJob = std::async(std::launch::async, [sourceMesh]() {
                                        ClipWarmupResult result;
                                        const auto begin = std::chrono::steady_clock::now();
                                        result.source = buildRenderSource(
                                            sourceMesh->positions(),
                                            sourceMesh->cells(),
                                            RenderSourceMode::FullClipping);
                                        const auto end = std::chrono::steady_clock::now();
                                        result.buildSourceMs = elapsedMs(begin, end);
                                        return result;
                                    });
                                    clipWarmupInProgress = true;
                                    status << "; preparing clip cache";
                                }
                                state.operationStatus = status.str();
                            } catch (const std::exception& e) {
                                state.activeQualityMetric = QualityMetric::None;
                                state.operationStatus = std::string("Scaled Jacobian failed: ") + e.what();
                                std::cerr << state.operationStatus << '\n';
                            }
                        }
                        if (ImGui::Selectable("Skewness", state.activeQualityMetric == QualityMetric::Skewness)) {
                            try {
                                double computeMs = 0.0;
                                bool usedResidentQuality = false;
                                if (!hasSkewness) {
                                    const auto qualityBegin = std::chrono::steady_clock::now();
                                    if (canUseOpenGlQualityCompute()) {
                                        ensureClipResources(document.mesh(), clipSource, gpuClipper, gpuClipperAvailable);
                                        if (gpuClipperAvailable) {
                                            skewness = computeGpuClipperQuality(
                                                gpuClipper,
                                                GpuQualityMetric::Skewness);
                                            usedResidentQuality = true;
                                        }
                                    }
                                    if (!usedResidentQuality) {
                                        skewness = meshblock::quality::computeSkewnessGpu(
                                            document.mesh().positions(),
                                            document.mesh().cells());
                                    }
                                    const auto qualityEnd = std::chrono::steady_clock::now();
                                    computeMs = elapsedMs(qualityBegin, qualityEnd);
                                    hasSkewness = true;
                                }

                                if (state.activeQualityMetric != QualityMetric::Skewness) {
                                    state.qualityThreshold = defaultQualityThreshold(QualityMetric::Skewness);
                                }
                                state.activeQualityMetric = QualityMetric::Skewness;
                                if (usedResidentQuality) {
                                    applyResidentClipperQuality();
                                } else {
                                    applyQualityValues(skewness.values);
                                }

                                std::ostringstream status;
                                status << "Skewness " << (computeMs > 0.0 ? "computed" : "cached")
                                       << ": min " << skewness.minValue
                                       << ", mean " << skewness.meanValue
                                       << ", max " << skewness.maxValue;
                                state.operationStatus = status.str();
                            } catch (const std::exception& e) {
                                state.activeQualityMetric = QualityMetric::None;
                                state.operationStatus = std::string("Skewness failed: ") + e.what();
                                std::cerr << state.operationStatus << '\n';
                            }
                        }
                        if (ImGui::Selectable("Aspect Ratio",
                                              state.activeQualityMetric == QualityMetric::AspectRatio)) {
                            try {
                                double computeMs = 0.0;
                                bool usedResidentQuality = false;
                                if (!hasAspectRatio) {
                                    const auto qualityBegin = std::chrono::steady_clock::now();
                                    if (canUseOpenGlQualityCompute()) {
                                        ensureClipResources(document.mesh(), clipSource, gpuClipper, gpuClipperAvailable);
                                        if (gpuClipperAvailable) {
                                            aspectRatio = computeGpuClipperQuality(
                                                gpuClipper,
                                                GpuQualityMetric::AspectRatio);
                                            usedResidentQuality = true;
                                        }
                                    }
                                    if (!usedResidentQuality) {
                                        aspectRatio = meshblock::quality::computeAspectRatioGpu(
                                            document.mesh().positions(),
                                            document.mesh().cells());
                                    }
                                    const auto qualityEnd = std::chrono::steady_clock::now();
                                    computeMs = elapsedMs(qualityBegin, qualityEnd);
                                    hasAspectRatio = true;
                                }

                                if (state.activeQualityMetric != QualityMetric::AspectRatio) {
                                    state.qualityThreshold = defaultQualityThreshold(QualityMetric::AspectRatio);
                                }
                                state.activeQualityMetric = QualityMetric::AspectRatio;
                                if (usedResidentQuality) {
                                    applyResidentClipperQuality();
                                } else {
                                    applyQualityValues(aspectRatio.values);
                                }

                                std::ostringstream status;
                                status << "Aspect Ratio " << (computeMs > 0.0 ? "computed" : "cached")
                                       << ": min " << aspectRatio.minValue
                                       << ", mean " << aspectRatio.meanValue
                                       << ", max " << aspectRatio.maxValue;
                                state.operationStatus = status.str();
                            } catch (const std::exception& e) {
                                state.activeQualityMetric = QualityMetric::None;
                                state.operationStatus = std::string("Aspect Ratio failed: ") + e.what();
                                std::cerr << state.operationStatus << '\n';
                            }
                        }
                        ImGui::EndCombo();
                    }
                    if (state.activeQualityMetric != QualityMetric::None && activeQualityRawValues() != nullptr) {
                        bool thresholdEnabled = state.qualityThresholdEnabled;
                        if (ImGui::Checkbox("Quality threshold", &thresholdEnabled)) {
                            try {
                                state.qualityThresholdEnabled = thresholdEnabled;
                                const std::vector<float>* values = activeQualityDisplayValues();
                                if (values != nullptr) {
                                    applyQualityValues(*values);
                                }
                                lastClipKey = ClipCacheKey{false, 999999.0f, glm::vec3(0.0f)};
                            } catch (const std::exception& e) {
                                state.qualityThresholdEnabled = false;
                                qualityThresholdMask.clear();
                                state.operationStatus = std::string("Quality threshold failed: ") + e.what();
                                std::cerr << state.operationStatus << '\n';
                            }
                        }
                        if (state.qualityThresholdEnabled) {
                            ImGui::SameLine();
                            ImGui::SetNextItemWidth(120.0f);
                            if (ImGui::InputFloat("##QualityThresholdValue",
                                                  &state.qualityThreshold,
                                                  0.01f,
                                                  0.1f,
                                                  "%.4f")) {
                                try {
                                    const std::vector<float>* values = activeQualityDisplayValues();
                                    if (values != nullptr) {
                                        applyQualityValues(*values);
                                    }
                                    lastClipKey = ClipCacheKey{false, 999999.0f, glm::vec3(0.0f)};
                                } catch (const std::exception& e) {
                                    state.operationStatus = std::string("Quality threshold failed: ") + e.what();
                                    std::cerr << state.operationStatus << '\n';
                                }
                            }
                        }
                    }
                }
                if (qualityDisabled) {
                    ImGui::EndDisabled();
                }
                if (state.qualityEnabled &&
                    state.activeQualityMetric == QualityMetric::ScaledJacobian &&
                    hasScaledJacobian) {
                    ImGui::Text("Scaled Jacobian min %.4f  mean %.4f  inverted %u  degenerate %u",
                                scaledJacobian.minValue,
                                scaledJacobian.meanValue,
                                scaledJacobian.invertedCount,
                                scaledJacobian.degenerateCount);
                }
                if (state.qualityEnabled &&
                    state.activeQualityMetric == QualityMetric::Skewness &&
                    hasSkewness) {
                    ImGui::Text("Skewness min %.4f  mean %.4f  max %.4f  degenerate %u",
                                skewness.minValue,
                                skewness.meanValue,
                                skewness.maxValue,
                                skewness.degenerateCount);
                }
                if (state.qualityEnabled &&
                    state.activeQualityMetric == QualityMetric::AspectRatio &&
                    hasAspectRatio) {
                    ImGui::Text("Aspect Ratio min %.4f  mean %.4f  max %.4f  degenerate %u",
                                aspectRatio.minValue,
                                aspectRatio.meanValue,
                                aspectRatio.maxValue,
                                aspectRatio.degenerateCount);
                }
                ImGui::Separator();
                ImGui::Text("Status: %s", state.operationStatus.c_str());
                ImGui::Separator();
                ImGui::Checkbox("Surface", &state.showSurface);
                ImGui::SameLine();
                ImGui::Checkbox("Wire", &state.showWireframe);
                if (!hasMesh || operationBusy) {
                    ImGui::BeginDisabled();
                }
                if (ImGui::Checkbox("View clip", &state.enableClip)) {
                    partitionLabels.clear();
                    if (state.enableClip) {
                        state.clipPosition = -1.1f;
                        state.pendingClipPosition = state.clipPosition;
                        if (state.lockClipPlane) {
                            state.lockedClipNormal = makeViewClipNormal(state);
                        }
                    } else {
                        state.lockClipPlane = false;
                    }
                }
                if (state.enableClip) {
                    ImGui::SameLine();
                    if (ImGui::Checkbox("Lock clip plane", &state.lockClipPlane) && state.lockClipPlane) {
                        state.lockedClipNormal = makeViewClipNormal(state);
                    }
                    if (ImGui::SliderFloat("Clip position", &state.clipPosition, -1.1f, 1.1f, "%.3f")) {
                        state.pendingClipPosition = state.clipPosition;
                    }
                    ImGui::SetNextItemWidth(195.0f);
                    ImGui::InputFloat("##ClipValue", &state.pendingClipPosition, 0.001f, 0.01f, "%.3f");
                    ImGui::SameLine();
                    if (ImGui::Button("Apply")) {
                        state.clipPosition = std::clamp(state.pendingClipPosition, -1.1f, 1.1f);
                        state.pendingClipPosition = state.clipPosition;
                    }
                    ImGui::SameLine();
                    ImGui::TextUnformatted("Clip value");
                }
                if (!hasMesh || operationBusy) {
                    state.enableClip = false;
                    state.lockClipPlane = false;
                    ImGui::EndDisabled();
                }
                ImGui::SliderFloat("Line width", &state.lineWidth, 1.0f, 4.0f, "%.1f");
                ImGui::ColorEdit3("Surface color", glm::value_ptr(state.surfaceColor));
                ImGui::ColorEdit3("Wire color", glm::value_ptr(state.wireColor));
                if (!hasMesh || operationBusy) {
                    ImGui::BeginDisabled();
                }
                if (ImGui::Button("Reset")) {
                    const bool hadPartition = !partitionLabels.empty();
                    partitionLabels.clear();
                    resetCameraToBounds(state, renderSource.bounds);
                    resetDisplaySettings(state);
                    state.viewParameters.clear();
                    if ((hadPartition || hasScaledJacobian || hasAspectRatio || hasSkewness) && !renderSource.positions.empty()) {
                        rebuildRenderMesh(renderSource, ClipPlane{}, render, visibleCells);
                        updateGpuMesh(gpu, render);
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("Show view params")) {
                    state.viewParameters = formatViewParameters(state);
                    ImGui::SetClipboardText(state.viewParameters.c_str());
                    state.operationStatus = "View params copied to clipboard";
                    std::cout << "Viewer view parameters\n" << state.viewParameters << '\n';
                }
                if (!hasMesh || operationBusy) {
                    ImGui::EndDisabled();
                }
                if (!state.viewParameters.empty()) {
                    ImGui::TextWrapped("%s", state.viewParameters.c_str());
                }
                ImGui::End();
            }

            const bool hasPreviewMesh = gpu.triangleIndexCount > 0 || gpu.lineIndexCount > 0;
            const bool hasClipSource = !renderSource.positions.empty();
            const ClipPlane currentClip = state.enableClip && hasClipSource
                ? makeActiveClipPlane(state, renderSource.bounds)
                : ClipPlane{};
            const ClipCacheKey currentClipKey = makeClipCacheKey(currentClip);
            const std::vector<float>* activeCellScalars = nullptr;
            uint32_t activeGpuQualityMetric = 0;
            if (state.qualityEnabled) {
                if (state.activeQualityMetric == QualityMetric::ScaledJacobian && hasScaledJacobian) {
                    activeCellScalars = &scaledJacobian.values;
                    activeGpuQualityMetric = static_cast<uint32_t>(GpuQualityMetric::ScaledJacobian);
                } else if (state.activeQualityMetric == QualityMetric::AspectRatio && hasAspectRatio) {
                    activeCellScalars = &aspectRatio.values;
                    activeGpuQualityMetric = static_cast<uint32_t>(GpuQualityMetric::AspectRatio);
                } else if (state.activeQualityMetric == QualityMetric::Skewness && hasSkewness) {
                    activeCellScalars = &skewness.values;
                    activeGpuQualityMetric = static_cast<uint32_t>(GpuQualityMetric::Skewness);
                }
            }
            const std::vector<uint8_t>* activeCellMask = refreshQualityThresholdMask();
            if (clipCacheChanged(lastClipKey, currentClipKey)) {
                try {
                    if (currentClip.enabled) {
                        if (activeCellMask != nullptr) {
                            ensureThresholdClipSource();
                            rebuildRenderMesh(
                                clipSource,
                                currentClip,
                                render,
                                visibleCells,
                                activeCellScalars,
                                activeCellMask);
                            updateGpuMesh(gpu, render);
                        } else if (shouldUseLargeClipPath(document.mesh())) {
                            if (gpuClipperAvailable) {
                                destroyGpuClipper(gpuClipper);
                                gpuClipperAvailable = false;
                            }
                            clipSource = {};
                            rebuildLargeClipRenderMesh(
                                renderSource,
                                document.mesh().positions(),
                                document.mesh().cells(),
                                currentClip,
                                render,
                                activeCellScalars);
                            updateGpuMesh(gpu, render);
                        } else {
                            ensureClipResources(document.mesh(), clipSource, gpuClipper, gpuClipperAvailable);
                            if (gpuClipperAvailable) {
                                const bool useResidentQuality =
                                    activeGpuQualityMetric != 0 &&
                                    gpuClipper.residentQualityMetric == activeGpuQualityMetric &&
                                    gpuClipper.qualityCellCount == gpuClipper.cellCount;
                                if (useResidentQuality) {
                                    updateGpuMeshWithClipComputeResidentQuality(
                                        gpuClipper,
                                        gpu,
                                        render,
                                        currentClip);
                                } else {
                                    updateGpuMeshWithClipCompute(gpuClipper, gpu, render, currentClip, activeCellScalars);
                                }
                            } else {
                                rebuildRenderMesh(clipSource, currentClip, render, visibleCells, activeCellScalars);
                                updateGpuMesh(gpu, render);
                            }
                        }
                    } else {
                        if (activeCellMask != nullptr) {
                            ensureThresholdClipSource();
                            rebuildRenderMesh(
                                clipSource,
                                currentClip,
                                render,
                                visibleCells,
                                activeCellScalars,
                                activeCellMask);
                        } else {
                            rebuildRenderMesh(renderSource, currentClip, render, visibleCells, activeCellScalars);
                        }
                        updateGpuMesh(gpu, render);
                    }
                    lastClipKey = currentClipKey;
                } catch (const std::exception& e) {
                    state.enableClip = false;
                    state.lockClipPlane = false;
                    lastClipKey = makeClipCacheKey(ClipPlane{});
                    state.operationStatus = std::string("Clip setup failed: ") + e.what();
                    std::cerr << state.operationStatus << '\n';
                }
            }

            const glm::vec3 eye = state.camera.position();
            const glm::mat4 view = glm::lookAt(eye, state.camera.target, glm::vec3(0.0f, 1.0f, 0.0f));
            const glm::mat4 proj = glm::perspective(glm::radians(45.0f),
                                                    static_cast<float>(width) / static_cast<float>(height),
                                                    0.001f,
                                                    std::max(1000.0f, state.camera.distance * 20.0f));
            const glm::vec3 modelCenter = hasPreviewMesh
                ? 0.5f * (render.bounds.min + render.bounds.max)
                : glm::vec3(0.0f);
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

            if (state.showSurface && gpu.triangleIndexCount > 0) {
                const glm::vec3 surfaceTint =
                    ( !partitionLabels.empty() || (state.qualityEnabled && state.activeQualityMetric != QualityMetric::None))
                        ? glm::vec3(1.0f)
                        : state.surfaceColor;
                glUniform3fv(glGetUniformLocation(program, "uColor"), 1, glm::value_ptr(surfaceTint));
                glUniform1i(glGetUniformLocation(program, "uUseLighting"), 1);
                glVertexArrayElementBuffer(gpu.vao, gpu.triangleEbo);
                glEnable(GL_POLYGON_OFFSET_FILL);
                glPolygonOffset(1.0f, 1.0f);
                glDrawElements(GL_TRIANGLES, gpu.triangleIndexCount, GL_UNSIGNED_INT, nullptr);
                glDisable(GL_POLYGON_OFFSET_FILL);
            }

            if (state.showWireframe && gpu.lineIndexCount > 0) {
                glUniform3fv(glGetUniformLocation(program, "uColor"), 1, glm::value_ptr(state.wireColor));
                glUniform1i(glGetUniformLocation(program, "uUseLighting"), 0);
                glLineWidth(state.lineWidth);
                glDepthFunc(GL_LEQUAL);
                glVertexArrayElementBuffer(gpu.vao, gpu.lineEbo);
                glDrawElements(GL_LINES, gpu.lineIndexCount, GL_UNSIGNED_INT, nullptr);
                glDepthFunc(GL_LESS);
            }

            drawQualityLegend(state.qualityEnabled ? state.activeQualityMetric : QualityMetric::None, width, height);
            drawAxisOverlay(view, state.modelRotation, width, height);

            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            glfwSwapBuffers(window);
        }

        if (clipWarmupInProgress) {
            try {
                clipWarmupJob.get();
            } catch (const std::exception& e) {
                std::cerr << "Clip cache warmup ended during shutdown: " << e.what() << '\n';
            }
            clipWarmupInProgress = false;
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
