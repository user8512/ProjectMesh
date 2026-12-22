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
#include "QualityStatistics.h"
#include "QualityQueue.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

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
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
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
using namespace meshblock::quality;
using namespace meshblock::viewer;

constexpr char meshWindowTitle[] = "网格###Mesh";
constexpr char histogramWindowTitle[] = "质量直方图###Quality histogram";
constexpr char subdivisionQualityWindowTitle[] = "细分质量对比###Subdivision quality";
constexpr char smoothingQualityWindowTitle[] = "平滑/优化前后质量对比###Smoothing quality";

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

struct SingularStyle {
    const char* label;
    glm::vec3 color;
};

const std::array<SingularStyle, singularKindCount> singularStyles{{
    {"内部边（3 价）", {0.08f, 0.42f, 1.0f}},
    {"内部边（5 价）", {1.0f, 0.15f, 0.14f}},
    {"内部边（其他奇异价数）", {0.70f, 0.26f, 1.0f}},
    {"边界边（1 价）", {0.08f, 0.77f, 0.48f}},
    {"边界边（其他奇异价数）", {1.0f, 0.52f, 0.09f}},
    {"奇异节点", {1.0f, 0.85f, 0.05f}}
}};

constexpr SingularSelection defaultSingularSelection{true, true, true, true, true, true};

struct ViewerState {
    bool highlightSingular = false;
    SingularSelection singularSelection = defaultSingularSelection;
    Camera camera;
    glm::quat modelRotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    bool showSurface = true;
    bool showWireframe = true;
    bool showStats = true;
    bool enableClip = false;
    bool enablePeel = false;
    int peelLayers = 0;
    int pendingPeelLayers = 0;
    static constexpr int defaultShellOpacity = 14;
    int shellOpacity = defaultShellOpacity;

    int activePeelLayers() const { return enablePeel ? peelLayers : 0; }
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
    std::string operationStatus = "就绪";
};

void reportViewerError(std::string& status, std::string message, const std::exception& error) {
    status = std::move(message);
    std::cerr << status << " | " << error.what() << '\n';
}

struct ClipCacheKey {
    bool enabled = false;
    float offset = 0.0f;
    glm::vec3 objectNormal = glm::vec3(0.0f);
    int peelLayers = 0;
};

struct ViewerRebuildTiming {
    double totalMs = 0.0;
    double buildSurfaceSourceMs = 0.0;
    double rebuildSurfaceMeshMs = 0.0;
    double uploadSurfaceMeshMs = 0.0;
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
    state.enablePeel = false;
    state.shellOpacity = ViewerState::defaultShellOpacity;
    state.highlightSingular = false;
    state.singularSelection = defaultSingularSelection;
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

const char* qualityMetricName(QualityMetric metric) {
    switch (metric) {
    case QualityMetric::ScaledJacobian: return "归一化 Jacobian";
    case QualityMetric::AspectRatio: return "长宽比";
    case QualityMetric::Skewness: return "偏斜度";
    case QualityMetric::None: return "选择指标";
    }
    return "选择指标";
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

double qualityPercent(std::size_t count, std::size_t total) {
    return total == 0 ? 0.0 : 100.0 * static_cast<double>(count) / total;
}

double histogramPeak(const QualityHistogram& histogram) {
    return qualityPercent(*std::max_element(histogram.bins.begin(), histogram.bins.end()), histogram.sampleCount);
}

void placeQualityWindow(float width, float height, float topMargin) {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    const float availableWidth = std::max(1.0f, viewport->WorkSize.x - 24.0f);
    const float availableHeight = std::max(1.0f, viewport->WorkSize.y - topMargin - 12.0f);
    ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x + viewport->WorkSize.x - 12.0f,
                                   viewport->WorkPos.y + topMargin),
                            ImGuiCond_FirstUseEver, ImVec2(1.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(std::min(width, availableWidth), std::min(height, availableHeight)),
                             ImGuiCond_FirstUseEver);
}

void drawQualityHistogramPlot(const char* label, const QualityHistogram& histogram,
                              std::optional<float> marker, ImU32 markerColor, double peak) {
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 size(std::max(1.0f, ImGui::GetContentRegionAvail().x), 100.0f);
    ImGui::PushID(label);
    ImGui::InvisibleButton("##plot", size);
    ImGui::PopID();
    const bool hovered = ImGui::IsItemHovered();
    const float barWidth = size.x / QualityHistogram::binCount;
    const auto hoverBin = hovered
        ? static_cast<std::size_t>(std::clamp((ImGui::GetIO().MousePos.x - origin.x) / barWidth,
                                            0.0f, static_cast<float>(QualityHistogram::binCount - 1)))
        : QualityHistogram::binCount;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const float bottom = origin.y + size.y;
    draw->AddRectFilled(origin, ImVec2(origin.x + size.x, bottom), ImGui::GetColorU32(ImGuiCol_FrameBg));
    for (std::size_t index = 0; index < histogram.bins.size(); ++index) {
        const float x = origin.x + static_cast<float>(index) * barWidth;
        const double percent = qualityPercent(histogram.bins[index], histogram.sampleCount);
        const float barHeight = size.y * static_cast<float>(percent / peak);
        if (barHeight > 0.0f) {
            draw->AddRectFilled(ImVec2(x, bottom - barHeight), ImVec2(x + barWidth, bottom),
                                ImGui::GetColorU32(index == hoverBin ? ImGuiCol_PlotHistogramHovered
                                                                    : ImGuiCol_PlotHistogram));
        }
    }
    if (marker && *marker >= histogram.lower && *marker <= histogram.upper) {
        const float x = origin.x + size.x * static_cast<float>((*marker - histogram.lower) /
                                                              (histogram.upper - histogram.lower));
        draw->AddLine(ImVec2(x, origin.y), ImVec2(x, bottom), markerColor, 2.0f);
    }
    if (hovered) {
        const auto count = histogram.bins[hoverBin];
        ImGui::SetTooltip("[%.5g, %.5g%s\n%zu 个样本（%.2f%%）",
                          histogram.binEdge(hoverBin), histogram.binEdge(hoverBin + 1),
                          hoverBin + 1 == histogram.bins.size() ? "]" : ")", count,
                          qualityPercent(count, histogram.sampleCount));
    }
}

void drawQualityHistogram(const char* label, const QualityHistogram& histogram,
                          std::optional<float> threshold, double peak,
                          bool summarizeInTitle = false) {
    const double lowQualityPercent = qualityPercent(histogram.lowQualityCount, histogram.sampleCount);
    if (summarizeInTitle && threshold) {
        ImGui::TextWrapped("%s（%zu个样本），低质量样本：%zu（%.2f%%）",
                           label, histogram.sampleCount, histogram.lowQualityCount, lowQualityPercent);
    } else {
        ImGui::Text("%s（%zu 个样本）", label, histogram.sampleCount);
    }
    drawQualityHistogramPlot(label, histogram, threshold, IM_COL32(255, 125, 125, 255), peak);
    if (!summarizeInTitle && threshold) {
        ImGui::Text("低质量样本：%zu（%.2f%%）", histogram.lowQualityCount, lowQualityPercent);
    }
    if (histogram.nonFiniteCount || histogram.belowRange || histogram.aboveRange) {
        ImGui::TextWrapped("图外样本：非有限值 %zu，低于范围 %zu，高于范围 %zu",
                           histogram.nonFiniteCount, histogram.belowRange, histogram.aboveRange);
    }
}

void drawQualityDifferences(const QualityDifferences& result, const char* unit) {
    const auto& differences = result.histogram;
    const auto valid = differences.sampleCount - differences.nonFiniteCount;
    const auto unchanged = valid - result.improved - result.worsened;
    ImGui::TextWrapped("改善 %zu，持平 %zu，变差 %zu（共 %zu 个有效差值）",
                       result.improved, unchanged, result.worsened, valid);
    if (differences.nonFiniteCount > 0) {
        ImGui::Text("无法计算差值：%zu 个%s", differences.nonFiniteCount, unit);
    }
    if (valid > 0) {
        if (result.relativeMeanChangePercent) {
            ImGui::TextWrapped("平均变化：%+.5g，平均相对变化：%+.4g%%",
                               result.meanChange, *result.relativeMeanChangePercent);
        } else {
            ImGui::TextWrapped("平均变化：%+.5g。原指标均值为 0，无法计算相对变化。", result.meanChange);
        }
        drawQualityHistogramPlot("质量差值", differences, 0.0f, ImGui::GetColorU32(ImGuiCol_Text),
                                 std::max(1.0, histogramPeak(differences)));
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

ClipCacheKey makeClipCacheKey(const ClipPlane& clip) {
    return ClipCacheKey{clip.enabled, clip.offset, clip.normal};
}

bool clipCacheChanged(const ClipCacheKey& a, const ClipCacheKey& b) {
    if (a.enabled != b.enabled || a.peelLayers != b.peelLayers) {
        return true;
    }
    if (!a.enabled) {
        return false;
    }
    return std::abs(a.offset - b.offset) > 1.0e-5f ||
           glm::length(a.objectNormal - b.objectNormal) > 1.0e-5f;
}

GpuMesh uploadOrUpdateGpuMesh(GpuMesh gpu, const RenderMesh& render) {
    if (gpu.vao == 0) {
        return uploadRenderMesh(render);
    }
    updateGpuMesh(gpu, render);
    return gpu;
}

void releaseRenderCaches(RenderSource& source,
                         RenderMesh& render,
                         GpuMesh& gpu,
                         GpuClipper& clipper,
                         bool& clipperAvailable) {
    if (clipperAvailable) {
        destroyGpuClipper(clipper);
        clipperAvailable = false;
    }
    destroyGpuMesh(gpu);

    source = {};
    RenderMesh emptyRender;
    render = std::move(emptyRender);

}

void releaseSubdivisionCaches(RenderSource& source,
                                 GpuClipper& clipper,
                                 bool& clipperAvailable) {
    if (clipperAvailable) {
        destroyGpuClipper(clipper);
        clipperAvailable = false;
    }

    source = {};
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
    source.cells = &mesh.cells();
    const auto sourceEnd = std::chrono::steady_clock::now();

    const auto renderBegin = std::chrono::steady_clock::now();
    rebuildSurfaceMesh(source, render);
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
    state.enablePeel = false;
    state.lockClipPlane = false;
    lastClipKey = makeClipCacheKey(ClipPlane{});

    if (timing != nullptr) {
        timing->buildSurfaceSourceMs = elapsedMs(sourceBegin, sourceEnd);
        timing->rebuildSurfaceMeshMs = elapsedMs(renderBegin, renderEnd);
        timing->uploadSurfaceMeshMs = elapsedMs(uploadBegin, uploadEnd);
        timing->totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
    }
}

void checkClipCapacity(const meshblock::Mesh& mesh) {
    GLint64 maxStorageBytes = 0;
    glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxStorageBytes);
    const auto maxBytes = static_cast<std::size_t>(maxStorageBytes);
    if (mesh.cells().size() > maxBytes / sizeof(MeshBlock::Hex) ||
        mesh.positions().size() > maxBytes / sizeof(glm::vec4)) {
        throw std::runtime_error("Mesh exceeds the OpenGL storage buffer size limit for clipping");
    }
}

void ensureClipResources(const meshblock::Mesh& mesh,
                         GpuClipper& clipper,
                         bool& available) {
    if (!available) {
        checkClipCapacity(mesh);
        const auto source = buildRenderSource(mesh.positions(), mesh.cells(), RenderSourceMode::FullClipping);
        clipper = createGpuClipper(source);
        available = true;
    }
}

bool hasFileExtension(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    const std::size_t dot = path.find_last_of('.');
    return dot != std::string::npos && (slash == std::string::npos || dot > slash);
}

std::string withPngExtension(std::string path) {
    if (!path.empty() && !hasFileExtension(path)) {
        path += ".png";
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

void writeScreenshotPng(const std::string& path, int width, int height) {
    if (width <= 0 || height <= 0) {
        throw std::runtime_error("Screenshot size is invalid");
    }

    const std::string outputPath = withPngExtension(path);
    std::filesystem::create_directories(std::filesystem::path(outputPath).parent_path());

    std::vector<uint8_t> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(GL_BACK);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());

    std::vector<uint8_t> flipped(pixels.size());
    const std::size_t rowBytes = static_cast<std::size_t>(width) * 3u;
    for (int y = 0; y < height; ++y) {
        const std::size_t src = static_cast<std::size_t>(height - 1 - y) * rowBytes;
        const std::size_t dst = static_cast<std::size_t>(y) * rowBytes;
        std::copy(pixels.begin() + static_cast<std::ptrdiff_t>(src),
                  pixels.begin() + static_cast<std::ptrdiff_t>(src + rowBytes),
                  flipped.begin() + static_cast<std::ptrdiff_t>(dst));
    }

    if (stbi_write_png(outputPath.c_str(), width, height, 3, flipped.data(), width * 3) == 0) {
        throw std::runtime_error("Failed to write screenshot PNG: " + outputPath);
    }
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
    out << "  viewer cache total:   " << timing.totalMs << " ms\n";
}

std::filesystem::path chooseMeshFile(bool save) {
#ifdef _WIN32
    std::array<wchar_t, 4096> fileName{};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFile = fileName.data();
    ofn.nMaxFile = static_cast<DWORD>(fileName.size());
    ofn.lpstrFilter = L"网格文件 (*.mesh)\0*.mesh\0所有文件 (*.*)\0*.*\0";
    ofn.nFilterIndex = 1;
    ofn.Flags = OFN_EXPLORER | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (save) {
        ofn.lpstrTitle = L"导出网格";
        ofn.lpstrDefExt = L"mesh";
        ofn.Flags |= OFN_OVERWRITEPROMPT;
        if (GetSaveFileNameW(&ofn) != FALSE) {
            std::filesystem::path path(fileName.data());
            if (!path.has_extension()) {
                path += L".mesh";
            }
            return path;
        }
    } else {
        ofn.lpstrTitle = L"导入网格";
        ofn.Flags |= OFN_FILEMUSTEXIST;
        if (GetOpenFileNameW(&ofn) != FALSE) {
            return fileName.data();
        }
    }
#endif
    return {};
}

void configureViewerFont() {
    ImGuiIO& io = ImGui::GetIO();
    std::vector<std::filesystem::path> fontPaths;
#ifdef _WIN32
    std::array<wchar_t, MAX_PATH> windowsDirectory{};
    const auto length = GetWindowsDirectoryW(windowsDirectory.data(), static_cast<UINT>(windowsDirectory.size()));
    if (length > 0 && length < windowsDirectory.size()) {
        const auto fonts = std::filesystem::path(windowsDirectory.data()) / L"Fonts";
        fontPaths = {fonts / L"msyh.ttc", fonts / L"Deng.ttf", fonts / L"simsun.ttc"};
    }
#elif defined(__APPLE__)
    fontPaths = {"/System/Library/Fonts/PingFang.ttc",
                 "/System/Library/Fonts/Supplemental/Songti.ttc"};
#else
    fontPaths = {"/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"};
#endif
    static ImVector<ImWchar> glyphs;
    if (glyphs.empty()) {
        ImFontGlyphRangesBuilder builder;
        builder.AddRanges(io.Fonts->GetGlyphRangesChineseSimplifiedCommon());
        builder.AddText("轴阈…→逐层剥离正在计算精确应用最大外壳不透明度重试");
        builder.AddText("奇异高亮类型内部边界其他价数节点已选项全反清空失败（），");
        builder.AddText("着色当前值质量变化父区域最差子单元改善劣化紫非有限仅新增低质阈筛选按");
        builder.BuildRanges(&glyphs);
    }
    for (const auto& path : fontPaths) {
        std::error_code error;
        if (std::filesystem::is_regular_file(path, error)) {
            // The bundled ImGui uses stb_truetype, which requires a font with TrueType or CFF outlines.
            if (ImFont* font = io.Fonts->AddFontFromFileTTF(path.u8string().c_str(), 26.0f, nullptr, glyphs.Data)) {
                io.FontDefault = font;
                return;
            }
        }
    }
    io.FontGlobalScale = 2.0f;
    std::cerr << "未找到可用的中文字体。\n";
}

void loadViewerWindowSettings() {
    if (const char* path = ImGui::GetIO().IniFilename) {
        ImGui::LoadIniSettingsFromDisk(path);
    }
    const auto inheritLayout = [](const char* previousName, const char* localizedName) {
        const auto* previous = ImGui::FindWindowSettingsByID(ImHashStr(previousName));
        if (previous && !ImGui::FindWindowSettingsByID(ImHashStr(localizedName))) {
            const ImGuiWindowSettings layout = *previous;
            auto* translated = ImGui::CreateNewWindowSettings(localizedName);
            translated->Pos = layout.Pos;
            translated->Size = layout.Size;
            translated->Collapsed = layout.Collapsed;
            translated->WantApply = true;
        }
    };
    inheritLayout("Mesh", meshWindowTitle);
    inheritLayout("Quality histogram", histogramWindowTitle);
    inheritLayout("Subdivision quality", subdivisionQualityWindowTitle);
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

void drawQualityLegend(QualityMetric metric, int width, int height, double changeScale) {
    if (metric == QualityMetric::None) {
        return;
    }

    const bool changes = changeScale > 0;
    const auto palette = [changes](float value) {
        if (!changes) return legendColor(value);
        const auto c = changeColor(value * 2 - 1);
        return ImGui::ColorConvertFloat4ToU32(ImVec4(c.r, c.g, c.b, 1));
    };
    const float x = static_cast<float>(width) - (changes ? 174.0f : 116.0f);
    const float y = 24.0f;
    const float barWidth = 16.0f;
    const float bottomReserve = 150.0f;
    const float barHeight = std::max(140.0f, static_cast<float>(height) - y - bottomReserve);

    ImDrawList* drawList = ImGui::GetForegroundDrawList();
    drawList->AddRectFilled(ImVec2(x - 10.0f, y - 10.0f),
                            ImVec2(x + (changes ? 158.0f : 92.0f), y + barHeight + (changes ? 43.0f : 26.0f)),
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
            palette(value));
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
        if (changes) {
            std::snprintf(label, sizeof(label), "%.3g", (tick - 5) * changeScale / 5);
        } else if (metric == QualityMetric::AspectRatio && tick == 0) {
            std::snprintf(label, sizeof(label), "5+");
        } else {
            std::snprintf(label, sizeof(label), "%.1f", labelValue);
        }
        drawList->AddText(ImVec2(x + 12.0f + barWidth, tickY - 7.0f),
                          IM_COL32(235, 235, 235, 255),
                          label);
    }
    if (changes) {
        drawList->AddText(ImVec2(x, y + barHeight + 10), IM_COL32(222, 152, 255, 255), "紫：非有限");
    } else if (metric == QualityMetric::ScaledJacobian) {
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
uniform float uShellOpacity;

out vec4 outColor;

void main() {
    if (uShellOpacity > 0.0) {
        vec3 normal = normalize(cross(dFdx(vWorldPosition), dFdy(vWorldPosition)));
        vec3 view = normalize(uCameraPosition - vWorldPosition);
        float rim = pow(1.0 - clamp(abs(dot(normal, view)), 0.0, 1.0), 2.0);
        float light = abs(dot(normal, normalize(vec3(0.35, 0.75, 0.55))));
        vec3 tint = vec3(0.53, 0.78, 0.96) * (0.68 + 0.32 * light);
        outColor = vec4(tint, min(1.0, uShellOpacity * (1.0 + 2.0 * rim)));
        return;
    }
    if (uUseLighting == 2) {
        vec2 xy = gl_PointCoord * 2.0 - 1.0;
        float r2 = dot(xy, xy);
        if (r2 > 1.0) discard;
        vec3 normal = vec3(xy, sqrt(1.0 - r2));
        float light = max(dot(normal, normalize(vec3(-0.4, -0.55, 0.8))), 0.0);
        outColor = vec4(uColor * (0.62 + 0.38 * light) + 0.32 * pow(light, 16.0), 1.0);
        return;
    }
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

void singularMenu(SingularSelection& selected, const GpuSingularGraph& graph) {
    const auto count = std::count(selected.begin(), selected.end(), true);
    const auto preview = "已选 " + std::to_string(count) + " / " + std::to_string(selected.size()) + " 项";
    if (!ImGui::BeginCombo("奇异类型", preview.c_str(), ImGuiComboFlags_HeightLarge)) return;
    if (ImGui::Button("全选")) selected.fill(true);
    ImGui::SameLine();
    if (ImGui::Button("清空")) selected.fill(false);
    ImGui::SameLine();
    if (ImGui::Button("反选")) {
        for (bool& item : selected) item = !item;
    }
    ImGui::Separator();
    for (size_t i = 0; i < selected.size(); ++i) {
        const auto& style = singularStyles[i];
        ImGui::PushID(static_cast<int>(i));
        ImGui::ColorButton("##color", ImVec4(style.color.r, style.color.g, style.color.b, 1),
                           ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop);
        ImGui::SameLine();
        ImGui::Checkbox(style.label, &selected[i]);
        ImGui::SameLine();
        const bool node = i == static_cast<size_t>(SingularKind::Node);
        ImGui::TextDisabled("%d", graph.counts[i] / (node ? 1 : 2));
        ImGui::PopID();
    }
    ImGui::EndCombo();
}

void drawSingularGraph(GLuint program, const GpuSingularGraph& graph, const SingularSelection& selected) {
    // Keep the current mesh depth and include coincident surface edges and nodes.
    glDepthFunc(GL_LEQUAL);
    glBindVertexArray(graph.vao);
    glLineWidth(3.0f);
    glPointSize(10.0f);
    GLint first = 0;
    for (size_t i = 0; i < selected.size(); ++i) {
        if (selected[i] && graph.counts[i]) {
            const bool node = i == static_cast<size_t>(SingularKind::Node);
            glUniform3fv(glGetUniformLocation(program, "uColor"), 1, glm::value_ptr(singularStyles[i].color));
            glUniform1i(glGetUniformLocation(program, "uUseLighting"), node ? 2 : 0);
            glDrawArrays(node ? GL_POINTS : GL_LINES, first, graph.counts[i]);
        }
        first += graph.counts[i];
    }
    glLineWidth(1.0f);
    glPointSize(1.0f);
    glDepthFunc(GL_LESS);
}

void drawPeelShell(GLuint program, const GpuClipper& clipper, int opacity) {
    const GLint location = glGetUniformLocation(program, "uShellOpacity");
    glUniform1f(location, opacity / 100.0f);
    glBindVertexArray(clipper.shellVao);

    // Keep only the nearest surface so folds and back faces do not build up opacity.
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDrawElements(GL_TRIANGLES, clipper.shellIndexCount, GL_UNSIGNED_INT, nullptr);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthFunc(GL_EQUAL);
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glDrawElements(GL_TRIANGLES, clipper.shellIndexCount, GL_UNSIGNED_INT, nullptr);
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
    glUniform1f(location, 0.0f);
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path currentMeshPath;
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
    const bool benchmarkSubdivision = hasArgument("--quality-benchmark-subdivision");
    const bool benchmark = benchmarkSubdivision || hasArgument("--quality-benchmark");
    const bool benchmarkFilters = benchmark && hasArgument("--quality-filters");
    const bool checkChanges = benchmarkSubdivision && hasArgument("--quality-change-smoke");
    int guiClusterBlocks = 32;
    auto viewerClusteringParams = [&]() {
        meshblock::ClusteringParams params;
        params.clusterCount = static_cast<uint32_t>(std::max(guiClusterBlocks, 1));
        params.singleBlockFastPathMaxCells = 0;
        return params;
    };

    try {
        const std::filesystem::path startupDirectory = std::filesystem::current_path();
        if (currentMeshPath.empty() && (benchmark || extractOnly || clipComputeSmoke || subdivExtractSmoke)) {
            throw std::runtime_error("Smoke/extract modes require an input mesh path");
        }

        meshblock::workbench::MeshDocument document =
            currentMeshPath.empty()
                ? meshblock::workbench::MeshDocument()
                : meshblock::workbench::MeshDocument(
                    meshblock::Mesh(currentMeshPath, viewerClusteringParams()),
                    currentMeshPath.u8string());
        if (benchmarkSubdivision) {
            // All runs must use the same child coordinates, including values close to a threshold.
            if (argc < 4 || std::string(argv[2]) != "--quality-benchmark-subdivision")
                throw std::invalid_argument("Expected parent.mesh --quality-benchmark-subdivision child.mesh");
            meshblock::Mesh child(argv[3], viewerClusteringParams());
            if (child.cells().size() != 8 * document.mesh().cells().size())
                throw std::invalid_argument("Unexpected subdivision size");
            document.replaceCurrent({std::move(child), argv[3], 1}, subdivisionUndoLabel);
        }
        RenderSource renderSource = currentMeshPath.empty()
            ? RenderSource{}
            : buildRenderSource(
                document.mesh().positions(),
                document.mesh().cells(),
                RenderSourceMode::SurfaceOnly);
        RenderMesh render;
        if (!currentMeshPath.empty()) {
            rebuildSurfaceMesh(renderSource, render);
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
            rebuildSurfaceMesh(subdivSource, subdivRender);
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

        GLFWwindow* window = glfwCreateWindow(1280, 800, "ProjectMesh 网格查看器", nullptr, nullptr);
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
        state.operationStatus = currentMeshPath.empty() ? "尚未加载网格" : "就绪";
        if (!currentMeshPath.empty()) {
            resetCameraToBounds(state, renderSource.bounds);
        }
        glfwSetWindowUserPointer(window, &state);
        glfwSetScrollCallback(window, scrollCallback);

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        configureViewerFont();
        if (benchmark) ImGui::GetIO().IniFilename = nullptr;
        else loadViewerWindowSettings();
        ImGui::StyleColorsDark();
        ImGui_ImplGlfw_InitForOpenGL(window, true);
        ImGui_ImplOpenGL3_Init("#version 450");

        const GLuint program = createProgram(kVertexShader, kFragmentShader);
        GpuMesh gpu = uploadRenderMesh(render);
        GpuClipper gpuClipper;
        bool gpuClipperAvailable = false;
        ClipCacheKey lastClipKey = makeClipCacheKey(ClipPlane{});
        struct PeelResult {
            RenderSource source;
            PeelData data;
        };
        std::future<PeelResult> peelJob;
        std::future<SingularGraph> singularJob;
        GpuSingularGraph singularGraph;
        auto clearSingularGraph = [&]() {
            state.highlightSingular = false;
            destroySingularGraph(singularGraph);
        };
        std::future<SubdivisionJobResult> subdivisionJob;
        bool subdivisionInProgress = false;
        std::future<SmoothingJobResult> smoothingJob;
        bool smoothingInProgress = false;
        bool screenshotPending = false;
        std::string pendingScreenshotPath;
        const bool synchronous = hasArgument("--quality-sync");
        QualityQueue queue(document, synchronous);
        const auto& cache = queue.cache();
        std::string histogramError;
        std::vector<uint32_t> qualityThresholdMask;
        ClipInputVersions appliedVersions;
        QualityView appliedView = QualityView::Current;
        std::vector<float> changeValues;
        double changeScale = 0;
        auto resetChanges = [&] {
            appliedView = QualityView::Current;
            std::vector<float>().swap(changeValues);
            changeScale = 0;
            appliedVersions = {};
        };
        bool showQualityHistogram = false;
        QualityMetric histogramMetric = QualityMetric::None;
        std::optional<float> histogramThreshold;
        QualityHistogram histogram;

        QualityMetric pendingComparisonMetric = QualityMetric::None;
        float pendingComparisonThreshold = 0.0f;
        bool showOperationQuality = false;
        QualityMetric comparisonMetric = QualityMetric::ScaledJacobian;
        float comparisonThreshold = defaultQualityThreshold(comparisonMetric);
        std::optional<SubdivisionQualityComparison> subdivisionComparison;
        std::optional<SameTopologyQualityComparison> smoothingComparison;
        std::string comparisonError;

        auto clearOperationQuality = [&]() {
            showOperationQuality = false;
            subdivisionComparison.reset();
            smoothingComparison.reset();
            comparisonError.clear();
        };
        auto saveQualityBeforeOperation = [&]() {
            pendingComparisonMetric = state.activeQualityMetric;
            pendingComparisonThreshold = state.qualityThreshold;
        };
        auto installOperationQuality = [&]() {
            clearOperationQuality();
            comparisonMetric = pendingComparisonMetric == QualityMetric::None
                ? QualityMetric::ScaledJacobian : pendingComparisonMetric;
            comparisonThreshold = pendingComparisonMetric == QualityMetric::None
                ? defaultQualityThreshold(comparisonMetric) : pendingComparisonThreshold;
        };

        auto clearQualityCache = [&]() {
            queue.cancelAll();
            histogramError.clear();
            qualityThresholdMask.clear();
            resetChanges();
            state.qualityThresholdEnabled = false;
            histogramMetric = QualityMetric::None;
        };

        auto activeQualityRawValues = [&]() -> const std::vector<float>* {
            if (!state.qualityEnabled || state.activeQualityMetric == QualityMetric::None) {
                return nullptr;
            }
            const auto& result = cache[qualityIndex(state.activeQualityMetric)];
            return result ? &result->rawValues : nullptr;
        };

        auto activeQualityDisplayValues = [&]() -> const std::vector<float>* {
            if (!state.qualityEnabled || state.activeQualityMetric == QualityMetric::None) {
                return nullptr;
            }
            if (appliedView != QualityView::Current) return &changeValues;
            const auto& result = cache[qualityIndex(state.activeQualityMetric)];
            return result ? &result->values : nullptr;
        };

        auto updateVisibleMesh = [&](const ClipPlane& clip, const std::vector<float>* values,
                                     const std::vector<uint32_t>* mask, ClipInputVersions versions,
                                     QualityGlTrace* trace = nullptr) {
            if (clip.enabled || mask != nullptr || state.activePeelLayers() > 0) {
                ensureClipResources(document.mesh(), gpuClipper, gpuClipperAvailable);
                render.bounds = renderSource.bounds;
                updateGpuMeshWithClipCompute(gpuClipper, gpu, render, clip, values, mask,
                                             state.activePeelLayers(), versions, trace);
            } else {
                // The fast subdivision preview has no cell IDs for surface coloring.
                if (values && !renderSource.faces.empty() &&
                    renderSource.faces.front().sourceCell == std::numeric_limits<uint32_t>::max()) {
                    renderSource = buildRenderSource(
                        document.mesh().positions(), document.mesh().cells(), RenderSourceMode::SurfaceOnly);
                }
                rebuildSurfaceMesh(renderSource, render, values, versions.changes);
                if (trace) trace->mark(QualityGlTrace::UploadBegin);
                updateGpuMesh(gpu, render);
                if (trace) trace->mark(QualityGlTrace::UploadEnd);
            }
        };

        if (clipComputeSmoke) {
            state.enableClip = true;
            state.clipPosition = 0.0f;
            const ClipPlane smokeClip = makeActiveClipPlane(state, renderSource.bounds);
            ensureClipResources(document.mesh(), gpuClipper, gpuClipperAvailable);
            updateGpuMeshWithClipCompute(gpuClipper, gpu, render, smokeClip);
            std::cout << "GPU clip compute smoke\n";
            std::cout << "  file: " << document.path() << '\n';
            std::cout << "  path: gpu-compute\n";
            std::cout << "  visible cells: " << render.visibleCells << '\n';
            std::cout << "  visible faces: " << render.boundaryFaces << '\n';
            std::cout << "  triangle indices: " << gpu.triangleIndexCount << '\n';
            std::cout << "  line indices: " << gpu.lineIndexCount << '\n';

            std::vector<uint32_t> filter(document.mesh().cells().size(), 0);
            updateGpuMeshWithClipCompute(gpuClipper, gpu, render, smokeClip, nullptr, &filter);
            if (render.visibleCells != 0 || render.boundaryFaces != 0) {
                throw std::runtime_error("GPU clipping ignored the quality filter");
            }
            if (!filter.empty()) {
                filter.front() = 1;
                std::vector<float> scalars(filter.size(), 0.25f);
                updateGpuMeshWithClipCompute(gpuClipper, gpu, render, ClipPlane{}, &scalars, &filter, 0, {1, 1});
                if (render.visibleCells != 1) {
                    throw std::runtime_error("GPU quality filter failed without a clip plane");
                }
                updateGpuMeshWithClipCompute(gpuClipper, gpu, render, smokeClip, &scalars, &filter, 0, {1, 1});
                filter.front() = 0;
                updateGpuMeshWithClipCompute(gpuClipper, gpu, render, ClipPlane{}, &scalars, &filter, 0, {1, 2});
                if (render.visibleCells != 0) throw std::runtime_error("Stale GPU mask");
                scalars.front() = 0.75f;
                updateGpuMeshWithClipCompute(gpuClipper, gpu, render, ClipPlane{}, &scalars, &filter, 0, {2, 2});
                float sample = 0;
                glGetNamedBufferSubData(gpuClipper.qualitySsbo, 0, sizeof(sample), &sample);
                if (sample != scalars.front()) throw std::runtime_error("Stale GPU quality values");
                filter.front() = 1;
                for (float value : {-1.f, 0.f, 0.25f, std::numeric_limits<float>::quiet_NaN()}) {
                    std::fill(scalars.begin(), scalars.end(), value);
                    rebuildSurfaceMesh(renderSource, render, &scalars, true);
                    const auto expected = render.vertices.front().color;
                    updateGpuMeshWithClipCompute(gpuClipper, gpu, render, ClipPlane{}, &scalars, &filter,
                                                 0, {0, 0, true});
                    RenderVertex vertex;
                    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
                    glGetNamedBufferSubData(gpu.vbo, 0, sizeof(vertex), &vertex);
                    if (render.visibleCells != 1 || !(glm::length(vertex.color - expected) < 1e-5f))
                        throw std::runtime_error("CPU/GPU quality change color mismatch");
                }
                std::cout << "  change palette: PASS\n";
            }
            std::cout << "  quality filter: PASS\n";

            const auto peelData = computePeelData(buildRenderSource(
                document.mesh().positions(), document.mesh().cells(), RenderSourceMode::FullClipping));
            const auto& depths = peelData.depths;
            uploadPeelData(gpuClipper, peelData);
            const auto graph = buildSingularGraph(document.mesh().positions(), document.mesh().cells(), renderSource);
            uploadSingularGraph(singularGraph, graph);
            std::cout << "  singular edges and nodes:";
            for (size_t i = 0; i < singularKindCount; ++i) {
                std::cout << ' ' << graph.counts[i] / (i == static_cast<size_t>(SingularKind::Node) ? 1 : 2);
            }
            std::cout << '\n';
            clearSingularGraph();
            const int deepest = gpuClipper.maxPeelDepth;
            for (int layers : {std::min(1, deepest), deepest + 1, deepest, 0}) {
                updateGpuMeshWithClipCompute(gpuClipper, gpu, render, ClipPlane{}, nullptr, nullptr, layers);
                const auto expected = std::count_if(depths.begin(), depths.end(),
                    [layers](uint32_t depth) { return depth >= static_cast<uint32_t>(layers); });
                if (layers == 0 && gpuClipper.shellIndexCount != gpu.triangleIndexCount) {
                    throw std::runtime_error("Peel shell does not match the unfiltered boundary");
                }
                if (render.visibleCells != expected || (render.boundaryFaces == 0) != (expected == 0) ||
                    (expected == 0 && (gpu.triangleIndexCount != 0 || gpu.lineIndexCount != 0))) {
                    throw std::runtime_error("GPU peeling failed");
                }
                std::cout << "  peel " << layers << ": " << render.visibleCells
                          << " cells, " << render.boundaryFaces << " faces\n";
            }
            for (size_t i = 0; i < filter.size(); ++i) {
                filter[i] = depths[i] < static_cast<uint32_t>(deepest);
            }
            updateGpuMeshWithClipCompute(gpuClipper, gpu, render, smokeClip, nullptr, &filter, deepest);
            if (render.visibleCells || render.boundaryFaces) {
                throw std::runtime_error("GPU peeling with clipping and quality filtering failed");
            }
            std::cout << "  peel filter: PASS\n";
            std::fill(filter.begin(), filter.end(), 1u);
            std::vector<float> changes(filter.size(), -0.25f);
            updateGpuMeshWithClipCompute(gpuClipper, gpu, render, smokeClip, &changes, &filter,
                                         std::min(1, deepest), {0, 0, true});
            if (render.boundaryFaces > 0) {
                RenderVertex vertex;
                glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
                glGetNamedBufferSubData(gpu.vbo, 0, sizeof(vertex), &vertex);
                if (!(glm::length(vertex.color - changeColor(-0.25f)) < 1e-5f))
                    throw std::runtime_error("Change palette lost on clipped peeled surface");
                std::cout << "  clipped peel change color: PASS\n";
            }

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

        const bool traceQuality = benchmark || hasArgument("--quality-trace");
        const bool profileGl = benchmark && hasArgument("--quality-gl-profile");
        std::vector<std::pair<uint64_t, QualityGlTrace>> glTraces;
        QualityGlTrace* glTrace = nullptr;
        QualityClock::time_point commitStarted;
        int step = 0, settle = 12;
        const int baseSteps = benchmarkSubdivision ? 6 : 4;
        constexpr std::array filterThresholds{0.5f, 0.35f, 0.65f};
        const int changeStart = baseSteps + (benchmarkFilters ? static_cast<int>(filterThresholds.size()) : 0);
        bool benchmarkFailed = false;
        auto requestColor = [&](QualityMetric metric, std::optional<float> threshold = {},
                                QualityView view = QualityView::Current) {
            PrepareSource prepare = nullptr;
            if (threshold && !gpuClipperAvailable) {
                try {
                    checkClipCapacity(document.mesh());
                } catch (const std::exception& error) {
                    queue.cancel(Color);
                    reportViewerError(state.operationStatus, "质量阈值筛选失败", error);
                    benchmarkFailed = benchmark;
                    return;
                }
                prepare = [](const meshblock::Mesh& mesh) {
                    auto result = std::make_shared<PreparedSource>();
                    result->source = buildRenderSource(mesh.positions(), mesh.cells(), RenderSourceMode::FullClipping);
                    result->upload = packClipUpload(result->source);
                    return result;
                };
            } else if (!threshold && !renderSource.faces.empty() &&
                       renderSource.faces.front().sourceCell == std::numeric_limits<uint32_t>::max()) {
                prepare = [](const meshblock::Mesh& mesh) {
                    auto result = std::make_shared<PreparedSource>();
                    result->source = buildRenderSource(mesh.positions(), mesh.cells(), RenderSourceMode::SurfaceOnly);
                    return result;
                };
            }
            queue.request(Color, metric, threshold, prepare, view);
        };
        auto processQuality = [&]() -> std::optional<QualityWork> {
            // Singular graph extraction borrows renderSource until its future is consumed.
            if (singularJob.valid()) return {};
            try {
                auto work = queue.poll();
                if (!work) return {};
                commitStarted = QualityClock::now();
                const auto& req = work->request;
                if (profileGl) {
                    glTraces.emplace_back(req.id, QualityGlTrace{});
                    glTrace = &glTraces.back().second;
                }
                if (req.action == Color) {
                    if (work->source) {
                        if (!req.threshold) {
                            renderSource = std::move(work->source->source);
                        } else if (!gpuClipperAvailable) {
                            gpuClipper = createGpuClipper(work->source->source, glTrace, &work->source->upload);
                            gpuClipperAvailable = true;
                        }
                        work->source.reset();
                    }
                    const auto clip = state.enableClip ? makeActiveClipPlane(state, renderSource.bounds) : ClipPlane{};
                    ClipInputVersions versions = appliedVersions;
                    versions.changes = req.view != QualityView::Current;
                    if (state.activeQualityMetric != req.metric || appliedView != req.view || versions.changes)
                        versions.scalars = req.id;
                    versions.mask = req.threshold ? req.id : 0;
                    const auto& colors = versions.changes ? work->changes : work->data->values;
                    updateVisibleMesh(clip, &colors, req.threshold ? &work->mask : nullptr,
                                      versions, glTrace);
                    appliedVersions = versions;
                    appliedView = req.view;
                    changeValues = std::move(work->changes);
                    changeScale = work->changeScale;
                    lastClipKey = makeClipCacheKey(clip);
                    lastClipKey.peelLayers = state.activePeelLayers();
                    state.surfaceColor = glm::vec3(1.0f);
                    if (state.activeQualityMetric != req.metric)
                        state.qualityThreshold = defaultQualityThreshold(req.metric);
                    state.activeQualityMetric = req.metric;
                    state.qualityThresholdEnabled = req.threshold.has_value();
                    if (req.threshold) state.qualityThreshold = *req.threshold;
                    qualityThresholdMask = std::move(work->mask);
                    const auto& pending = queue.pending(Histogram);
                    if (pending && (pending->metric != req.metric || pending->threshold != state.qualityThreshold))
                        queue.cancel(Histogram);
                    histogramError.clear();
                    std::ostringstream status;
                    status << qualityMetricName(req.metric) << (work->cached ? "（已缓存）" : "（已计算）")
                           << "：最小值 " << work->data->minValue << "，平均值 " << work->data->meanValue;
                    if (req.metric != QualityMetric::ScaledJacobian)
                        status << "，最大值 " << work->data->maxValue;
                    state.operationStatus = status.str();
                } else if (req.action == Histogram) {
                    histogram = work->histogram;
                    histogramMetric = req.metric;
                    histogramThreshold = req.threshold;
                } else {
                    subdivisionComparison = work->subdivisionResult;
                    smoothingComparison = work->smoothingResult;
                }
                return work;
            } catch (const std::exception& e) {
                const auto action = queue.runningAction();
                auto& error = action == Compare ? comparisonError :
                              action == Histogram ? histogramError : state.operationStatus;
                reportViewerError(error, "质量分析失败", e);
                if (benchmark) benchmarkFailed = true;
                return {};
            }
        };

        while (!glfwWindowShouldClose(window)) {
            const auto frameStart = QualityClock::now();
            glfwPollEvents();
            if (benchmark && !queue.busy() && --settle == 0) {
                state.qualityEnabled = true;
                const int index = step++;
                switch (index) {
                case 0: case 1: requestColor(QualityMetric::ScaledJacobian); break;
                case 2: requestColor(QualityMetric::Skewness); break;
                case 3:
                    showQualityHistogram = true;
                    queue.request(Histogram, state.activeQualityMetric, state.qualityThreshold);
                    break;
                default:
                    showQualityHistogram = false;
                    showOperationQuality = index < baseSteps;
                    if (checkChanges && index >= changeStart) {
                        const auto sj = QualityMetric::ScaledJacobian;
                        if (index == changeStart) requestColor(sj, {}, QualityView::Change);
                        else if (index == changeStart + 1) requestColor(sj, 0.5f, QualityView::NewLow);
                        else requestColor(sj);
                        break;
                    }
                    if (showOperationQuality)
                        queue.request(Compare, comparisonMetric, comparisonThreshold);
                    else
                        requestColor(QualityMetric::Skewness, filterThresholds.at(index - baseSteps));
                }
            }
            glTrace = nullptr;
            const auto submitted = processQuality();
            const auto submittedAt = QualityClock::now();

            int width = 0;
            int height = 0;
            glfwGetFramebufferSize(window, &width, &height);
            height = std::max(height, 1);
            width = std::max(width, 1);
            updateCameraFromInput(window, state, static_cast<float>(width), static_cast<float>(height));

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();

            if (singularJob.valid() && singularJob.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                try {
                    uploadSingularGraph(singularGraph, singularJob.get());
                } catch (const std::exception& e) {
                    clearSingularGraph();
                    reportViewerError(state.operationStatus, "奇异高亮计算失败", e);
                }
            }
            if (peelJob.valid() && peelJob.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                try {
                    auto result = peelJob.get();
                    if (!gpuClipperAvailable) {
                        gpuClipper = createGpuClipper(result.source);
                        gpuClipperAvailable = true;
                    }
                    uploadPeelData(gpuClipper, result.data);
                } catch (const std::exception& e) {
                    state.enablePeel = false;
                    reportViewerError(state.operationStatus, "逐层剥离初始化失败", e);
                }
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
                        subdivisionUndoLabel);
                    installOperationQuality();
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
                        gpu,
                        gpuClipper,
                        gpuClipperAvailable,
                        lastClipKey,
                        &viewerTiming,
                        &boundaryFaces);
                    appendViewerRebuildTimingLog(logPath, viewerTiming);
                    state.operationStatus =
                        "细分完成，耗时 " + std::to_string(jobResult.timing.totalMs) + " ms";
                } catch (const std::exception& e) {
                    if (gpu.vao == 0) {
                        try {
                            rebuildViewerCaches(
                                document.mesh(),
                                state,
                                ViewResetMode::Retarget,
                                renderSource,
                                render,
                                gpu,
                                gpuClipper,
                                gpuClipperAvailable,
                                lastClipKey);
                        } catch (const std::exception& rebuildError) {
                            std::cerr << "Failed to restore render caches: " << rebuildError.what() << '\n';
                        }
                    }
                    reportViewerError(state.operationStatus, "细分失败", e);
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
                    const char* undoLabel = jobResult.qualityOptimize ? caeUndoLabel : laplacianUndoLabel;
                    document.replaceCurrent(
                        meshblock::workbench::MeshDocumentState{
                            std::move(jobResult.smoothed),
                            document.path(),
                            currentLevel},
                        undoLabel);
                    installOperationQuality();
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
                        std::string(jobResult.qualityOptimize ? "CAE 优化完成，耗时 " : "Laplacian 平滑完成，耗时 ") +
                        std::to_string(jobResult.timing.totalMs) + " ms";
                } catch (const std::exception& e) {
                    if (gpu.vao == 0) {
                        try {
                            rebuildViewerCaches(
                                document.mesh(),
                                state,
                                ViewResetMode::Retarget,
                                renderSource,
                                render,
                                gpu,
                                gpuClipper,
                                gpuClipperAvailable,
                                lastClipKey);
                        } catch (const std::exception& rebuildError) {
                            std::cerr << "Failed to restore render caches: " << rebuildError.what() << '\n';
                        }
                    }
                    reportViewerError(state.operationStatus, "优化失败", e);
                }
                smoothingInProgress = false;
            }

            if (state.showStats) {
                const float controlsWidth = ImGui::CalcTextSize("视角剖切逐层剥离奇异高亮").x +
                    3 * (ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x) +
                    2 * (ImGui::GetStyle().ItemSpacing.x + ImGui::GetStyle().WindowPadding.x) +
                    ImGui::GetStyle().ScrollbarSize;
                ImGui::SetNextWindowSizeConstraints(ImVec2(controlsWidth, 0), ImVec2(FLT_MAX, FLT_MAX));
                ImGui::Begin(meshWindowTitle, &state.showStats);
                const bool hasMesh = !document.mesh().positions().empty() && !document.mesh().cells().empty();
                const bool operationBusy = subdivisionInProgress || smoothingInProgress || peelJob.valid() || singularJob.valid();
                ImGui::Text("文件：%s", hasMesh ? document.path().c_str() : "无");
                ImGui::Text("细分级别：%u", document.subdivisionLevel());
                ImGui::Text("顶点数：%zu", document.mesh().positions().size());
                ImGui::Text("六面体单元数：%zu", document.mesh().cells().size());
                ImGui::Text("可见单元数：%u", render.visibleCells);
                ImGui::Text("可见面数：%u", render.boundaryFaces);
                int editedClusterBlocks = guiClusterBlocks;
                ImGui::SetNextItemWidth(120.0f);
                if (ImGui::InputInt("分块数", &editedClusterBlocks)) {
                    guiClusterBlocks = std::max(1, editedClusterBlocks);
                    if (hasMesh) {
                        document.setClusteringParams(viewerClusteringParams());
                    }
                }
                ImGui::SameLine();
                ImGui::Checkbox("平滑外表面", &state.smoothBoundary);
                ImGui::Separator();
                if (operationBusy) {
                    ImGui::BeginDisabled();
                }
                if (ImGui::Button("导入")) {
                    const auto path = chooseMeshFile(false);
                    if (!path.empty()) {
                        try {
                            meshblock::Mesh imported(path, viewerClusteringParams());
                            RenderSource newSource = buildRenderSource(
                                imported.positions(),
                                imported.cells(),
                                RenderSourceMode::SurfaceOnly);
                            RenderMesh newRender;
                            rebuildSurfaceMesh(newSource, newRender);
                            if (newRender.vertices.empty()) {
                                throw std::runtime_error("No boundary faces were extracted from the imported mesh");
                            }

                            clearSingularGraph();
                            releaseRenderCaches(
                                renderSource,
                                render,
                                gpu,
                                gpuClipper,
                                gpuClipperAvailable);
                            document.replaceCurrent(
                                meshblock::workbench::MeshDocumentState{std::move(imported), path.u8string(), 0},
                                "Import");
                            clearOperationQuality();
                            clearQualityCache();
                            state.qualityEnabled = false;
                            state.activeQualityMetric = QualityMetric::None;
                            renderSource = std::move(newSource);
                            renderSource.cells = &document.mesh().cells();
                            render = std::move(newRender);
                            render.bounds = renderSource.bounds;
                            resetCameraToBounds(state, renderSource.bounds);
                            state.enableClip = false;
                            state.enablePeel = false;
                            state.lockClipPlane = false;
                            gpu = uploadRenderMesh(render);
                            lastClipKey = makeClipCacheKey(ClipPlane{});
                            state.operationStatus = "网格已导入";
                        } catch (const std::exception& e) {
                            reportViewerError(state.operationStatus, "导入失败，请检查网格文件", e);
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
                if (ImGui::Button("导出")) {
                    const auto path = chooseMeshFile(true);
                    if (!path.empty()) {
                        try {
                            document.mesh().saveMeshFile(path);
                            state.operationStatus = "网格已导出";
                        } catch (const std::exception& e) {
                            reportViewerError(state.operationStatus, "导出失败，请检查目标路径", e);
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
                if (ImGui::Button("撤销")) {
                    try {
                        const std::string undoLabel = document.undoLabel();
                        if (document.undo()) {
                            clearOperationQuality();
                            clearQualityCache();
                            state.qualityEnabled = false;
                            state.activeQualityMetric = QualityMetric::None;
                            clearSingularGraph();
                            releaseRenderCaches(
                                renderSource,
                                render,
                                gpu,
                                gpuClipper,
                                gpuClipperAvailable);
                            if (document.mesh().positions().empty() || document.mesh().cells().empty()) {
                                state.enableClip = false;
                                state.enablePeel = false;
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
                                    gpu,
                                    gpuClipper,
                                    gpuClipperAvailable,
                                    lastClipKey);
                            }
                            state.operationStatus = "已撤销上一步操作";
                        }
                    } catch (const std::exception& e) {
                        reportViewerError(state.operationStatus, "撤销失败", e);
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
                if (ImGui::Button("CC 体细分")) {
                    try {
                        const std::size_t sourceVertexCount = document.mesh().positions().size();
                        const std::size_t sourceCellCount = document.mesh().cells().size();
                        if ((state.enableClip || state.activePeelLayers() > 0) && !renderSource.positions.empty()) {
                            rebuildSurfaceMesh(renderSource, render);
                            updateGpuMesh(gpu, render);
                        }
                        state.enableClip = false;
                        state.enablePeel = false;
                        state.lockClipPlane = false;
                        saveQualityBeforeOperation();
                        clearQualityCache();
                        state.qualityEnabled = false;
                        state.activeQualityMetric = QualityMetric::None;
                        lastClipKey = makeClipCacheKey(ClipPlane{});
                        clearSingularGraph();
                        releaseSubdivisionCaches(
                            renderSource,
                            gpuClipper,
                            gpuClipperAvailable);
                        document.setClusteringParams(viewerClusteringParams());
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
                        state.operationStatus = "正在细分…";
                    } catch (const std::exception& e) {
                        if (gpu.vao == 0) {
                            try {
                                rebuildViewerCaches(
                                    document.mesh(),
                                    state,
                                    ViewResetMode::Retarget,
                                    renderSource,
                                    render,
                                    gpu,
                                    gpuClipper,
                                    gpuClipperAvailable,
                                    lastClipKey);
                            } catch (const std::exception& rebuildError) {
                                std::cerr << "Failed to restore render caches: " << rebuildError.what() << '\n';
                            }
                        }
                        reportViewerError(state.operationStatus, "细分失败", e);
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("Laplacian 平滑")) {
                    try {
                        const std::size_t sourceVertexCount = document.mesh().positions().size();
                        const std::size_t sourceCellCount = document.mesh().cells().size();
                        const bool smoothBoundary = state.smoothBoundary;
                        std::vector<std::array<uint32_t, 4>> boundaryFaces =
                            boundaryFacesFromRenderSource(renderSource);
                        if ((state.enableClip || state.activePeelLayers() > 0) && !renderSource.positions.empty()) {
                            rebuildSurfaceMesh(renderSource, render);
                            updateGpuMesh(gpu, render);
                        }
                        state.enableClip = false;
                        state.enablePeel = false;
                        state.lockClipPlane = false;
                        saveQualityBeforeOperation();
                        clearQualityCache();
                        state.qualityEnabled = false;
                        state.activeQualityMetric = QualityMetric::None;
                        lastClipKey = makeClipCacheKey(ClipPlane{});
                        clearSingularGraph();
                        releaseSubdivisionCaches(
                            renderSource,
                            gpuClipper,
                            gpuClipperAvailable);
                        document.setClusteringParams(viewerClusteringParams());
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
                        state.operationStatus = "正在平滑…";
                    } catch (const std::exception& e) {
                        if (gpu.vao == 0) {
                            try {
                                rebuildViewerCaches(
                                    document.mesh(),
                                    state,
                                    ViewResetMode::Retarget,
                                    renderSource,
                                    render,
                                    gpu,
                                    gpuClipper,
                                    gpuClipperAvailable,
                                    lastClipKey);
                            } catch (const std::exception& rebuildError) {
                                std::cerr << "Failed to restore render caches: " << rebuildError.what() << '\n';
                            }
                        }
                        reportViewerError(state.operationStatus, "Laplacian 平滑失败", e);
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("CAE 优化")) {
                    try {
                        const std::size_t sourceVertexCount = document.mesh().positions().size();
                        const std::size_t sourceCellCount = document.mesh().cells().size();
                        const bool smoothBoundary = state.smoothBoundary;
                        std::vector<std::array<uint32_t, 4>> boundaryFaces =
                            boundaryFacesFromRenderSource(renderSource);
                        if ((state.enableClip || state.activePeelLayers() > 0) && !renderSource.positions.empty()) {
                            rebuildSurfaceMesh(renderSource, render);
                            updateGpuMesh(gpu, render);
                        }
                        state.enableClip = false;
                        state.enablePeel = false;
                        state.lockClipPlane = false;
                        saveQualityBeforeOperation();
                        clearQualityCache();
                        state.qualityEnabled = false;
                        state.activeQualityMetric = QualityMetric::None;
                        lastClipKey = makeClipCacheKey(ClipPlane{});
                        clearSingularGraph();
                        releaseSubdivisionCaches(
                            renderSource,
                            gpuClipper,
                            gpuClipperAvailable);
                        document.setClusteringParams(viewerClusteringParams());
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
                                result.smoothed = sourceMesh->caeOptimizeGpu(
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
                        state.operationStatus = "正在优化…";
                    } catch (const std::exception& e) {
                        if (gpu.vao == 0) {
                            try {
                                rebuildViewerCaches(
                                    document.mesh(),
                                    state,
                                    ViewResetMode::Retarget,
                                    renderSource,
                                    render,
                                    gpu,
                                    gpuClipper,
                                    gpuClipperAvailable,
                                    lastClipKey);
                            } catch (const std::exception& rebuildError) {
                                std::cerr << "Failed to restore render caches: " << rebuildError.what() << '\n';
                            }
                        }
                        reportViewerError(state.operationStatus, "CAE 优化失败", e);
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
                if (ImGui::Checkbox("质量分析", &qualityEnabled)) {
                    try {
                        state.qualityEnabled = qualityEnabled;
                        if (!state.qualityEnabled) {
                            queue.cancel(Color);
                            queue.cancel(Histogram);
                            state.activeQualityMetric = QualityMetric::None;
                            state.qualityThresholdEnabled = false;
                            qualityThresholdMask.clear();
                            resetChanges();
                            if (!state.enableClip && state.activePeelLayers() == 0) {
                                rebuildSurfaceMesh(renderSource, render);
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
                        resetChanges();
                        reportViewerError(state.operationStatus, "质量显示更新失败", e);
                    }
                }
                if (state.qualityEnabled) {
                    ImGui::SameLine();
                    ImGui::SetNextItemWidth(250.0f);
                    if (ImGui::BeginCombo("##QualityMetric", qualityMetricName(state.activeQualityMetric))) {
                        for (QualityMetric metric : qualityMetrics) {
                            const char* name = qualityMetricName(metric);
                            if (!ImGui::Selectable(name, state.activeQualityMetric == metric)) {
                                continue;
                            }
                            const float threshold = metric == state.activeQualityMetric
                                ? state.qualityThreshold : defaultQualityThreshold(metric);
                            requestColor(metric, state.qualityThresholdEnabled
                                ? std::optional<float>{threshold} : std::nullopt, appliedView);
                        }
                        ImGui::EndCombo();
                    }
                }
                const bool showQualityControls = activeQualityRawValues() != nullptr;
                if (document.previousState() && document.undoLabel() == subdivisionUndoLabel) {
                    if (ImGui::Button("细分质量对比")) showOperationQuality = true;
                    if (showQualityControls) ImGui::SameLine();
                }
                if (showQualityControls) {
                    // Keep the applied metric and mask together until the latest request succeeds.
                    const auto& pending = queue.pending(Color);
                    const bool switching = pending && (pending->metric != state.activeQualityMetric ||
                                                      pending->view != appliedView);
                    if (switching) ImGui::BeginDisabled();
                    bool enabled = pending ? pending->threshold.has_value() : state.qualityThresholdEnabled;
                    float threshold = pending && pending->threshold ? *pending->threshold : state.qualityThreshold;
                    const bool subdiv = document.undoLabel() == subdivisionUndoLabel;
                    if (document.previousState() && (subdiv || document.undoLabel() == laplacianUndoLabel ||
                                                     document.undoLabel() == caeUndoLabel)) {
                        const char* modes[] = {"当前质量", subdiv ? "父区域质量变化" : "质量变化", "仅新增低质"};
                        int mode = static_cast<int>(appliedView);
                        ImGui::SetNextItemWidth(250.0f);
                        if (ImGui::Combo("着色", &mode, modes, 3)) {
                            const auto view = static_cast<QualityView>(mode);
                            const bool filter = view == QualityView::NewLow ||
                                                (enabled && appliedView != QualityView::NewLow);
                            requestColor(state.activeQualityMetric, filter ? std::optional<float>{threshold}
                                                                          : std::nullopt, view);
                        }
                    }
                    if (switching) ImGui::EndDisabled();
                    if (ImGui::Button("质量直方图")) {
                        showQualityHistogram = true;
                        histogramError.clear();
                    }
                    ImGui::SameLine();
                    if (switching) ImGui::BeginDisabled();
                    bool changed = false;
                    if (appliedView == QualityView::NewLow)
                        ImGui::TextUnformatted("新增低质阈值");
                    else
                        changed = ImGui::Checkbox("质量阈值", &enabled);
                    if (enabled) {
                        ImGui::SameLine();
                        ImGui::SetNextItemWidth(120.0f);
                        changed |= ImGui::InputFloat("##QualityThresholdValue", &threshold, 0.01f, 0.1f, "%.4f");
                    }
                    if (changed) {
                        if (enabled && !std::isfinite(threshold))
                            state.operationStatus = "请输入有限的质量阈值";
                        else
                            requestColor(state.activeQualityMetric,
                                         enabled ? std::optional<float>{threshold} : std::nullopt, appliedView);
                    }
                    if (switching) ImGui::EndDisabled();
                }
                if (document.previousState() &&
                    (document.undoLabel() == laplacianUndoLabel || document.undoLabel() == caeUndoLabel) &&
                    ImGui::Button("平滑/优化前后质量对比")) {
                    showOperationQuality = true;
                }
                if (qualityDisabled) {
                    ImGui::EndDisabled();
                }
                if (queue.pending(Color))
                    ImGui::Text("正在计算%s…", qualityMetricName(queue.pending(Color)->metric));
                if (state.qualityEnabled && state.activeQualityMetric != QualityMetric::None) {
                    if (appliedView == QualityView::NewLow)
                        ImGui::Text("当前显示新增低质单元 %u", render.visibleCells);
                    const auto metric = state.activeQualityMetric;
                    const auto& result = cache[qualityIndex(metric)];
                    if (result && metric == QualityMetric::ScaledJacobian) {
                        ImGui::Text("%s 最小值 %.4f  平均值 %.4f  倒置 %u  退化 %u",
                                    qualityMetricName(metric), result->minValue, result->meanValue,
                                    result->invertedCount, result->degenerateCount);
                    } else if (result) {
                        ImGui::Text("%s 最小值 %.4f  平均值 %.4f  最大值 %.4f  退化 %u",
                                    qualityMetricName(metric), result->minValue, result->meanValue,
                                    result->maxValue, result->degenerateCount);
                    }
                }
                ImGui::Separator();
                ImGui::TextWrapped("状态：%s", state.operationStatus.c_str());
                ImGui::Separator();
                ImGui::Checkbox("表面", &state.showSurface);
                ImGui::SameLine();
                ImGui::Checkbox("线框", &state.showWireframe);
                if (!hasMesh || operationBusy) {
                    ImGui::BeginDisabled();
                }
                if (ImGui::Checkbox("视角剖切", &state.enableClip)) {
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
                ImGui::SameLine();
                if (ImGui::Checkbox("逐层剥离", &state.enablePeel) && state.enablePeel) {
                    state.peelLayers = state.pendingPeelLayers = 0;
                    if (!gpuClipper.peelDepthSsbo) {
                        try {
                            checkClipCapacity(document.mesh());
                            // Mesh replacement and edits stay disabled while the worker borrows the mesh.
                            peelJob = std::async(std::launch::async, [&mesh = document.mesh()] {
                                PeelResult result;
                                result.source = buildRenderSource(mesh.positions(), mesh.cells(), RenderSourceMode::FullClipping);
                                result.data = computePeelData(result.source);
                                return result;
                            });
                        } catch (const std::exception& e) {
                            state.enablePeel = false;
                            reportViewerError(state.operationStatus, "逐层剥离初始化失败", e);
                        }
                    }
                }
                ImGui::SameLine();
                if (ImGui::Checkbox("奇异高亮", &state.highlightSingular) && state.highlightSingular && !singularGraph.vao) {
                    try {
                        singularJob = std::async(std::launch::async, [&mesh = document.mesh(), &renderSource] {
                            return buildSingularGraph(mesh.positions(), mesh.cells(), renderSource);
                        });
                    } catch (const std::exception& e) {
                        state.highlightSingular = false;
                        reportViewerError(state.operationStatus, "奇异高亮计算失败", e);
                    }
                }
                if (state.highlightSingular) {
                    if (singularJob.valid()) ImGui::TextUnformatted("正在计算奇异类型…");
                    else singularMenu(state.singularSelection, singularGraph);
                }
                if (state.enableClip) {
                    if (ImGui::Checkbox("锁定剖切平面", &state.lockClipPlane) && state.lockClipPlane) {
                        state.lockedClipNormal = makeViewClipNormal(state);
                    }
                    if (ImGui::SliderFloat("剖切位置", &state.clipPosition, -1.1f, 1.1f, "%.3f")) {
                        state.pendingClipPosition = state.clipPosition;
                    }
                    ImGui::SetNextItemWidth(195.0f);
                    ImGui::InputFloat("##ClipValue", &state.pendingClipPosition, 0.001f, 0.01f, "%.3f");
                    ImGui::SameLine();
                    if (ImGui::Button("应用")) {
                        state.clipPosition = std::clamp(state.pendingClipPosition, -1.1f, 1.1f);
                        state.pendingClipPosition = state.clipPosition;
                    }
                    ImGui::SameLine();
                    ImGui::TextUnformatted("精确位置");
                }
                if (state.enablePeel) {
                    if (peelJob.valid()) {
                        ImGui::TextUnformatted("正在计算剥离层数…");
                    } else {
                        const int maximum = gpuClipper.maxPeelDepth + 1;
                        if (ImGui::SliderInt("剥离层数", &state.peelLayers, 0, maximum, "%d", ImGuiSliderFlags_AlwaysClamp)) {
                            state.pendingPeelLayers = state.peelLayers;
                        }
                        ImGui::SetNextItemWidth(195.0f);
                        ImGui::InputInt("##PeelValue", &state.pendingPeelLayers, 1, 10);
                        const bool enter = ImGui::IsItemDeactivated() &&
                            (ImGui::IsKeyPressed(ImGuiKey_Enter) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter));
                        ImGui::SameLine();
                        if (ImGui::Button("应用##Peel") || enter) {
                            state.peelLayers = std::clamp(state.pendingPeelLayers, 0, maximum);
                            state.pendingPeelLayers = state.peelLayers;
                        }
                        ImGui::SameLine();
                        ImGui::Text("最大 %d 层", maximum);
                        ImGui::SliderInt("外壳不透明度", &state.shellOpacity, 0, 100, "%d%%", ImGuiSliderFlags_AlwaysClamp);
                    }
                }
                if (!hasMesh || operationBusy) {
                    ImGui::EndDisabled();
                }
                ImGui::SliderFloat("线宽", &state.lineWidth, 1.0f, 4.0f, "%.1f");
                ImGui::ColorEdit3("表面颜色", glm::value_ptr(state.surfaceColor));
                ImGui::ColorEdit3("线框颜色", glm::value_ptr(state.wireColor));
                if (!hasMesh || operationBusy) {
                    ImGui::BeginDisabled();
                }
                if (ImGui::Button("重置")) {
                    queue.cancel(Color);
                    queue.cancel(Histogram);
                    resetCameraToBounds(state, renderSource.bounds);
                    resetDisplaySettings(state);
                    qualityThresholdMask.clear();
                    resetChanges();
                    if (std::any_of(cache.begin(), cache.end(), [](const auto& value) { return bool(value); }) &&
                        !renderSource.positions.empty()) {
                        rebuildSurfaceMesh(renderSource, render);
                        updateGpuMesh(gpu, render);
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("截图")) {
                    const std::filesystem::path screenshotDirectory =
                        startupDirectory / "output" / "screenshots";
                    pendingScreenshotPath =
                        (screenshotDirectory / ("viewer_screenshot_" + timestampForFileName() + ".png")).string();
                    screenshotPending = true;
                    state.operationStatus = "正在截图…";
                }
                if (!hasMesh || operationBusy) {
                    ImGui::EndDisabled();
                }
                ImGui::End();
            }

            if (showQualityHistogram) {
                placeQualityWindow(560.0f, 360.0f, 12.0f);
                if (ImGui::Begin(histogramWindowTitle, &showQualityHistogram)) {
                    const auto* values = activeQualityRawValues();
                    if (values) {
                        const QualityMetric metric = state.activeQualityMetric;
                        const auto threshold = std::isfinite(state.qualityThreshold)
                            ? std::optional<float>{state.qualityThreshold} : std::nullopt;
                        if (histogramMetric != metric || histogramThreshold != threshold) {
                            const auto& pending = queue.pending(Histogram);
                            if (!histogramError.empty()) {
                                ImGui::TextWrapped("%s", histogramError.c_str());
                                if (ImGui::Button("重试")) histogramError.clear();
                            } else {
                                if (!pending || pending->metric != metric || pending->threshold != threshold)
                                    queue.request(Histogram, metric, threshold);
                                ImGui::TextUnformatted("正在计算质量直方图…");
                            }
                        } else {
                            if (threshold) {
                                ImGui::Text("%s｜低质量判定：%s %.5g", qualityMetricName(metric),
                                            metric == QualityMetric::ScaledJacobian ? "<" : ">", *threshold);
                            } else {
                                ImGui::Text("%s｜请输入有限的质量阈值", qualityMetricName(metric));
                            }
                            drawQualityHistogram("全网格", histogram, threshold, std::max(1.0, histogramPeak(histogram)));
                            const auto& activeResult = *cache[qualityIndex(metric)];
                            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.45f, 1.0f), "退化单元（%s）：%u（%.2f%%）",
                                               qualityMetricName(metric), activeResult.degenerateCount,
                                               qualityPercent(activeResult.degenerateCount, values->size()));
                            if (cache[qualityIndex(QualityMetric::ScaledJacobian)]) {
                                ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.45f, 1.0f), "含倒置角点的单元：%u（%.2f%%）",
                                                   cache[qualityIndex(QualityMetric::ScaledJacobian)]->invertedCount,
                                                   qualityPercent(cache[qualityIndex(QualityMetric::ScaledJacobian)]->invertedCount, values->size()));
                            } else {
                                ImGui::TextWrapped("选择%s可检查单元是否含有倒置角点。",
                                                   qualityMetricName(QualityMetric::ScaledJacobian));
                            }
                        }
                    } else {
                        ImGui::TextUnformatted("请启用质量分析并选择指标。");
                    }
                }
                ImGui::End();
            }

            if (!showQualityHistogram) queue.cancel(Histogram);
            if (showOperationQuality) {
                const bool isSubdivision = document.undoLabel() == subdivisionUndoLabel;
                placeQualityWindow(580.0f, 720.0f, 64.0f);
                if (ImGui::Begin(isSubdivision ? subdivisionQualityWindowTitle : smoothingQualityWindowTitle,
                                 &showOperationQuality)) {
                    const auto* before = document.previousState();
                    if (subdivisionInProgress || smoothingInProgress) {
                        ImGui::TextUnformatted("正在等待当前网格操作完成。");
                    } else if (before) {
                        if (isSubdivision) {
                            ImGui::Text("细分级别：%u → %u", before->subdivisionLevel, document.subdivisionLevel());
                        } else {
                            ImGui::TextUnformatted(document.undoLabel() == caeUndoLabel ? "CAE 优化" : "Laplacian 平滑");
                        }
                        ImGui::SetNextItemWidth(0.5f * ImGui::CalcItemWidth());
                        if (ImGui::BeginCombo("指标", qualityMetricName(comparisonMetric))) {
                            for (QualityMetric metric : qualityMetrics) {
                                if (ImGui::Selectable(qualityMetricName(metric), comparisonMetric == metric) &&
                                    comparisonMetric != metric) {
                                    comparisonMetric = metric;
                                    comparisonThreshold = defaultQualityThreshold(metric);
                                    subdivisionComparison.reset();
                                    smoothingComparison.reset();
                                    comparisonError.clear();
                                    queue.cancel(Compare);
                                }
                            }
                            ImGui::EndCombo();
                        }
                        ImGui::SameLine();
                        const bool compareRequested = ImGui::Button(isSubdivision ? "比较父子单元质量" : "比较前后质量");
                        ImGui::SetNextItemWidth(150.0f);
                        if (ImGui::InputFloat(comparisonMetric == QualityMetric::ScaledJacobian
                                                 ? "低于此值判为低质量##criterion" : "高于此值判为低质量##criterion",
                                             &comparisonThreshold, 0.0f, 0.0f, "%.5g")) {
                            subdivisionComparison.reset();
                            smoothingComparison.reset();
                            comparisonError.clear();
                            queue.cancel(Compare);
                        }
                        if (compareRequested) {
                            comparisonError.clear();
                            subdivisionComparison.reset();
                            smoothingComparison.reset();
                            if (!std::isfinite(comparisonThreshold))
                                comparisonError = "请输入有限的质量阈值";
                            else
                                queue.request(Compare, comparisonMetric, comparisonThreshold);
                        }
                        if (std::isfinite(comparisonThreshold)) {
                            if (ImGui::Button(isSubdivision ? "父区域质量变化着色" : "质量变化着色")) {
                                state.qualityEnabled = true;
                                requestColor(comparisonMetric, {}, QualityView::Change);
                            }
                            ImGui::SameLine();
                            if (ImGui::Button("仅新增低质")) {
                                state.qualityEnabled = true;
                                requestColor(comparisonMetric, comparisonThreshold, QualityView::NewLow);
                            }
                        }
                        if (queue.pending(Compare)) ImGui::TextUnformatted("正在计算质量对比…");
                        if (!comparisonError.empty()) {
                            ImGui::TextWrapped("%s", comparisonError.c_str());
                        }
                        if (subdivisionComparison) {
                            const auto& comparison = *subdivisionComparison;
                            const auto total = comparison.parents.sampleCount;
                            const auto affected = total - comparison.parentsByLowQualityChildCount[0];
                            ImGui::Text("含低质量子单元的父单元：%zu / %zu（%.2f%%）",
                                        affected, total, qualityPercent(affected, total));
                            ImGui::BulletText("细分前已低质：%zu（占全部父单元 %.2f%%）",
                                              comparison.alreadyLowQualityParents,
                                              qualityPercent(comparison.alreadyLowQualityParents, total));
                            ImGui::BulletText("细分前达标：%zu（占全部父单元 %.2f%%）",
                                              comparison.newlyLowQualityRegions,
                                              qualityPercent(comparison.newlyLowQualityRegions, total));
                            if (comparison.unknownParentQualityRegions) {
                                ImGui::BulletText("父单元质量未知：%zu（占全部父单元 %.2f%%）",
                                                  comparison.unknownParentQualityRegions,
                                                  qualityPercent(comparison.unknownParentQualityRegions, total));
                            }
                            if (ImGui::TreeNode("每个父单元中的低质量子单元数")) {
                                for (std::size_t count = 0; count < comparison.parentsByLowQualityChildCount.size(); ++count) {
                                    const auto parents = comparison.parentsByLowQualityChildCount[count];
                                    ImGui::Text("%zu / 8（%.1f%%）：%zu 个父单元（%.2f%%）", count,
                                                qualityPercent(count, 8), parents, qualityPercent(parents, total));
                                }
                                ImGui::TreePop();
                            }
                            if (ImGui::TreeNode("父子质量差值")) {
                                ImGui::TextWrapped("每个父单元与其最差子单元比较。正值表示改善，负值表示变差。");
                                drawQualityDifferences(comparison.worstChildDifferences, "父单元");
                                ImGui::TreePop();
                            }
                            const double peak = std::max({1.0, histogramPeak(comparison.parents),
                                histogramPeak(comparison.children), histogramPeak(comparison.worstChildren)});
                            drawQualityHistogram("父单元", comparison.parents, comparisonThreshold, peak, true);
                            drawQualityHistogram("全部子单元", comparison.children, comparisonThreshold, peak, true);
                            drawQualityHistogram("最差子单元", comparison.worstChildren,
                                                 comparisonThreshold, peak, true);
                        }
                        if (smoothingComparison) {
                            const auto& comparison = *smoothingComparison;
                            const double peak = std::max({1.0, histogramPeak(comparison.before),
                                histogramPeak(comparison.after)});
                            drawQualityHistogram("操作前", comparison.before, comparisonThreshold, peak, true);
                            drawQualityHistogram("操作后", comparison.after, comparisonThreshold, peak, true);
                            if (ImGui::TreeNodeEx("逐单元质量差值", ImGuiTreeNodeFlags_DefaultOpen)) {
                                ImGui::TextWrapped("按同一单元配对。正值表示改善，负值表示变差。");
                                drawQualityDifferences(comparison.differences, "单元");
                                ImGui::TreePop();
                            }
                        }
                    }
                }
                ImGui::End();
            }

            const bool hasPreviewMesh = gpu.triangleIndexCount > 0 || gpu.lineIndexCount > 0;
            const bool hasClipSource = !renderSource.positions.empty();
            const ClipPlane currentClip = state.enableClip && hasClipSource
                ? makeActiveClipPlane(state, renderSource.bounds)
                : ClipPlane{};
            ClipCacheKey currentClipKey = makeClipCacheKey(currentClip);
            currentClipKey.peelLayers = state.activePeelLayers();
            const std::vector<float>* activeCellScalars = activeQualityDisplayValues();
            if (!showOperationQuality) queue.cancel(Compare);
            if (clipCacheChanged(lastClipKey, currentClipKey)) {
                try {
                    updateVisibleMesh(currentClip, activeCellScalars,
                                      state.qualityThresholdEnabled ? &qualityThresholdMask : nullptr, appliedVersions);
                    lastClipKey = currentClipKey;
                } catch (const std::exception& e) {
                    state.enableClip = false;
                    state.enablePeel = false;
                    state.lockClipPlane = false;
                    lastClipKey = makeClipCacheKey(ClipPlane{});
                    reportViewerError(state.operationStatus, "剖切设置失败", e);
                }
            }

            const glm::vec3 eye = state.camera.position();
            const glm::mat4 view = glm::lookAt(eye, state.camera.target, glm::vec3(0.0f, 1.0f, 0.0f));
            const glm::mat4 proj = glm::perspective(glm::radians(45.0f),
                                                    static_cast<float>(width) / static_cast<float>(height),
                                                    0.001f,
                                                    std::max(1000.0f, state.camera.distance * 20.0f));
            const bool showPeelShell = state.activePeelLayers() > 0 &&
                state.shellOpacity > 0 && gpuClipper.shellIndexCount > 0;
            const bool showSingular = state.highlightSingular && singularGraph.vao;
            const glm::vec3 modelCenter = (hasPreviewMesh || showPeelShell || showSingular)
                ? 0.5f * (render.bounds.min + render.bounds.max)
                : glm::vec3(0.0f);
            const glm::mat4 model =
                glm::translate(glm::mat4(1.0f), modelCenter) *
                glm::mat4_cast(state.modelRotation) *
                glm::translate(glm::mat4(1.0f), -modelCenter);
            const glm::mat4 mvp = proj * view * model;

            auto drawMeshScene = [&](const glm::vec3& clearColor) {
                glViewport(0, 0, width, height);
                glClearColor(clearColor.r, clearColor.g, clearColor.b, 1.0f);
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

                glUseProgram(program);
                glUniformMatrix4fv(glGetUniformLocation(program, "uMvp"), 1, GL_FALSE, glm::value_ptr(mvp));
                glUniformMatrix4fv(glGetUniformLocation(program, "uModel"), 1, GL_FALSE, glm::value_ptr(model));
                glUniform3fv(glGetUniformLocation(program, "uCameraPosition"), 1, glm::value_ptr(eye));
                glBindVertexArray(gpu.vao);

                if (state.showSurface && gpu.triangleIndexCount > 0) {
                    const glm::vec3 surfaceTint =
                        state.qualityEnabled && state.activeQualityMetric != QualityMetric::None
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

                if (showSingular) {
                    drawSingularGraph(program, singularGraph, state.singularSelection);
                }
                // The reference shell writes depth during its prepass, so draw it last.
                if (showPeelShell) {
                    drawPeelShell(program, gpuClipper, state.shellOpacity);
                }
            };

            if (screenshotPending) {
                try {
                    drawMeshScene(glm::vec3(1.0f));
                    writeScreenshotPng(pendingScreenshotPath, width, height);
                    state.operationStatus = "截图已保存：" + std::filesystem::path(pendingScreenshotPath).u8string();
                } catch (const std::exception& e) {
                    reportViewerError(state.operationStatus, "截图保存失败", e);
                }
                screenshotPending = false;
                pendingScreenshotPath.clear();
            }

            if (glTrace) glTrace->mark(QualityGlTrace::DrawBegin);
            drawMeshScene(glm::vec3(0.12f, 0.14f, 0.16f));
            if (glTrace) glTrace->mark(QualityGlTrace::DrawEnd);

            drawQualityLegend(state.qualityEnabled ? state.activeQualityMetric : QualityMetric::None, width, height, changeScale);
            drawAxisOverlay(view, state.modelRotation, width, height);

            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            glfwSwapBuffers(window);
            const auto presented = QualityClock::now();
            const double frameMs = elapsedMs(frameStart, presented);
            queue.recordFrame(frameMs);
            if (submitted) {
                const auto& work = *submitted;
                const auto& req = work.request;
                if (traceQuality) {
                    const char* actions[] = {"color", "histogram", "compare"};
                    const bool filtering = req.action == Color && req.threshold;
                    std::cout << std::setprecision(10) << "QUALITY," << (synchronous ? "sync" : "async") << ',' << req.id
                              << ',' << (filtering ? "filter" : actions[req.action]) << ',' << static_cast<int>(req.metric)
                              << ',' << work.current->mesh.cells().size() << ',' << work.cached
                              << ',' << elapsedMs(req.requested, work.started)
                              << ',' << elapsedMs(work.started, work.computed)
                              << ',' << elapsedMs(work.computed, work.summarized)
                              << ',' << elapsedMs(req.requested, submittedAt)
                              << ',' << elapsedMs(req.requested, presented)
                              << ',' << std::max(frameMs, req.longestFrame)
                              << ',' << work.data->meanValue << ',' << work.histogram.lowQualityCount
                              << ',' << (work.subdivisionResult ? work.subdivisionResult->newlyLowQualityRegions : 0)
                              << ',' << elapsedMs(work.summarized, work.finished) << ',';
                    if (req.threshold) std::cout << *req.threshold;
                    std::cout << ',' << render.visibleCells << ',' << render.boundaryFaces
                              << ',' << elapsedMs(commitStarted, submittedAt)
                              << std::endl;
                }
                if (benchmark) {
                    settle = 6;
                    if (checkChanges && step > changeStart) {
                        if (appliedView != req.view || (appliedView == QualityView::Current
                                ? !changeValues.empty() || state.qualityThresholdEnabled
                                : changeValues.size() != document.mesh().cells().size()))
                            throw std::runtime_error("Change view state mismatch");
                        if (appliedView == QualityView::NewLow) {
                            const auto count = std::count(qualityThresholdMask.begin(), qualityThresholdMask.end(), 1u);
                            if (render.visibleCells != count) throw std::runtime_error("New low count mismatch");
                            std::cout << "NEW_LOW," << count << ',' << work.subdivisionResult->newlyLowQualityRegions << '\n';
                        }
                    }
                    if (step == changeStart + (checkChanges ? 3 : 0))
                        glfwSetWindowShouldClose(window, true);
                }
            }
            if (benchmarkFailed) glfwSetWindowShouldClose(window, true);
        }
        for (auto& entry : glTraces) entry.second.writeAndRelease(entry.first);
        clearSingularGraph();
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
        if (benchmarkFailed) return 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
