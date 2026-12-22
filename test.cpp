#include "Mesh.h"
#include "MeshBlock.h"
#include "MeshQuality.h"
#include "clustering.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <cuda_profiler_api.h>

namespace {

// test.cpp 中单独实现一份 minimal .mesh reader，用于分阶段计时：
// read mesh / clustering / build TCSR-TCSC。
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

// 只读取点坐标和 Hexahedra 体单元，不在此处构建拓扑。
void readMeshFileRaw(const std::string& meshFileName,
                     std::vector<meshblock::Vec3>& verts,
                     std::vector<meshblock::MeshBlock::Hex>& hexes) {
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
            throw std::runtime_error("Unsupported .mesh section in minimal reader: " + token);
        }
    }
}

bool hasFlag(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == flag) {
            return true;
        }
    }
    return false;
}

std::string optionValue(int argc,
                        char** argv,
                        const std::string& option,
                        const std::string& defaultValue) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == option) {
            return argv[i + 1];
        }
    }
    return defaultValue;
}

bool isFlagArgument(const char* arg) {
    return arg != nullptr && arg[0] == '-';
}

bool isUnsignedInteger(const std::string& value) {
    return !value.empty() &&
        std::all_of(value.begin(), value.end(), [](unsigned char c) {
            return std::isdigit(c) != 0;
        });
}

void clearPathIfExists(const std::string& path) {
    if (path.empty()) {
        return;
    }

#ifdef _WIN32
    const DWORD attrs = GetFileAttributesA(path.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        return;
    }

    if ((attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) {
        DeleteFileA(path.c_str());
        return;
    }

    const std::string pattern = path + "\\*";
    WIN32_FIND_DATAA findData;
    HANDLE handle = FindFirstFileA(pattern.c_str(), &findData);
    if (handle != INVALID_HANDLE_VALUE) {
        do {
            const std::string name = findData.cFileName;
            if (name == "." || name == "..") {
                continue;
            }
            clearPathIfExists(path + "\\" + name);
        } while (FindNextFileA(handle, &findData));
        FindClose(handle);
    }
    RemoveDirectoryA(path.c_str());
#else
    std::remove(path.c_str());
#endif
}

double elapsedMs(std::chrono::steady_clock::time_point begin,
                 std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

// 打印全局网格和分块汇总信息。
void printSummary(const meshblock::MeshBlock& source,
                  const std::vector<meshblock::MeshBlock>& blocks) {
    std::size_t totalCoreCells = 0;
    std::size_t totalRibbonCells = 0;
    std::size_t totalBlockCells = 0;

    for (const meshblock::MeshBlock& block : blocks) {
        const meshblock::MeshBlockStats s = block.stats();
        totalCoreCells += s.coreCells;
        totalRibbonCells += s.ribbonCells;
        totalBlockCells += s.numCells;
    }

    std::cout << "Mesh summary\n";
    std::cout << "  source vertices: " << source.vertsPos.size() << '\n';
    std::cout << "  source cells:    " << source.cellVerts.size() << '\n';
    std::cout << "  blocks:          " << blocks.size() << '\n';
    std::cout << "  total core cells:   " << totalCoreCells << '\n';
    std::cout << "  total ribbon cells: " << totalRibbonCells << '\n';
    std::cout << "  total block cells:  " << totalBlockCells << '\n';
}

void printRawBlockSummary(const std::vector<meshblock::RawMeshBlock>& blocks) {
    std::size_t totalCoreCells = 0;
    std::size_t totalRibbonCells = 0;
    std::size_t totalBlockCells = 0;
    std::size_t totalLocalVertices = 0;

    for (const meshblock::RawMeshBlock& block : blocks) {
        totalCoreCells += block.coreCellCount;
        totalBlockCells += block.cells.size();
        totalRibbonCells += block.cells.size() - block.coreCellCount;
        totalLocalVertices += block.verts.size();
    }

    std::cout << "  raw blocks:         " << blocks.size() << '\n';
    std::cout << "  total core cells:   " << totalCoreCells << '\n';
    std::cout << "  total ribbon cells: " << totalRibbonCells << '\n';
    std::cout << "  total block cells:  " << totalBlockCells << '\n';
    std::cout << "  total local verts:  " << totalLocalVertices << '\n';
}

void printSubdivisionTiming(const meshblock::MeshSubdivisionTiming& timing) {
    const meshblock::MeshBlockSubdivisionTiming& blocks = timing.blocks;
    std::cout << "  subdivide detail\n";
    std::cout << "    processed blocks:        " << timing.processedBlocks << '\n';
    std::cout << "    pipeline depth:          " << timing.pipelineDepth << '\n';
    std::cout << "    local cells total:       " << timing.localCells << '\n';
    std::cout << "    local cells max:         " << timing.largestLocalCells << '\n';
    std::cout << "    compute cell centroids [wall]:  " << timing.computeCellCentroidsMs << " ms\n";
    std::cout << "    AABB clustering [wall]:         " << timing.aabbClusteringMs << " ms\n";
    std::cout << "    build block structures [wall]:  " << timing.buildBlocksMs << " ms\n";
    std::cout << "    Pk core lists [wall]:           " << timing.coreListBuildMs << " ms\n";
    std::cout << "    Pk vertex-cell adjacency [wall]:" << timing.vertexCellAdjacencyMs << " ms\n";
    std::cout << "    Pk raw block packing [sum]:     " << timing.rawBlockPackingMs << " ms\n";
    std::cout << "    Lk input upload [sum]:          " << timing.connectivityInputUploadMs << " ms\n";
    std::cout << "    Lk local entities [sum]:        " << timing.localEntityConstructionMs << " ms\n";
    std::cout << "    Lk top-down materialize [sum]:  " << timing.topDownHostMaterializeMs << " ms\n";
    std::cout << "    Ok TCSC/operators [sum]:        " << timing.tcscConstructionMs << " ms\n";
    std::cout << "    Lk/Ok connectivity total [sum]: " << timing.totalConnectivityMs << " ms\n";
    std::cout << "    block total [wall]:             " << blocks.totalMs << " ms\n";
    std::cout << "    block point compute [span]:     " << blocks.pointComputeMs << " ms\n";
    std::cout << "    block child topology [sum]:     " << blocks.childTopologyMs << " ms\n";
    std::cout << "    block GPU download [sum]:       " << blocks.gpuDownloadMs << " ms\n";
    std::cout << "    block build TCSR/TCSC [wall]:   " << blocks.buildTcsrTcscMs << " ms\n";
    std::cout << "    block local/global remap [max]: " << blocks.localGlobalRemapMs << " ms\n";
    std::cout << "    merge/dedup [sum]:              " << timing.mergeDedupMs << " ms\n";
    std::cout << "    final raw assembly [wall]:      " << timing.finalRawAssemblyMs << " ms\n";
    std::cout << "    after block build [wall]:       " << timing.afterBlockBuildToFinishMs << " ms\n";
    std::cout << "    total measured [wall]:          " << timing.totalMs << " ms\n";
}

void printSmoothingTiming(const meshblock::MeshSmoothingTiming& timing) {
    std::cout << "  smooth detail\n";
    std::cout << "    iterations:              " << timing.iterations << '\n';
    std::cout << "    processed blocks:        " << timing.processedBlocks << '\n';
    std::cout << "    build boundary:          " << timing.buildBoundaryMs << " ms\n";
    std::cout << "    build block structures:  " << timing.buildBlocksMs << " ms\n";
    std::cout << "    smooth vertices:         " << timing.smoothMs << " ms\n";
    std::cout << "    merge blocks:            " << timing.mergeMs << " ms\n";
    std::cout << "    total measured:          " << timing.totalMs << " ms\n";
}

std::size_t selectProfileBlockIndex(const std::vector<meshblock::MeshBlock>& blocks,
                                    const std::string& selector) {
    if (blocks.empty()) {
        throw std::runtime_error("No blocks available for subdivision block kernel profiling");
    }

    if (selector == "largest") {
        std::size_t best = 0;
        for (std::size_t i = 1; i < blocks.size(); ++i) {
            if (blocks[i].coreCellCount > blocks[best].coreCellCount) {
                best = i;
            }
        }
        return best;
    }

    if (!isUnsignedInteger(selector)) {
        throw std::runtime_error("--profile-block-index must be 'largest' or a zero-based block index");
    }

    const std::size_t index = static_cast<std::size_t>(std::stoull(selector));
    if (index >= blocks.size()) {
        throw std::runtime_error("--profile-block-index is out of range");
    }
    return index;
}

void runSubdivisionBlockKernelProfile(const std::vector<meshblock::Vec3>& verts,
                                      const std::vector<meshblock::MeshBlock::Hex>& cells,
                                      const meshblock::ClusteringParams& params,
                                      const std::string& blockSelector,
                                      uint32_t warmup,
                                      uint32_t repeat) {
    if (repeat == 0) {
        throw std::runtime_error("--profile-repeat must be >= 1");
    }

    const auto buildBegin = std::chrono::steady_clock::now();
    meshblock::ClusteredMeshBlockBuildResult blockBuild =
        meshblock::buildClusteredMeshBlocksWithTiming(verts, cells, params);
    const auto buildEnd = std::chrono::steady_clock::now();
    if (blockBuild.blocks.empty()) {
        throw std::runtime_error("Subdivision block kernel profiling produced no blocks");
    }

    const std::size_t blockIndex = selectProfileBlockIndex(blockBuild.blocks, blockSelector);
    const meshblock::MeshBlock& block = blockBuild.blocks[blockIndex];

    std::cout << "Subdivision Block Kernel Profile\n";
    std::cout << "  profile device:          " << "gpu" << '\n';
    std::cout << "  blocks built:            " << blockBuild.blocks.size() << '\n';
    std::cout << "  selected block index:    " << blockIndex << '\n';
    std::cout << "  selected block id:       " << block.blockId << '\n';
    std::cout << "  selected core cells:     " << block.coreCellCount << '\n';
    std::cout << "  selected local cells:    " << block.cellVerts.size() << '\n';
    std::cout << "  selected local vertices: " << block.vertsPos.size() << '\n';
    std::cout << "  warmup iterations:       " << warmup << '\n';
    std::cout << "  measured iterations:     " << repeat << '\n';
    std::cout << "Timing\n";
    std::cout << "  build profile blocks:    " << elapsedMs(buildBegin, buildEnd) << " ms\n";
    std::cout << "  compute cell centroids:  " << blockBuild.timing.computeCellCentroidsMs << " ms\n";
    std::cout << "  AABB clustering:         " << blockBuild.timing.aabbClusteringMs << " ms\n";
    std::cout << "  build block structures:  " << blockBuild.timing.buildBlockStructuresMs << " ms\n";

    volatile std::size_t consumedVertices = 0;
    volatile std::size_t consumedCells = 0;
    for (uint32_t i = 0; i < warmup; ++i) {
        meshblock::MeshBlockSubdivisionResult result =
            meshblock::catmullClarkSubdivideGpuRaw(block, nullptr);
        consumedVertices += result.verts.size();
        consumedCells += result.cells.size();
    }

    meshblock::MeshBlockSubdivisionTiming totalTiming;

    cudaProfilerStart();

    const auto repeatBegin = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < repeat; ++i) {
        meshblock::MeshBlockSubdivisionTiming iterationTiming;
        meshblock::MeshBlockSubdivisionResult result =
            meshblock::catmullClarkSubdivideGpuRaw(block, &iterationTiming);
        totalTiming.add(iterationTiming);
        consumedVertices += result.verts.size();
        consumedCells += result.cells.size();
    }
    const auto repeatEnd = std::chrono::steady_clock::now();

    cudaProfilerStop();

    const double repeatWallMs = elapsedMs(repeatBegin, repeatEnd);
    const double divisor = static_cast<double>(repeat);
    std::cout << "  repeat wall:             " << repeatWallMs << " ms\n";
    std::cout << "  avg repeat wall:         " << repeatWallMs / divisor << " ms\n";
    std::cout << "  avg block total:         " << totalTiming.totalMs / divisor << " ms\n";
    std::cout << "  avg block point compute: " << totalTiming.pointComputeMs / divisor << " ms\n";
    std::cout << "  avg block child topology:" << totalTiming.childTopologyMs / divisor << " ms\n";
    std::cout << "  avg block GPU download:  " << totalTiming.gpuDownloadMs / divisor << " ms\n";
    std::cout << "  consumed vertices:       " << consumedVertices << '\n';
    std::cout << "  consumed cells:          " << consumedCells << '\n';
}

void printQualityResult(const char* name, const meshblock::quality::HexQualityResult& result) {
    std::cout << "  " << name
              << ": min " << result.minValue
              << ", mean " << result.meanValue
              << ", max " << result.maxValue
              << ", inverted " << result.invertedCount
              << ", degenerate " << result.degenerateCount
              << '\n';
}

struct QualitySnapshot {
    meshblock::quality::ScaledJacobianResult scaledJacobian;
    meshblock::quality::AspectRatioResult aspectRatio;
    meshblock::quality::SkewnessResult skewness;
};

QualitySnapshot computeQualitySnapshot(const meshblock::Mesh& mesh) {
    return {
        meshblock::quality::computeScaledJacobianGpu(mesh.positions(), mesh.cells()),
        meshblock::quality::computeAspectRatioGpu(mesh.positions(), mesh.cells()),
        meshblock::quality::computeSkewnessGpu(mesh.positions(), mesh.cells()),
    };
}

void runPostSubdivisionQualityPilot(const meshblock::Mesh& source, uint32_t iterations,
                                    float lambda, bool preserveBoundary) {
    meshblock::MeshSubdivisionTiming subdivisionTiming;
    const auto baseline = source.catmullClarkSubdivideGpu(&subdivisionTiming);
    meshblock::MeshSmoothingTiming laplacianTiming;
    const auto smoothed = baseline.laplacianSmoothGpu(iterations, lambda, preserveBoundary, &laplacianTiming);
    meshblock::MeshSmoothingTiming caeTiming;
    const auto optimized = baseline.caeOptimizeGpu(iterations, lambda, preserveBoundary, &caeTiming);
    if (baseline.cells().empty() || baseline.cells() != smoothed.cells() || baseline.cells() != optimized.cells()) {
        throw std::runtime_error("Pilot requires identical, nonempty cell connectivity in all three cases");
    }

    const auto before = computeQualitySnapshot(baseline);
    const auto afterLaplacian = computeQualitySnapshot(smoothed);
    const auto afterCae = computeQualitySnapshot(optimized);
    std::cout << "pilot_timing\t" << subdivisionTiming.totalMs << '\t'
              << laplacianTiming.totalMs << '\t' << caeTiming.totalMs << '\n';
    const auto printPairedValues = [](const char* metric, const auto& baselineResult,
                                     const auto& laplacianResult, const auto& caeResult) {
        for (const auto* result : {&baselineResult, &laplacianResult, &caeResult}) {
            std::cout << "pilot_counts\t" << metric << '\t' << result->rawValues.size() << '\t'
                      << result->invertedCount << '\t' << result->degenerateCount << '\n';
        }
        for (std::size_t cell = 0; cell < baselineResult.rawValues.size(); ++cell) {
            std::cout << "pilot_cell\t" << metric << '\t' << baselineResult.rawValues[cell] << '\t'
                      << laplacianResult.rawValues[cell] << '\t' << caeResult.rawValues[cell] << '\n';
        }
    };
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    printPairedValues("scaled_jacobian", before.scaledJacobian, afterLaplacian.scaledJacobian, afterCae.scaledJacobian);
    printPairedValues("aspect_ratio", before.aspectRatio, afterLaplacian.aspectRatio, afterCae.aspectRatio);
    printPairedValues("skewness", before.skewness, afterLaplacian.skewness, afterCae.skewness);
}

void printQualitySnapshot(const char* label, const QualitySnapshot& snapshot) {
    std::cout << label << '\n';
    printQualityResult("Scaled Jacobian", snapshot.scaledJacobian);
    printQualityResult("Aspect Ratio", snapshot.aspectRatio);
    printQualityResult("Skewness", snapshot.skewness);
}

void compareValidationMeshes(const meshblock::Mesh& reference, const meshblock::Mesh& candidate,
                             double absoluteTolerance, double relativeTolerance,
                             const meshblock::Mesh* source = nullptr, bool preserveBoundary = false) {
    const auto& referenceCells = reference.cells();
    const auto& candidateCells = candidate.cells();
    const auto& referenceVertices = reference.positions();
    const auto& candidateVertices = candidate.positions();
    const bool matchingSizes = referenceCells.size() == candidateCells.size() &&
        referenceVertices.size() == candidateVertices.size() &&
        (!source || (source->cells().size() == candidateCells.size() &&
                     source->positions().size() == candidateVertices.size()));
    std::cout << "matching_sizes " << matchingSizes << '\n';
    if (!matchingSizes || referenceCells.empty() || referenceVertices.empty()) {
        std::cout << "equivalent 0\n";
        return;
    }

    const uint32_t unassigned = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> toCandidate(source ? 0 : referenceVertices.size(), unassigned);
    std::vector<uint32_t> toReference(source ? 0 : candidateVertices.size(), unassigned);
    std::size_t mismatchedCells = 0;
    for (std::size_t cell = 0; cell < referenceCells.size(); ++cell) {
        auto referenceCorners = referenceCells[cell];
        auto candidateCorners = candidateCells[cell];
        std::sort(referenceCorners.begin(), referenceCorners.end());
        std::sort(candidateCorners.begin(), candidateCorners.end());
        if (referenceCorners.back() >= referenceVertices.size() ||
            candidateCorners.back() >= candidateVertices.size() ||
            std::adjacent_find(referenceCorners.begin(), referenceCorners.end()) != referenceCorners.end() ||
            std::adjacent_find(candidateCorners.begin(), candidateCorners.end()) != candidateCorners.end()) {
            ++mismatchedCells;
            continue;
        }
        if (source) {
            mismatchedCells += referenceCells[cell] != candidateCells[cell] ||
                               source->cells()[cell] != candidateCells[cell];
            continue;
        }
        bool consistent = true;
        // Both paths emit children in parent/child order with the same cell corner convention.
        for (std::size_t corner = 0; corner < referenceCorners.size(); ++corner) {
            const uint32_t a = referenceCells[cell][corner];
            const uint32_t b = candidateCells[cell][corner];
            if ((toCandidate[a] != unassigned && toCandidate[a] != b) ||
                (toReference[b] != unassigned && toReference[b] != a)) {
                consistent = false;
                continue;
            }
            toCandidate[a] = b;
            toReference[b] = a;
        }
        mismatchedCells += !consistent;
    }
    std::cout << "connectivity_mismatched_cells " << mismatchedCells << '\n';
    if (mismatchedCells > 0) {
        std::cout << "equivalent 0\n";
        return;
    }

    Eigen::Vector3d lower = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
    Eigen::Vector3d upper = -lower;
    std::size_t nonfiniteVertices = 0;
    const auto& originalVertices = source ? source->positions() : referenceVertices;
    for (const auto& vertex : originalVertices) {
        if (vertex.allFinite()) {
            lower = lower.cwiseMin(vertex.cast<double>());
            upper = upper.cwiseMax(vertex.cast<double>());
        }
    }
    const double diagonal = lower.allFinite() ? (upper - lower).norm() : 0.0;
    const double tolerance = absoluteTolerance + relativeTolerance * diagonal;
    if (!std::isfinite(tolerance)) {
        throw std::invalid_argument("Combined coordinate tolerance is not finite");
    }
    double maxError = 0.0;
    double squaredError = 0.0;
    std::size_t overTolerance = 0;
    std::size_t unreferencedVertices = 0;
    std::size_t nextUnused = 0;
    const auto boundary = source && preserveBoundary ? source->boundaryVertexFlags() : std::vector<uint8_t>{};
    std::size_t boundaryVertices = 0;
    std::size_t boundaryOverTolerance = 0;
    double maxBoundaryDisplacement = 0.0;
    for (std::size_t vertex = 0; vertex < referenceVertices.size(); ++vertex) {
        std::size_t candidateId = source ? vertex : toCandidate[vertex];
        if (candidateId == unassigned) {
            // Unused original vertices keep their relative order in both outputs.
            while (toReference[nextUnused] != unassigned) {
                ++nextUnused;
            }
            candidateId = nextUnused++;
            ++unreferencedVertices;
        }
        const auto& a = referenceVertices[vertex];
        const auto& b = candidateVertices[candidateId];
        if (!a.allFinite() || !b.allFinite() || !originalVertices[vertex].allFinite()) {
            ++nonfiniteVertices;
            continue;
        }
        const double error = (a.cast<double>() - b.cast<double>()).norm();
        maxError = std::max(maxError, error);
        squaredError += error * error;
        overTolerance += error > tolerance;
        if (!boundary.empty() && boundary[vertex]) {
            ++boundaryVertices;
            const double displacement = (originalVertices[vertex].cast<double>() - b.cast<double>()).norm();
            maxBoundaryDisplacement = std::max(maxBoundaryDisplacement, displacement);
            boundaryOverTolerance += displacement > tolerance;
        }
    }
    const auto finiteVertices = referenceVertices.size() - nonfiniteVertices;
    std::cout << std::setprecision(17)
              << "bounding_box_diagonal " << diagonal << '\n'
              << "position_tolerance " << tolerance << '\n'
              << "max_position_error " << maxError << '\n'
              << "rms_position_error " << (finiteVertices > 0 ? std::sqrt(squaredError / finiteVertices) : 0.0) << '\n'
              << "vertices_over_tolerance " << overTolerance << '\n'
              << "nonfinite_vertex_pairs " << nonfiniteVertices << '\n'
              << "unreferenced_vertices " << unreferencedVertices << '\n';
    if (source && preserveBoundary) {
        std::cout << "boundary_vertices " << boundaryVertices << '\n'
                  << "max_boundary_displacement " << maxBoundaryDisplacement << '\n'
                  << "boundary_vertices_over_tolerance " << boundaryOverTolerance << '\n';
    }
    std::cout << "equivalent " << (nonfiniteVertices == 0 && overTolerance == 0 && boundaryOverTolerance == 0) << '\n';
}

void runQualityComparison(const std::vector<meshblock::Vec3>& positions,
                          const std::vector<meshblock::MeshBlock::Hex>& cells,
                          const meshblock::ClusteringParams& params) {
    using namespace meshblock::quality;
    struct Metric {
        const char* name;
        HexQualityResult (*compute)(const std::vector<meshblock::Vec3>&,
                                    const std::vector<meshblock::MeshBlock::Hex>&);
    };
    const Metric metrics[] = {
        {"Scaled Jacobian", computeScaledJacobianGpu},
        {"Aspect Ratio", computeAspectRatioGpu},
        {"Skewness", computeSkewnessGpu},
    };
    const auto printTimedResult = [](const char* label, double ms, const HexQualityResult& result) {
        std::cout << "  " << label << ": " << ms << " ms"
                  << ", min " << result.minValue << ", mean " << result.meanValue
                  << ", max " << result.maxValue << ", inverted " << result.invertedCount
                  << ", degenerate " << result.degenerateCount << '\n';
    };
    for (const Metric& metric : metrics) {
        const auto directStart = std::chrono::steady_clock::now();
        const HexQualityResult direct = metric.compute(positions, cells);
        const auto directEnd = std::chrono::steady_clock::now();

        const auto blockedStart = std::chrono::steady_clock::now();
        const auto blocks = meshblock::buildClusteredRawMeshBlocks(positions, cells, params);
        const auto buildEnd = std::chrono::steady_clock::now();

        HexQualityResult blocked;
        blocked.rawValues.resize(cells.size());
        blocked.values.resize(cells.size());
        double computeMs = 0.0;
        double scatterMs = 0.0;
        for (const auto& block : blocks) {
            const auto computeStart = std::chrono::steady_clock::now();
            const std::vector<meshblock::MeshBlock::Hex> coreCells(
                block.cells.begin(), block.cells.begin() + block.coreCellCount);
            const HexQualityResult local = metric.compute(block.verts, coreCells);
            const auto scatterStart = std::chrono::steady_clock::now();
            computeMs += elapsedMs(computeStart, scatterStart);
            for (uint32_t i = 0; i < block.coreCellCount; ++i) {
                const uint32_t globalId = block.globalCellIds[i];
                blocked.rawValues[globalId] = local.rawValues[i];
                blocked.values[globalId] = local.values[i];
            }
            blocked.invertedCount += local.invertedCount;
            blocked.degenerateCount += local.degenerateCount;
            scatterMs += elapsedMs(scatterStart, std::chrono::steady_clock::now());
        }

        float maxRawDiff = 0.0f;
        float maxDisplayDiff = 0.0f;
        if (!cells.empty()) {
            const auto extrema = std::minmax_element(blocked.rawValues.begin(), blocked.rawValues.end());
            blocked.minValue = *extrema.first;
            blocked.maxValue = *extrema.second;
            for (std::size_t i = 0; i < cells.size(); ++i) {
                const float raw = blocked.rawValues[i];
                blocked.meanValue += raw;
                if (raw != direct.rawValues[i]) {
                    maxRawDiff = std::max(maxRawDiff, std::abs(raw - direct.rawValues[i]));
                }
                maxDisplayDiff = std::max(maxDisplayDiff, std::abs(blocked.values[i] - direct.values[i]));
            }
            blocked.meanValue /= static_cast<double>(cells.size());
        }
        const auto blockedEnd = std::chrono::steady_clock::now();

        std::cout << metric.name << '\n';
        printTimedResult("global", elapsedMs(directStart, directEnd), direct);
        printTimedResult("blocked", elapsedMs(blockedStart, blockedEnd), blocked);
        std::cout << "  blocked detail: blocks " << blocks.size()
                  << ", build raw " << elapsedMs(blockedStart, buildEnd)
                  << " ms, compute " << computeMs << " ms, scatter " << scatterMs << " ms\n"
                  << "  max raw diff: " << maxRawDiff << ", max display diff: " << maxDisplayDiff << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string meshPath = argc > 1 ? argv[1] : "input/bunny_hex.mesh";

    try {
        const bool compareSameTopology = hasFlag(argc, argv, "--compare-same-topology-meshes");
        if (compareSameTopology || hasFlag(argc, argv, "--compare-subdivision-meshes")) {
            const auto referencePath = optionValue(argc, argv, "--reference-mesh", "");
            const double absoluteTolerance = std::stod(optionValue(argc, argv, "--absolute-tolerance", "1e-6"));
            const double relativeTolerance = std::stod(optionValue(argc, argv, "--relative-tolerance", "1e-6"));
            if (referencePath.empty() || !std::isfinite(absoluteTolerance) || absoluteTolerance < 0.0 ||
                !std::isfinite(relativeTolerance) || relativeTolerance < 0.0) {
                throw std::invalid_argument("Mesh comparison requires a reference and non-negative finite tolerances");
            }
            const meshblock::Mesh candidate(meshPath);
            if (compareSameTopology) {
                const auto sourcePath = optionValue(argc, argv, "--input-mesh", "");
                if (sourcePath.empty()) {
                    throw std::invalid_argument("Same-topology comparison requires the original mesh");
                }
                const meshblock::Mesh source(sourcePath);
                const bool fixedBoundary = hasFlag(argc, argv, "--check-fixed-boundary");
                if (referencePath == meshPath) {
                    compareValidationMeshes(candidate, candidate, absoluteTolerance, relativeTolerance, &source, fixedBoundary);
                } else {
                    const meshblock::Mesh reference(referencePath);
                    compareValidationMeshes(reference, candidate, absoluteTolerance, relativeTolerance, &source, fixedBoundary);
                }
            } else {
                compareValidationMeshes(meshblock::Mesh(referencePath), candidate, absoluteTolerance, relativeTolerance);
            }
            return 0;
        }
        meshblock::ClusteringParams params;
        if (argc > 4 && !isFlagArgument(argv[4]) && std::string(argv[4]) != "auto") {
            params.clusterCount = static_cast<uint32_t>(std::stoul(argv[4]));
        }
        params.targetCellsPerCluster = static_cast<uint32_t>(std::stoul(
            optionValue(argc, argv, "--target-cells-per-block", "200000")));
        params.singleBlockFastPathMaxCells = static_cast<uint32_t>(std::stoul(
            optionValue(argc, argv, "--single-block-max-cells", "2000000")));
        if (hasFlag(argc, argv, "--disable-boundary-refinement")) {
            params.enableBoundaryRefinement = false;
        }
        if (hasFlag(argc, argv, "--enable-boundary-refinement")) {
            params.enableBoundaryRefinement = true;
        }
        if (hasFlag(argc, argv, "--disable-connected-repair")) {
            params.enforceConnected = false;
        }
        if (hasFlag(argc, argv, "--enable-connected-repair")) {
            params.enforceConnected = true;
        }
        if (argc > 5 && !isFlagArgument(argv[5])) {
            params.enableBoundaryRefinement = std::stoi(argv[5]) != 0;
        }
        const bool writeSubdividedMesh = hasFlag(argc, argv, "--subdivide");
        const bool profileSubdivision = hasFlag(argc, argv, "--profile-subdivide");
        const bool skipSubdivisionOutput = hasFlag(argc, argv, "--no-subdivide-output");
        const bool writeSmoothedMesh = hasFlag(argc, argv, "--smooth");
        const bool profileSmoothing = hasFlag(argc, argv, "--profile-smooth");
        const bool skipSmoothingOutput = hasFlag(argc, argv, "--no-smooth-output");
        const bool writeCaeOptimizedMesh = hasFlag(argc, argv, "--cae-optimize");
        const bool profileCaeOptimization = hasFlag(argc, argv, "--profile-cae-optimize");
        const bool caeQualityCompare = hasFlag(argc, argv, "--cae-quality-compare");
        const bool skipCaeOutput = hasFlag(argc, argv, "--no-cae-output");
        const bool writeSourceMesh = hasFlag(argc, argv, "--write-source");
        const bool writeBlocks = hasFlag(argc, argv, "--write-blocks");
        const bool clusterOnly = hasFlag(argc, argv, "--cluster-only");
        const bool profileSubdivisionBlockKernel =
            hasFlag(argc, argv, "--profile-subdivide-block-kernel");
        const std::string profileBlockIndex =
            optionValue(argc, argv, "--profile-block-index", "largest");
        const uint32_t profileRepeat = static_cast<uint32_t>(std::max<unsigned long>(
            1,
            std::stoul(optionValue(argc, argv, "--profile-repeat", "100"))));
        const uint32_t profileWarmup = static_cast<uint32_t>(std::stoul(
            optionValue(argc, argv, "--profile-warmup", "5")));
        const std::string subdividedMeshPath =
            optionValue(argc, argv, "--subdivide-output", "after_subdiv.mesh");
        const std::string smoothedMeshPath =
            optionValue(argc, argv, "--smooth-output", "after_smooth.mesh");
        const std::string caeOptimizedMeshPath =
            optionValue(argc, argv, "--cae-output", "after_cae_optimize.mesh");
        const uint32_t subdivisionLevels = static_cast<uint32_t>(std::max<unsigned long>(
            1,
            std::stoul(optionValue(argc, argv, "--subdivision-levels", "1"))));
        const uint32_t smoothingIterations = static_cast<uint32_t>(std::max<unsigned long>(
            1,
            std::stoul(optionValue(argc, argv, "--smooth-iterations", "1"))));
        const float smoothingLambda = std::stof(optionValue(argc, argv, "--smooth-lambda", "0.5"));
        const bool preserveSmoothingBoundary = !hasFlag(argc, argv, "--smooth-move-boundary");
        const uint32_t caeIterations = static_cast<uint32_t>(std::max<unsigned long>(
            1,
            std::stoul(optionValue(argc, argv, "--cae-iterations", "1"))));
        const float caeLambda = std::stof(optionValue(argc, argv, "--cae-lambda", "0.5"));
        const bool preserveCaeBoundary = !hasFlag(argc, argv, "--cae-move-boundary");
        if (hasFlag(argc, argv, "--study-snapshots")) {
            const meshblock::Mesh input(meshPath, params);
            auto snapshot = [](const char* name, const meshblock::Mesh& mesh) {
                const auto path = std::string(name) + ".bin";
                if (std::filesystem::exists(path)) throw std::runtime_error("Snapshot already exists: " + path);
                std::ofstream out(path, std::ios::binary);
                out.exceptions(std::ios::badbit | std::ios::failbit);
                const uint64_t sizes[] = {mesh.positions().size(), mesh.cells().size()};
                out.write(reinterpret_cast<const char*>(sizes), sizeof sizes);
                static_assert(sizeof(meshblock::Vec3) == 3 * sizeof(float));
                static_assert(sizeof(meshblock::MeshBlock::Hex) == 8 * sizeof(uint32_t));
                out.write(reinterpret_cast<const char*>(mesh.positions().data()), sizes[0] * sizeof(meshblock::Vec3));
                out.write(reinterpret_cast<const char*>(mesh.cells().data()), sizes[1] * sizeof(meshblock::MeshBlock::Hex));
                using namespace meshblock::quality;
                for (auto compute : {computeScaledJacobianGpu, computeAspectRatioGpu, computeSkewnessGpu}) {
                    const auto start = std::chrono::steady_clock::now();
                    const auto result = compute(mesh.positions(), mesh.cells());
                    const double ms = elapsedMs(start, std::chrono::steady_clock::now());
                    out.write(reinterpret_cast<const char*>(&ms), sizeof ms);
                    out.write(reinterpret_cast<const char*>(&result.degenerateCount), sizeof(uint32_t));
                    out.write(reinterpret_cast<const char*>(result.rawValues.data()), sizes[1] * sizeof(float));
                }
                out.close();
            };
            snapshot("input", input);
            const auto child = input.catmullClarkSubdivideGpu();
            snapshot("child", child);
            const auto& base = hasFlag(argc, argv, "--smooth-input") ? input : child;
            snapshot("laplacian", base.laplacianSmoothGpu(smoothingIterations, smoothingLambda, preserveSmoothingBoundary));
            snapshot("cae", base.caeOptimizeGpu(smoothingIterations, smoothingLambda, preserveSmoothingBoundary));
            return 0;
        }
        if (hasFlag(argc, argv, "--post-subdivision-quality-pilot")) {
            params.clusterCount = static_cast<uint32_t>(std::stoul(optionValue(argc, argv, "--clusters", "32")));
            const meshblock::Mesh source(meshPath, params);
            runPostSubdivisionQualityPilot(source, smoothingIterations, smoothingLambda, preserveSmoothingBoundary);
            return 0;
        }
        const bool runSubdivision = writeSubdividedMesh || profileSubdivision;
        const bool runSmoothing = writeSmoothedMesh || profileSmoothing;
        const bool runCaeOptimization = writeCaeOptimizedMesh || profileCaeOptimization || caeQualityCompare;

        std::vector<meshblock::Vec3> verts;
        std::vector<meshblock::MeshBlock::Hex> cells;

        // 阶段 1：只读入原始几何和体单元。
        const auto readBegin = std::chrono::steady_clock::now();
        readMeshFileRaw(meshPath, verts, cells);
        const auto readEnd = std::chrono::steady_clock::now();

        // 阶段 3：构建完整 source block 和各分块 MeshBlock 的 TCSR/TCSC。
        meshblock::MeshBlock source;
        source.vertsPos = verts;
        source.cellVerts = cells;
        source.coreCellCount = static_cast<uint32_t>(source.cellVerts.size());
        source.globalVertIds.resize(source.vertsPos.size());
        for (uint32_t v = 0; v < source.globalVertIds.size(); ++v) {
            source.globalVertIds[v] = v;
        }
        source.globalCellIds.resize(source.cellVerts.size());
        for (uint32_t c = 0; c < source.globalCellIds.size(); ++c) {
            source.globalCellIds[c] = c;
        }
        printSummary(source, {});
        std::cout << "Timing\n";
        std::cout << "  read mesh:        " << elapsedMs(readBegin, readEnd) << " ms\n";
        const std::string blockOutputDir = argc > 3 ? argv[3] : "output/blocks";
        if (argc > 2) {
            clearPathIfExists(argv[2]);
        }
        if (writeBlocks) {
            clearPathIfExists(blockOutputDir);
        }

        if (writeSourceMesh && argc > 2) {
            source.saveMeshFile(argv[2]);
            std::cout << "  wrote: " << argv[2] << '\n';
        } else {
            std::cout << "  source mesh output: skipped\n";
        }

        bool ok = true;
        std::cout << "  validation: " << (ok ? "PASS" : "FAIL") << '\n';

        if (hasFlag(argc, argv, "--quality-compare")) {
            runQualityComparison(verts, cells, params);
        }

        if (clusterOnly) {
            const auto clusterBegin = std::chrono::steady_clock::now();
            const std::vector<meshblock::RawMeshBlock> rawBlocks =
                meshblock::buildClusteredRawMeshBlocks(verts, cells, params);
            const auto clusterEnd = std::chrono::steady_clock::now();
            printRawBlockSummary(rawBlocks);
            std::cout << "  cluster only:     " << elapsedMs(clusterBegin, clusterEnd) << " ms\n";
            return ok ? 0 : 2;
        }

        if (profileSubdivisionBlockKernel) {
            runSubdivisionBlockKernelProfile(
                verts,
                cells,
                params,
                profileBlockIndex,
                profileWarmup,
                profileRepeat);
            return ok ? 0 : 2;
        }

        if (writeBlocks || runSubdivision || runSmoothing || runCaeOptimization) {
            meshblock::Mesh meshForCompute(std::move(verts), std::move(cells), params);
            if (runSubdivision) {
                const double globalIdsMs = meshForCompute.precomputeGlobalIds();
                std::cout << "  build global ids: " << globalIdsMs << " ms\n";
            } else {
                std::cout << "  build global ids: skipped\n";
            }

            if (writeBlocks) {
                const auto writeBlocksBegin = std::chrono::steady_clock::now();
                meshForCompute.saveBlocks(blockOutputDir);
                const auto writeBlocksEnd = std::chrono::steady_clock::now();
                std::cout << "  wrote blocks: " << blockOutputDir << '\n';
                std::cout << "  write blocks: "
                          << elapsedMs(writeBlocksBegin, writeBlocksEnd) << " ms\n";
            } else {
                std::cout << "  blocks output: skipped\n";
            }

            if (!runSubdivision) {
                if (!runSmoothing && !runCaeOptimization) {
                    return ok ? 0 : 2;
                }
            }

            if (runSmoothing) {
                const auto smoothBegin = std::chrono::steady_clock::now();
                meshblock::MeshSmoothingTiming smoothingTiming;
                meshblock::Mesh smoothed = meshForCompute.laplacianSmoothGpu(
                    smoothingIterations,
                    smoothingLambda,
                    preserveSmoothingBoundary,
                    &smoothingTiming);
                const auto smoothEnd = std::chrono::steady_clock::now();
                std::cout << "  smoothed vertices: " << smoothed.positions().size() << '\n';
                std::cout << "  smoothed cells:    " << smoothed.cells().size() << '\n';
                if (writeSmoothedMesh && !skipSmoothingOutput) {
                    const auto writeSmoothBegin = std::chrono::steady_clock::now();
                    clearPathIfExists(smoothedMeshPath);
                    smoothed.saveMeshFile(smoothedMeshPath);
                    const auto writeSmoothEnd = std::chrono::steady_clock::now();
                    std::cout << "  wrote smoothed mesh: " << smoothedMeshPath << '\n';
                    std::cout << "  write smoothed mesh: "
                              << elapsedMs(writeSmoothBegin, writeSmoothEnd) << " ms\n";
                } else {
                    std::cout << "  smoothed mesh output: skipped\n";
                }
                const double smoothWallMs = elapsedMs(smoothBegin, smoothEnd);
                const double smoothComputeMs =
                    smoothingTiming.totalMs > 0.0 ? smoothingTiming.totalMs : smoothWallMs;
                std::cout << "  smooth mesh:     " << smoothComputeMs << " ms\n";
                printSmoothingTiming(smoothingTiming);
            }

            if (runCaeOptimization) {
                QualitySnapshot beforeQuality;
                const bool compareQuality = caeQualityCompare;
                if (compareQuality) {
                    const auto qualityBegin = std::chrono::steady_clock::now();
                    beforeQuality = computeQualitySnapshot(meshForCompute);
                    const auto qualityEnd = std::chrono::steady_clock::now();
                    printQualitySnapshot("Quality before", beforeQuality);
                    std::cout << "  quality before:  "
                              << elapsedMs(qualityBegin, qualityEnd) << " ms\n";
                }

                const auto optimizeBegin = std::chrono::steady_clock::now();
                meshblock::MeshSmoothingTiming caeTiming;
                meshblock::Mesh optimized = meshForCompute.caeOptimizeGpu(
                    caeIterations,
                    caeLambda,
                    preserveCaeBoundary,
                    &caeTiming);
                const auto optimizeEnd = std::chrono::steady_clock::now();
                std::cout << "  optimized vertices: " << optimized.positions().size() << '\n';
                std::cout << "  optimized cells:    " << optimized.cells().size() << '\n';
                if (writeCaeOptimizedMesh && !skipCaeOutput) {
                    const auto writeCaeBegin = std::chrono::steady_clock::now();
                    clearPathIfExists(caeOptimizedMeshPath);
                    optimized.saveMeshFile(caeOptimizedMeshPath);
                    const auto writeCaeEnd = std::chrono::steady_clock::now();
                    std::cout << "  wrote optimized mesh: " << caeOptimizedMeshPath << '\n';
                    std::cout << "  write optimized mesh: "
                              << elapsedMs(writeCaeBegin, writeCaeEnd) << " ms\n";
                } else {
                    std::cout << "  optimized mesh output: skipped\n";
                }
                const double optimizeWallMs = elapsedMs(optimizeBegin, optimizeEnd);
                const double optimizeComputeMs =
                    caeTiming.totalMs > 0.0 ? caeTiming.totalMs : optimizeWallMs;
                std::cout << "  optimize mesh:  " << optimizeComputeMs << " ms\n";
                printSmoothingTiming(caeTiming);

                if (compareQuality) {
                    const auto qualityBegin = std::chrono::steady_clock::now();
                    const QualitySnapshot afterQuality =
                        computeQualitySnapshot(optimized);
                    const auto qualityEnd = std::chrono::steady_clock::now();
                    printQualitySnapshot("Quality after", afterQuality);
                    std::cout << "  quality after:   "
                              << elapsedMs(qualityBegin, qualityEnd) << " ms\n";
                }
            }

            if (!runSubdivision) {
                return ok ? 0 : 2;
            }

            const auto subdivBegin = std::chrono::steady_clock::now();
            std::vector<meshblock::MeshSubdivisionTiming> subdivisionTimings;
            meshblock::Mesh subdivided;
            if (subdivisionLevels == 1) {
                meshblock::MeshSubdivisionTiming subdivisionTiming;
                subdivided = meshForCompute.catmullClarkSubdivideGpu(&subdivisionTiming);
                subdivisionTimings.push_back(subdivisionTiming);
            } else {
                subdivided = meshForCompute.catmullClarkSubdivideGpu(subdivisionLevels, &subdivisionTimings);
            }
            const auto subdivEnd = std::chrono::steady_clock::now();
            std::cout << "  subdivided vertices: " << subdivided.positions().size() << '\n';
            std::cout << "  subdivided cells:    " << subdivided.cells().size() << '\n';
            if (writeSubdividedMesh && !skipSubdivisionOutput) {
                const auto writeSubdivBegin = std::chrono::steady_clock::now();
                clearPathIfExists(subdividedMeshPath);
                subdivided.saveMeshFile(subdividedMeshPath);
                const auto writeSubdivEnd = std::chrono::steady_clock::now();
                std::cout << "  wrote subdivided mesh: " << subdividedMeshPath << '\n';
                std::cout << "  write subdivided mesh: "
                          << elapsedMs(writeSubdivBegin, writeSubdivEnd) << " ms\n";
            } else {
                std::cout << "  subdivided mesh output: skipped\n";
            }
            if (subdivisionTimings.size() == 1 && subdivisionTimings.front().processedBlocks > 1) {
                const meshblock::MeshSubdivisionTiming& t = subdivisionTimings.front();
                std::cout << "  compute cell centroids: " << t.computeCellCentroidsMs << " ms\n";
                std::cout << "  AABB clustering:        " << t.aabbClusteringMs << " ms\n";
                std::cout << "  build block structures: " << t.buildBlocksMs << " ms\n";
            }
            const double subdivideWallMs = elapsedMs(subdivBegin, subdivEnd);
            double subdivideComputeMs = subdivideWallMs;
            if (subdivisionTimings.size() == 1) {
                subdivideComputeMs = subdivisionTimings.front().totalMs;
            } else if (!subdivisionTimings.empty()) {
                subdivideComputeMs = 0.0;
                for (const meshblock::MeshSubdivisionTiming& levelTiming : subdivisionTimings) {
                    subdivideComputeMs += levelTiming.totalMs;
                }
            }
            std::cout << "  subdivide mesh:   " << subdivideComputeMs << " ms\n";
            if (subdivisionTimings.size() == 1) {
                printSubdivisionTiming(subdivisionTimings.front());
            } else {
                for (std::size_t level = 0; level < subdivisionTimings.size(); ++level) {
                    std::cout << "  subdivision level " << (level + 1) << ": "
                              << subdivisionTimings[level].totalMs << " ms\n";
                    printSubdivisionTiming(subdivisionTimings[level]);
                }
            }
        }
        return ok ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
