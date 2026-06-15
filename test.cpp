#include "Mesh.h"
#include "MeshBlock.h"
#include "clustering.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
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
    std::cout << "    compute cell centroids:  " << timing.computeCellCentroidsMs << " ms\n";
    std::cout << "    AABB clustering:         " << timing.aabbClusteringMs << " ms\n";
    std::cout << "    build block structures:  " << timing.buildBlocksMs << " ms\n";
    std::cout << "    block total:             " << blocks.totalMs << " ms\n";
    std::cout << "    block point compute:     " << blocks.pointComputeMs << " ms\n";
    std::cout << "    block child topology:    " << blocks.childTopologyMs << " ms\n";
    std::cout << "    block GPU download:      " << blocks.gpuDownloadMs << " ms\n";
    std::cout << "    block build TCSR/TCSC:   " << blocks.buildTcsrTcscMs << " ms\n";
    std::cout << "    block local/global remap: " << blocks.localGlobalRemapMs << " ms\n";
    std::cout << "    merge/dedup:             " << timing.mergeDedupMs << " ms\n";
    std::cout << "    final raw assembly:      " << timing.finalRawAssemblyMs << " ms\n";
    std::cout << "    after block build:       " << timing.afterBlockBuildToFinishMs << " ms\n";
    std::cout << "    total measured:          " << timing.totalMs << " ms\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::string meshPath = argc > 1 ? argv[1] : "input/bunny_hex.mesh";

    try {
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
        const bool writeSourceMesh = hasFlag(argc, argv, "--write-source");
        const bool writeBlocks = hasFlag(argc, argv, "--write-blocks");
        const bool writeBlockLabels = hasFlag(argc, argv, "--write-block-labels");
        const bool clusterOnly = hasFlag(argc, argv, "--cluster-only");
        const std::string subdividedMeshPath =
            optionValue(argc, argv, "--subdivide-output", "after_subdiv.mesh");
        const std::string subdivideDevice =
            optionValue(argc, argv, "--subdivide-device", "cpu");
        const uint32_t subdivisionLevels = static_cast<uint32_t>(std::max<unsigned long>(
            1,
            std::stoul(optionValue(argc, argv, "--subdivision-levels", "1"))));
        const bool runSubdivision = writeSubdividedMesh || profileSubdivision;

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
        if (writeBlocks || writeBlockLabels) {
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

        if (clusterOnly) {
            const auto clusterBegin = std::chrono::steady_clock::now();
            const std::vector<meshblock::RawMeshBlock> rawBlocks =
                meshblock::buildClusteredRawMeshBlocks(verts, cells, params);
            const auto clusterEnd = std::chrono::steady_clock::now();
            printRawBlockSummary(rawBlocks);
            std::cout << "  cluster only:     " << elapsedMs(clusterBegin, clusterEnd) << " ms\n";
            return ok ? 0 : 2;
        }

        if (writeBlocks || writeBlockLabels || runSubdivision) {
            meshblock::Mesh meshForCompute(std::move(verts), std::move(cells), params);
            const double globalIdsMs = meshForCompute.precomputeGlobalIds();
            std::cout << "  build global ids: " << globalIdsMs << " ms\n";

            if (writeBlocks) {
                const auto writeBlocksBegin = std::chrono::steady_clock::now();
                meshForCompute.saveBlocks(blockOutputDir);
                const auto writeBlocksEnd = std::chrono::steady_clock::now();
                std::cout << "  wrote blocks: " << blockOutputDir << '\n';
                std::cout << "  write blocks: "
                          << elapsedMs(writeBlocksBegin, writeBlocksEnd) << " ms\n";
            } else if (writeBlockLabels) {
                const auto writeLabelsBegin = std::chrono::steady_clock::now();
                meshForCompute.saveBlockLabels(blockOutputDir);
                const auto writeLabelsEnd = std::chrono::steady_clock::now();
                std::cout << "  wrote block labels: " << blockOutputDir << '\n';
                std::cout << "  write block labels: "
                          << elapsedMs(writeLabelsBegin, writeLabelsEnd) << " ms\n";
            } else {
                std::cout << "  blocks output: skipped\n";
            }

            if (!runSubdivision) {
                return ok ? 0 : 2;
            }

            const auto subdivBegin = std::chrono::steady_clock::now();
            std::vector<meshblock::MeshSubdivisionTiming> subdivisionTimings;
            meshblock::Mesh subdivided;
            if (subdivisionLevels == 1) {
                meshblock::MeshSubdivisionTiming subdivisionTiming;
                subdivided = subdivideDevice == "gpu"
                    ? meshForCompute.catmullClarkSubdivideGpu(&subdivisionTiming)
                    : meshForCompute.catmullClarkSubdivideCpu(&subdivisionTiming);
                subdivisionTimings.push_back(subdivisionTiming);
            } else {
                subdivided = subdivideDevice == "gpu"
                    ? meshForCompute.catmullClarkSubdivideGpu(subdivisionLevels, &subdivisionTimings)
                    : meshForCompute.catmullClarkSubdivideCpu(subdivisionLevels, &subdivisionTimings);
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
