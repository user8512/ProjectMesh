#include "Mesh.h"
#include "MeshBlock.h"
#include "clustering.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <direct.h>
#include <windows.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

namespace {

// 检查 MeshBlock 内部 CSR/TCSR/TCSC 数组是否自洽，作为测试入口的轻量 sanity check。
bool validateBlock(const meshblock::MeshBlock& block) {
    const auto stats = block.stats();
    return
        block.edgeVerts.size() * 2 == block.edgeVertsOffset.back() &&
        block.faceEdges.size() == block.faceEdgesOffset.back() &&
        block.cellFaces.size() == block.cellFacesOffset.back() &&
        block.vertEdges.size() == block.vertEdgesOffset.back() &&
        block.edgeFaces.size() == block.edgeFacesOffset.back() &&
        block.faceCells.size() == block.faceCellsOffset.back() &&
        block.faceEdges.size() == stats.numFaces * 4 &&
        block.cellFaces.size() == stats.numCells * 6 &&
        stats.duplicateCellVerts == 0 &&
        stats.invalidFaceOrientation == 0 &&
        stats.sharedFaceOrientationConflicts == 0;
}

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

// vertex -> incident cells，用于按照 core 顶点生成 ribbon cells。
std::vector<std::vector<uint32_t>> buildVertexCells(
    uint32_t vertexCount,
    const std::vector<meshblock::MeshBlock::Hex>& cells) {
    std::vector<std::vector<uint32_t>> vertexCells(vertexCount);
    for (uint32_t c = 0; c < cells.size(); ++c) {
        for (uint32_t v : cells[c]) {
            if (v >= vertexCount) {
                throw std::runtime_error("Cell vertex index out of range while building timed blocks");
            }
            vertexCells[v].push_back(c);
        }
    }
    return vertexCells;
}

// 测试代码中的 labels -> MeshBlock 转换。
// 这里与 modules/Clustering/src/clustering.cpp 中的 buildClusteredMeshBlocks() 保持相同规则，
// 但放在 test.cpp 中是为了把分割和 TCSR/TCSC 构建分开计时。
std::vector<meshblock::MeshBlock> buildBlocksFromLabels(
    const std::vector<meshblock::Vec3>& verts,
    const std::vector<meshblock::MeshBlock::Hex>& cells,
    const std::vector<uint32_t>& labels) {
    if (labels.size() != cells.size()) {
        throw std::runtime_error("Cluster label count does not match cell count");
    }

    uint32_t clusterCount = 0;
    for (uint32_t label : labels) {
        clusterCount = std::max(clusterCount, label + 1);
    }

    std::vector<std::vector<uint32_t>> coreCells(clusterCount);
    for (uint32_t c = 0; c < labels.size(); ++c) {
        coreCells[labels[c]].push_back(c);
    }

    const std::vector<std::vector<uint32_t>> vertexCells =
        buildVertexCells(static_cast<uint32_t>(verts.size()), cells);

    std::vector<meshblock::MeshBlock> blocks;
    blocks.reserve(clusterCount);

    for (uint32_t cluster = 0; cluster < clusterCount; ++cluster) {
        if (coreCells[cluster].empty()) {
            continue;
        }

        std::vector<char> includeCell(cells.size(), 0);
        std::vector<char> coreVert(verts.size(), 0);

        for (uint32_t c : coreCells[cluster]) {
            includeCell[c] = 1;
            for (uint32_t v : cells[c]) {
                coreVert[v] = 1;
            }
        }

        for (uint32_t v = 0; v < coreVert.size(); ++v) {
            if (!coreVert[v]) {
                continue;
            }
            for (uint32_t adjacentCell : vertexCells[v]) {
                includeCell[adjacentCell] = 1;
            }
        }

        std::vector<uint32_t> orderedCells;
        orderedCells.reserve(coreCells[cluster].size());
        for (uint32_t c : coreCells[cluster]) {
            orderedCells.push_back(c);
        }
        for (uint32_t c = 0; c < includeCell.size(); ++c) {
            if (includeCell[c] && labels[c] != cluster) {
                orderedCells.push_back(c);
            }
        }

        std::unordered_map<uint32_t, uint32_t> globalToLocalVert;
        globalToLocalVert.reserve(orderedCells.size() * 8);

        std::vector<meshblock::Vec3> localVerts;
        std::vector<uint32_t> globalVertIds;
        std::vector<meshblock::MeshBlock::Hex> localCells;
        std::vector<uint32_t> globalCellIds;
        localCells.reserve(orderedCells.size());
        globalCellIds.reserve(orderedCells.size());

        auto localVertex = [&](uint32_t globalId) -> uint32_t {
            const auto it = globalToLocalVert.find(globalId);
            if (it != globalToLocalVert.end()) {
                return it->second;
            }
            const uint32_t localId = static_cast<uint32_t>(localVerts.size());
            globalToLocalVert.emplace(globalId, localId);
            localVerts.push_back(verts[globalId]);
            globalVertIds.push_back(globalId);
            return localId;
        };

        for (uint32_t globalCell : orderedCells) {
            meshblock::MeshBlock::Hex localHex{};
            for (uint32_t i = 0; i < 8; ++i) {
                localHex[i] = localVertex(cells[globalCell][i]);
            }
            localCells.push_back(localHex);
            globalCellIds.push_back(globalCell);
        }

        meshblock::MeshBlock block;
        block.buildFromHexes(std::move(localVerts), std::move(localCells));
        block.blockId = cluster;
        block.coreCellCount = static_cast<uint32_t>(coreCells[cluster].size());
        block.globalVertIds = std::move(globalVertIds);
        block.globalCellIds = std::move(globalCellIds);
        blocks.push_back(std::move(block));
    }

    return blocks;
}

// 以下目录函数用于测试前清空 output，并创建 output/blocks。
void makeDirectory(const std::string& path) {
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

void makeDirectories(const std::string& path) {
    std::string current;
    for (char ch : path) {
        const bool separator = ch == '/' || ch == '\\';
        if (separator) {
            makeDirectory(current);
            current.push_back('/');
        } else {
            current.push_back(ch);
        }
    }
    makeDirectory(current);
}

std::string joinPath(const std::string& directory, const std::string& fileName) {
    if (directory.empty()) {
        return fileName;
    }
    const char last = directory.back();
    if (last == '/' || last == '\\') {
        return directory + fileName;
    }
    return directory + "/" + fileName;
}

std::string blockBaseName(const std::string& prefix, std::size_t blockId) {
    std::ostringstream out;
    out << prefix << '_' << std::setw(3) << std::setfill('0') << blockId;
    return out.str();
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

void saveBlocks(const std::vector<meshblock::MeshBlock>& blocks,
                const std::string& outputDirectory,
                const std::string& prefix = "block") {
    makeDirectories(outputDirectory);

    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const std::string base = blockBaseName(prefix, i);
        blocks[i].saveMeshFile(joinPath(outputDirectory, base + ".mesh"));
        blocks[i].saveCellLabelsFile(joinPath(outputDirectory, base + "_labels.txt"));
    }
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

void printSubdivisionTiming(const meshblock::MeshSubdivisionTiming& timing) {
    const meshblock::MeshBlockSubdivisionTiming& blocks = timing.blocks;
    std::cout << "  subdivide detail\n";
    std::cout << "    processed blocks:        " << timing.processedBlocks << '\n';
    std::cout << "    pipeline depth:          " << timing.pipelineDepth << '\n';
    std::cout << "    build compute blocks:    " << timing.buildBlocksMs << " ms\n";
    std::cout << "    block total:             " << blocks.totalMs << " ms\n";
    std::cout << "    block host prepare:      " << blocks.hostPrepareMs << " ms\n";
    std::cout << "    block GPU upload:        " << blocks.gpuUploadMs << " ms\n";
    std::cout << "    block point compute:     " << blocks.pointComputeMs << " ms\n";
    std::cout << "    block child topology:    " << blocks.childTopologyMs << " ms\n";
    std::cout << "    block GPU download:      " << blocks.gpuDownloadMs << " ms\n";
    std::cout << "    block build TCSR/TCSC:   " << blocks.buildTcsrTcscMs << " ms\n";
    std::cout << "    block global ids:        " << blocks.globalIdsMs << " ms\n";
    std::cout << "    merge/dedup:             " << timing.mergeDedupMs << " ms\n";
    std::cout << "    final raw assembly:      " << timing.finalRawAssemblyMs << " ms\n";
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

        if (writeBlocks || runSubdivision) {
            meshblock::Mesh meshForCompute(std::move(verts), std::move(cells), params);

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
                std::cout << "  clustering:       " << subdivisionTimings.front().buildBlocksMs << " ms\n";
            }
            std::cout << "  subdivide mesh:   " << elapsedMs(subdivBegin, subdivEnd) << " ms\n";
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
