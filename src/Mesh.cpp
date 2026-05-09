#include "Mesh.h"

#include <cerrno>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

namespace meshblock {
namespace {

// 轻量目录创建工具，避免在旧 MinGW 环境中依赖 std::filesystem。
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

// 递归创建输出目录，例如 output/blocks。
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

// 拼接目录和文件名，兼容目录末尾已经带分隔符的情况。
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

// 生成 block_000、block_001 这样的稳定文件名前缀。
std::string blockBaseName(const std::string& prefix, std::size_t blockId) {
    std::ostringstream out;
    out << prefix << '_' << std::setw(3) << std::setfill('0') << blockId;
    return out.str();
}

} // namespace

Mesh::Mesh(const std::string& meshFileName, const ClusteringParams& params) {
    loadMeshFile(meshFileName, params);
}

void Mesh::clear() {
    source.clear();
    blocks.clear();
}

void Mesh::loadMeshFile(const std::string& meshFileName, const ClusteringParams& params) {
    clear();

    // source 保存完整输入网格；blocks 保存 AABB 分割后的局部块。
    source.loadMeshFile(meshFileName);
    blocks = buildClusteredMeshBlocks(source.vertsPos, source.cellVerts, params);
}

void Mesh::saveBlocks(const std::string& outputDirectory,
                      const std::string& prefix) const {
    makeDirectories(outputDirectory);

    // 每个 block 输出一份局部 .mesh 和一份 core/ribbon 标签文件。
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const std::string base = blockBaseName(prefix, i);
        blocks[i].saveMeshFile(joinPath(outputDirectory, base + ".mesh"));
        blocks[i].saveCellLabelsFile(joinPath(outputDirectory, base + "_labels.txt"));
    }
}

void Mesh::printSummary() const {
    std::size_t totalCoreCells = 0;
    std::size_t totalRibbonCells = 0;
    std::size_t totalBlockCells = 0;

    for (const MeshBlock& block : blocks) {
        const MeshBlockStats s = block.stats();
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

} // namespace meshblock
