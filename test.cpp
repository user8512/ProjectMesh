#include "Mesh.h"

#include <cstdio>
#include <exception>
#include <iostream>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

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

} // namespace

int main(int argc, char** argv) {
    const std::string meshPath = argc > 1 ? argv[1] : "input/bunny_hex.mesh";

    try {
        meshblock::ClusteringParams params;
        if (argc > 4) {
            params.clusterCount = static_cast<uint32_t>(std::stoul(argv[4]));
        }
        meshblock::Mesh mesh(meshPath, params);
        mesh.printSummary();

        const std::string blockOutputDir = argc > 3 ? argv[3] : "output/blocks";
        if (argc > 2) {
            clearPathIfExists(argv[2]);
        }
        clearPathIfExists(blockOutputDir);

        if (argc > 2) {
            mesh.sourceBlock().saveMeshFile(argv[2]);
            std::cout << "  wrote: " << argv[2] << '\n';
        }

        mesh.saveBlocks(blockOutputDir);
        std::cout << "  wrote blocks: " << blockOutputDir << '\n';

        bool ok = validateBlock(mesh.sourceBlock());
        std::size_t blockId = 0;
        for (const meshblock::MeshBlock& block : mesh.meshBlocks()) {
            const bool blockOk = validateBlock(block);
            const auto stats = block.stats();
            std::cout << "  block " << blockId++
                      << ": core=" << stats.coreCells
                      << ", ribbon=" << stats.ribbonCells
                      << ", verts=" << stats.numVerts
                      << ", cells=" << stats.numCells
                      << ", validation=" << (blockOk ? "PASS" : "FAIL")
                      << '\n';
            ok = ok && blockOk;
        }

        std::cout << "  validation: " << (ok ? "PASS" : "FAIL") << '\n';
        return ok ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
