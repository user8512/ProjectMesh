#include "Mesh.h"

#include <iostream>

namespace meshblock {

Mesh::Mesh(const std::string& meshFileName, const ClusteringParams& params) {
    loadMeshFile(meshFileName, params);
}

void Mesh::clear() {
    source.clear();
    blocks.clear();
}

void Mesh::loadMeshFile(const std::string& meshFileName, const ClusteringParams& params) {
    clear();
    source.loadMeshFile(meshFileName);
    blocks = buildClusteredMeshBlocks(source.vertsPos, source.cellVerts, params);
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
