#include "MeshBlock.h"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    const std::string meshPath = argc > 1 ? argv[1] : "input/bunny_hex.mesh";

    try {
        meshblock::MeshBlock block(meshPath);
        block.printSummary();

        if (argc > 2) {
            block.saveMeshFile(argv[2]);
            std::cout << "  wrote: " << argv[2] << '\n';
        }

        const auto stats = block.stats();
        const bool ok =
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

        std::cout << "  validation: " << (ok ? "PASS" : "FAIL") << '\n';
        return ok ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
