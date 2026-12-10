#include "MeshBlock.h"

#include "MeshBlockConnectivityCuda.cuh"
#include "MeshBlockCuda.cuh"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace meshblock {
namespace {

std::string nextToken(std::istream& in) {
    std::string token;
    if (!(in >> token)) {
        throw std::runtime_error("Unexpected end of file while reading .mesh");
    }
    return token;
}

uint32_t readCountAfterSectionToken(std::istream& in) {
    uint64_t count = 0;
    if (!(in >> count) || count > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Invalid .mesh section count");
    }
    return static_cast<uint32_t>(count);
}

} // namespace

MeshBlock::MeshBlock(const std::string& meshFileName) {
    loadMeshFile(meshFileName);
}

void MeshBlock::clear() {
    vertsPos.clear();
    cellVerts.clear();
    cellCentroids.clear();
    blockId = 0;
    coreCellCount = 0;
    globalVertIds.clear();
    globalCellIds.clear();
    edgeVerts.clear();
    faceEdges.clear();
    cellFaces.clear();
    edgeVertsOffset.clear();
    faceEdgesOffset.clear();
    cellFacesOffset.clear();
    edgeNums.clear();
    faceEdgesNums.clear();
    cellFacesNums.clear();
    vertEdges.clear();
    edgeFaces.clear();
    faceCells.clear();
    vertEdgesOffset.clear();
    edgeFacesOffset.clear();
    faceCellsOffset.clear();
    vertEdgesNums.clear();
    edgeFacesNums.clear();
    faceCellsNums.clear();
    vertOnSurf.clear();
    edgeOnSurf.clear();
    faceOnSurf.clear();
    deviceConnectivity.reset();
    lastBuildTiming = {};
    duplicateCellVerts = 0;
    invalidFaceOrientation = 0;
    sharedFaceOrientationConflicts = 0;
}

void MeshBlock::loadMeshFile(const std::string& meshFileName) {
    std::ifstream in(meshFileName);
    if (!in) {
        throw std::runtime_error("Failed to open mesh file: " + meshFileName);
    }

    std::vector<Vec3> verts;
    std::vector<Hex> hexes;

    // 当前 minimal reader 只支持 MEDIT .mesh 中的 Vertices/Hexahedra/End。
    while (in) {
        std::string token;
        if (!(in >> token)) break;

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

    buildFromHexes(std::move(verts), std::move(hexes));
}

void MeshBlock::saveMeshFile(const std::string& meshFileName) const {
    std::ofstream out(meshFileName);
    if (!out) {
        throw std::runtime_error("Failed to open mesh file for writing: " + meshFileName);
    }

    out << "MeshVersionFormatted 1\n";
    out << "Dimension 3\n";
    out << "Vertices " << vertsPos.size() << "\n";
    out << std::setprecision(9);
    for (const Vec3& p : vertsPos) {
        out << p[0] << ' ' << p[1] << ' ' << p[2] << " 0\n";
    }

    out << "Hexahedra " << cellVerts.size() << "\n";
    for (const Hex& hex : cellVerts) {
        for (uint32_t i = 0; i < 8; ++i) {
            out << (hex[i] + 1) << ' ';
        }
        out << "0\n";
    }
    out << "End\n";
}

void MeshBlock::saveCellLabelsFile(const std::string& labelFileName) const {
    std::ofstream out(labelFileName);
    if (!out) {
        throw std::runtime_error("Failed to open label file for writing: " + labelFileName);
    }

    out << "# local_cell_id global_cell_id label\n";
    out << "# label: 1=core, 0=ribbon\n";
    for (uint32_t c = 0; c < cellVerts.size(); ++c) {
        const uint32_t globalCellId = c < globalCellIds.size() ? globalCellIds[c] : c;
        const uint32_t label = c < coreCellCount ? 1u : 0u;
        out << c << ' ' << globalCellId << ' ' << label << '\n';
    }
}

void MeshBlock::buildFromHexes(std::vector<Vec3> verts, std::vector<Hex> hexes) {
    std::vector<Vec3> centroids = computeHexCentroidsCuda(verts, hexes);
    buildFromHexes(std::move(verts), std::move(hexes), std::move(centroids));
}

void MeshBlock::buildFromHexes(std::vector<Vec3> verts,
                               std::vector<Hex> hexes,
                               std::vector<Vec3> centroids) {
    clear();
    vertsPos = std::move(verts);
    cellVerts = std::move(hexes);
    if (centroids.size() != cellVerts.size()) {
        throw std::runtime_error("Cell centroid count must match cell count");
    }
    cellCentroids = std::move(centroids);
    coreCellCount = static_cast<uint32_t>(cellVerts.size());
    globalVertIds.resize(vertsPos.size());
    for (uint32_t v = 0; v < globalVertIds.size(); ++v) {
        globalVertIds[v] = v;
    }
    globalCellIds.resize(cellVerts.size());
    for (uint32_t c = 0; c < globalCellIds.size(); ++c) {
        globalCellIds[c] = c;
    }

    buildConnectivityCuda(*this);
}

void MeshBlock::buildFromHexesForGpuCompute(std::vector<Vec3> verts,
                                            std::vector<Hex> hexes,
                                            std::vector<Vec3> centroids) {
    clear();
    vertsPos = std::move(verts);
    cellVerts = std::move(hexes);
    if (centroids.size() != cellVerts.size()) {
        throw std::runtime_error("Cell centroid count must match cell count");
    }
    cellCentroids = std::move(centroids);
    coreCellCount = static_cast<uint32_t>(cellVerts.size());
    globalVertIds.resize(vertsPos.size());
    for (uint32_t v = 0; v < globalVertIds.size(); ++v) {
        globalVertIds[v] = v;
    }
    globalCellIds.resize(cellVerts.size());
    for (uint32_t c = 0; c < globalCellIds.size(); ++c) {
        globalCellIds[c] = c;
    }

    buildConnectivityCuda(*this, false);
}

void MeshBlock::buildFromHexesForGpuComputeDirect(std::vector<Vec3> verts,
                                                  std::vector<Hex> hexes) {
    std::vector<Vec3> centroids = computeHexCentroidsCuda(verts, hexes);
    buildFromHexesForGpuComputeDirect(std::move(verts), std::move(hexes), std::move(centroids));
}

void MeshBlock::buildFromHexesForGpuComputeDirect(std::vector<Vec3> verts,
                                                  std::vector<Hex> hexes,
                                                  std::vector<Vec3> centroids) {
    clear();
    vertsPos = std::move(verts);
    cellVerts = std::move(hexes);
    if (centroids.size() != cellVerts.size()) {
        throw std::runtime_error("Cell centroid count must match cell count");
    }
    cellCentroids = std::move(centroids);
    coreCellCount = static_cast<uint32_t>(cellVerts.size());

    buildConnectivityCuda(*this, false);
}

MeshBlockStats MeshBlock::stats() const {
    MeshBlockStats s;
    s.numVerts = static_cast<uint32_t>(vertsPos.size());
    s.numEdges = static_cast<uint32_t>(edgeVerts.size());
    s.numFaces = static_cast<uint32_t>(faceEdgesOffset.empty() ? 0 : faceEdgesOffset.size() - 1);
    s.numCells = static_cast<uint32_t>(cellVerts.size());

    s.boundaryVerts = static_cast<uint32_t>(std::count(vertOnSurf.begin(), vertOnSurf.end(), true));
    s.boundaryEdges = static_cast<uint32_t>(std::count(edgeOnSurf.begin(), edgeOnSurf.end(), true));
    s.boundaryFaces = static_cast<uint32_t>(std::count(faceOnSurf.begin(), faceOnSurf.end(), true));

    for (uint32_t f = 0; f < s.numFaces; ++f) {
        if (faceCellsOffset[f + 1] - faceCellsOffset[f] > 2) {
            ++s.nonManifoldFaces;
        }
    }

    s.duplicateCellVerts = duplicateCellVerts;
    s.invalidFaceOrientation = invalidFaceOrientation;
    s.sharedFaceOrientationConflicts = sharedFaceOrientationConflicts;
    s.coreCells = coreCellCount;
    s.ribbonCells = s.numCells >= coreCellCount ? s.numCells - coreCellCount : 0;
    return s;
}

void MeshBlock::printSummary() const {
    const MeshBlockStats s = stats();
    std::cout << "MeshBlock summary\n";
    std::cout << "  vertices: " << s.numVerts << '\n';
    std::cout << "  edges:    " << s.numEdges << '\n';
    std::cout << "  faces:    " << s.numFaces << '\n';
    std::cout << "  cells:    " << s.numCells << '\n';
    std::cout << "  core cells:   " << s.coreCells << '\n';
    std::cout << "  ribbon cells: " << s.ribbonCells << '\n';
    std::cout << "  faceEdges nnz: " << faceEdges.size() << '\n';
    std::cout << "  cellFaces nnz: " << cellFaces.size() << '\n';
    std::cout << "  vertEdges nnz: " << vertEdges.size() << '\n';
    std::cout << "  edgeFaces nnz: " << edgeFaces.size() << '\n';
    std::cout << "  faceCells nnz: " << faceCells.size() << '\n';
    std::cout << "  boundary vertices: " << s.boundaryVerts << '\n';
    std::cout << "  boundary edges:    " << s.boundaryEdges << '\n';
    std::cout << "  boundary faces:    " << s.boundaryFaces << '\n';
    std::cout << "  non-manifold faces: " << s.nonManifoldFaces << '\n';
    std::cout << "  duplicate-cell-verts: " << s.duplicateCellVerts << '\n';
    std::cout << "  invalid face orientations: " << s.invalidFaceOrientation << '\n';
    std::cout << "  shared-face orientation conflicts: " << s.sharedFaceOrientationConflicts << '\n';
}

MeshBlock::EncodedIndex MeshBlock::encode(Index index, bool positive) {
    if (index > static_cast<Index>(std::numeric_limits<EncodedIndex>::max())) {
        throw std::runtime_error("TCSR index exceeds int32_t encoding range");
    }
    return positive ? static_cast<EncodedIndex>(index) : -static_cast<EncodedIndex>(index) - 1;
}

MeshBlock::Index MeshBlock::decodeIndex(EncodedIndex encoded) {
    return encoded >= 0 ? static_cast<Index>(encoded) : static_cast<Index>(-encoded - 1);
}

int MeshBlock::decodeSign(EncodedIndex encoded) {
    return encoded >= 0 ? 1 : -1;
}

} // namespace meshblock
