#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace meshblock {

using Vec3 = Eigen::Vector3d;

struct MeshBlockStats {
    uint32_t numVerts = 0;
    uint32_t numEdges = 0;
    uint32_t numFaces = 0;
    uint32_t numCells = 0;

    uint32_t boundaryVerts = 0;
    uint32_t boundaryEdges = 0;
    uint32_t boundaryFaces = 0;
    uint32_t nonManifoldFaces = 0;
    uint32_t duplicateCellVerts = 0;
    uint32_t invalidFaceOrientation = 0;
    uint32_t sharedFaceOrientationConflicts = 0;
    uint32_t coreCells = 0;
    uint32_t ribbonCells = 0;
};

class MeshBlock {
public:
    using Index = uint32_t;
    using EncodedIndex = int32_t;
    using Hex = std::array<Index, 8>;
    using EdgeVerts = std::array<Index, 2>;

    MeshBlock() = default;
    explicit MeshBlock(const std::string& meshFileName);

    void loadMeshFile(const std::string& meshFileName);
    void saveMeshFile(const std::string& meshFileName) const;
    void saveCellLabelsFile(const std::string& labelFileName) const;
    void buildFromHexes(std::vector<Vec3> verts, std::vector<Hex> hexes);
    void clear();

    MeshBlockStats stats() const;
    void printSummary() const;

    static EncodedIndex encode(Index index, bool positive);
    static Index decodeIndex(EncodedIndex encoded);
    static int decodeSign(EncodedIndex encoded);

    const std::vector<Vec3>& positions() const { return vertsPos; }
    const std::vector<Hex>& cells() const { return cellVerts; }

    // Geometry.
    std::vector<Vec3> vertsPos;

    // Original block cells. For the initial version the full mesh is one block.
    std::vector<Hex> cellVerts;

    // Block metadata. Cells are ordered as owned/core cells first, then ribbon cells.
    Index blockId = 0;
    Index coreCellCount = 0;
    std::vector<Index> globalVertIds;
    std::vector<Index> globalCellIds;

    // TCSR: top-down boundary operators.
    std::vector<EdgeVerts> edgeVerts;
    std::vector<EncodedIndex> faceEdges;
    std::vector<EncodedIndex> cellFaces;

    std::vector<Index> edgeVertsOffset;
    std::vector<Index> faceEdgesOffset;
    std::vector<Index> cellFacesOffset;

    std::vector<Index> edgeNums;
    std::vector<Index> faceEdgesNums;
    std::vector<Index> cellFacesNums;

    // TCSC: bottom-up coboundary operators.
    std::vector<EncodedIndex> vertEdges;
    std::vector<EncodedIndex> edgeFaces;
    std::vector<EncodedIndex> faceCells;

    std::vector<Index> vertEdgesOffset;
    std::vector<Index> edgeFacesOffset;
    std::vector<Index> faceCellsOffset;

    std::vector<Index> vertEdgesNums;
    std::vector<Index> edgeFacesNums;
    std::vector<Index> faceCellsNums;

    // Boundary flags.
    std::vector<bool> vertOnSurf;
    std::vector<bool> edgeOnSurf;
    std::vector<bool> faceOnSurf;

    // Validation counters collected during construction.
    uint32_t duplicateCellVerts = 0;
    uint32_t invalidFaceOrientation = 0;
    uint32_t sharedFaceOrientationConflicts = 0;
};

} // namespace meshblock
