#pragma once

#include "MeshBlock.h"
#include "MeshBlockSubdivision.h"
#include "clustering.h"

#include <string>
#include <vector>

namespace meshblock {

struct MeshSubdivisionTiming {
    double totalMs = 0.0;
    double buildBlocksMs = 0.0;
    MeshBlockSubdivisionTiming blocks;
    double mergeDedupMs = 0.0;
    double finalRawAssemblyMs = 0.0;
    uint32_t processedBlocks = 0;
    uint32_t pipelineDepth = 0;
};

// Global mesh container. The primary representation is raw vertex coordinates
// plus hex cell vertex indices, matching the .mesh file layout. MeshBlock/TCSR
// data is built for local blocks only when algorithms need connectivity.
class Mesh {
public:
    Mesh() = default;
    explicit Mesh(const std::string& meshFileName, const ClusteringParams& params = {});
    Mesh(std::vector<Vec3> positions,
         std::vector<MeshBlock::Hex> cells,
         const ClusteringParams& params = {});

    void loadMeshFile(const std::string& meshFileName, const ClusteringParams& params = {});
    void saveMeshFile(const std::string& meshFileName) const;
    void saveBlocks(const std::string& outputDirectory,
                    const std::string& prefix = "block") const;
    Mesh catmullClarkSubdivideCpu() const;
    Mesh catmullClarkSubdivideGpu() const;
    Mesh catmullClarkSubdivideCpu(MeshSubdivisionTiming* timing) const;
    Mesh catmullClarkSubdivideGpu(MeshSubdivisionTiming* timing) const;
    Mesh catmullClarkSubdivideCpu(std::vector<RawMeshBlock> rawBlocks,
                                  MeshSubdivisionTiming* timing) const;
    Mesh catmullClarkSubdivideGpu(std::vector<RawMeshBlock> rawBlocks,
                                  MeshSubdivisionTiming* timing) const;
    void clear();
    void printSummary() const;

    const std::vector<Vec3>& positions() const { return verts; }
    const std::vector<MeshBlock::Hex>& cells() const { return hexes; }

private:
    std::vector<Vec3> verts;
    std::vector<MeshBlock::Hex> hexes;
    ClusteringParams clusteringParams;

    Mesh catmullClarkSubdivideImpl(bool useGpu,
                                   MeshSubdivisionTiming* timing,
                                   std::vector<RawMeshBlock>* precomputedBlocks = nullptr) const;
};

} // namespace meshblock
