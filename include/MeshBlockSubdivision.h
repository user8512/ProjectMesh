#pragma once

#include "MeshBlock.h"

namespace meshblock {

struct MeshBlockSubdivisionResult {
    std::vector<Vec3> verts;
    std::vector<MeshBlock::Hex> cells;
    uint32_t coreCellCount = 0;
};

struct MeshBlockSubdivisionTiming {
    double totalMs = 0.0;
    double hostPrepareMs = 0.0;
    double gpuUploadMs = 0.0;
    double pointComputeMs = 0.0;
    double childTopologyMs = 0.0;
    double gpuDownloadMs = 0.0;
    double buildTcsrTcscMs = 0.0;
    double globalIdsMs = 0.0;

    void add(const MeshBlockSubdivisionTiming& other) {
        totalMs += other.totalMs;
        hostPrepareMs += other.hostPrepareMs;
        gpuUploadMs += other.gpuUploadMs;
        pointComputeMs += other.pointComputeMs;
        childTopologyMs += other.childTopologyMs;
        gpuDownloadMs += other.gpuDownloadMs;
        buildTcsrTcscMs += other.buildTcsrTcscMs;
        globalIdsMs += other.globalIdsMs;
    }
};

// CPU Catmull-Clark volume subdivision for one MeshBlock.
//
// This function does not modify the input block. The member function
// MeshBlock::catmullClarkSubdivideCpu() delegates to this implementation.
MeshBlock catmullClarkSubdivideCpu(const MeshBlock& block);
MeshBlock catmullClarkSubdivideGpu(const MeshBlock& block);
MeshBlock catmullClarkSubdivideCpu(const MeshBlock& block, MeshBlockSubdivisionTiming* timing);
MeshBlock catmullClarkSubdivideGpu(const MeshBlock& block, MeshBlockSubdivisionTiming* timing);
MeshBlockSubdivisionResult catmullClarkSubdivideCpuRaw(const MeshBlock& block,
                                                       MeshBlockSubdivisionTiming* timing);
MeshBlockSubdivisionResult catmullClarkSubdivideGpuRaw(const MeshBlock& block,
                                                       MeshBlockSubdivisionTiming* timing);
MeshBlockSubdivisionResult catmullClarkSubdivideGpuPointsRaw(const MeshBlock& block,
                                                             MeshBlockSubdivisionTiming* timing);

} // namespace meshblock
