#include "MeshBlockSubdivision.h"
#include "MeshBlockSubdivisionCuda.cuh"

namespace meshblock {

MeshBlock catmullClarkSubdivideGpu(const MeshBlock& block, MeshBlockSubdivisionTiming* timing) {
    return catmullClarkSubdivideCuda(block, timing);
}

MeshBlockSubdivisionResult catmullClarkSubdivideGpuRaw(const MeshBlock& block,
                                                       MeshBlockSubdivisionTiming* timing) {
    return catmullClarkSubdivideCudaRaw(block, timing);
}

MeshBlockSubdivisionResult catmullClarkSubdivideGpuRawWithGlobalCells(
    const MeshBlock& block,
    const std::vector<uint32_t>& localToGlobal,
    MeshBlockSubdivisionTiming* timing) {
    return catmullClarkSubdivideCudaRawWithGlobalCells(block, localToGlobal, timing);
}

MeshBlock catmullClarkSubdivideGpu(const MeshBlock& block) {
    return catmullClarkSubdivideGpu(block, nullptr);
}

MeshBlock MeshBlock::catmullClarkSubdivideGpu() const {
    return meshblock::catmullClarkSubdivideGpu(*this);
}

} // namespace meshblock
