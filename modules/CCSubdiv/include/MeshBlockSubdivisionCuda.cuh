#pragma once

#include "MeshBlockSubdivision.h"

namespace meshblock {

MeshBlock catmullClarkSubdivideCuda(const MeshBlock& block);
MeshBlock catmullClarkSubdivideCuda(const MeshBlock& block, MeshBlockSubdivisionTiming* timing);
MeshBlockSubdivisionResult catmullClarkSubdivideCudaRaw(const MeshBlock& block,
                                                        MeshBlockSubdivisionTiming* timing);
MeshBlockSubdivisionResult catmullClarkSubdivideCudaRawWithGlobalCells(
    const MeshBlock& block,
    const std::vector<uint32_t>& localToGlobal,
    MeshBlockSubdivisionTiming* timing);

} // namespace meshblock
