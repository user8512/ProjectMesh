#pragma once

#include "MeshBlockSubdivision.h"

namespace meshblock {

MeshBlock catmullClarkSubdivideCuda(const MeshBlock& block);
MeshBlock catmullClarkSubdivideCuda(const MeshBlock& block, MeshBlockSubdivisionTiming* timing);
MeshBlockSubdivisionResult catmullClarkSubdivideCudaRaw(const MeshBlock& block,
                                                        MeshBlockSubdivisionTiming* timing);
MeshBlockSubdivisionResult catmullClarkSubdivideCudaPointsRaw(const MeshBlock& block,
                                                              MeshBlockSubdivisionTiming* timing);

} // namespace meshblock
