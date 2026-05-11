#pragma once

#include "MeshBlockSubdivision.h"

namespace meshblock {

MeshBlock catmullClarkSubdivideCuda(const MeshBlock& block);
MeshBlock catmullClarkSubdivideCuda(const MeshBlock& block, MeshBlockSubdivisionTiming* timing);

} // namespace meshblock
