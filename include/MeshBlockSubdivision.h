#pragma once

#include "MeshBlock.h"

namespace meshblock {

// CPU Catmull-Clark volume subdivision for one MeshBlock.
//
// This function does not modify the input block. The member function
// MeshBlock::catmullClarkSubdivideCpu() delegates to this implementation.
MeshBlock catmullClarkSubdivideCpu(const MeshBlock& block);

} // namespace meshblock
