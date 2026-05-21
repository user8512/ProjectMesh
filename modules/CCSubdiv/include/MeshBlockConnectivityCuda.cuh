#pragma once

#include "MeshBlock.h"

namespace meshblock {

void buildConnectivityCuda(MeshBlock& block, bool keepHostConnectivity = true);

} // namespace meshblock
