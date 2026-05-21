#pragma once

#include "MeshBlock.h"

#include <thrust/device_vector.h>

#include <cstdint>

namespace meshblock {

struct CudaVec3 {
    double x;
    double y;
    double z;
};

struct CudaHex {
    uint32_t v[8];
};

struct CudaEdge {
    uint32_t v[2];
};

struct MeshBlockDeviceConnectivity {
    uint32_t vertexCount = 0;
    uint32_t edgeCount = 0;
    uint32_t faceCount = 0;
    uint32_t cellCount = 0;

    thrust::device_vector<CudaVec3> verts;
    thrust::device_vector<CudaVec3> cellCentroids;
    thrust::device_vector<CudaHex> cells;

    thrust::device_vector<CudaEdge> edgeVerts;
    thrust::device_vector<int32_t> faceEdges;
    thrust::device_vector<int32_t> cellFaces;
    thrust::device_vector<int32_t> vertEdges;
    thrust::device_vector<int32_t> edgeFaces;
    thrust::device_vector<int32_t> faceCells;

    thrust::device_vector<uint32_t> edgeVertsOffset;
    thrust::device_vector<uint32_t> faceEdgesOffset;
    thrust::device_vector<uint32_t> cellFacesOffset;
    thrust::device_vector<uint32_t> vertEdgesOffset;
    thrust::device_vector<uint32_t> edgeFacesOffset;
    thrust::device_vector<uint32_t> faceCellsOffset;

    thrust::device_vector<uint8_t> vertOnSurf;
    thrust::device_vector<uint8_t> edgeOnSurf;
    thrust::device_vector<uint8_t> faceOnSurf;
};

} // namespace meshblock
