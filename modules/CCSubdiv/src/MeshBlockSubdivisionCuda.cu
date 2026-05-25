#include "MeshBlockSubdivisionCuda.cuh"
#include "MeshBlockDeviceConnectivityCuda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace meshblock {
namespace {

double elapsedMs(std::chrono::steady_clock::time_point begin,
                 std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void checkCuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + " failed: " + cudaGetErrorString(result));
    }
}

uint32_t blocksFor(uint32_t n) {
    return static_cast<uint32_t>((n + 255u) / 256u);
}

template <typename T>
T* copyToDevice(const std::vector<T>& host, const char* name) {
    if (host.empty()) {
        return nullptr;
    }

    T* device = nullptr;
    checkCuda(cudaMalloc(&device, host.size() * sizeof(T)), name);
    checkCuda(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), name);
    return device;
}

std::vector<CudaVec3> toCudaVec3(const std::vector<Vec3>& src) {
    std::vector<CudaVec3> dst;
    dst.reserve(src.size());
    for (const Vec3& p : src) {
        dst.push_back(CudaVec3{p[0], p[1], p[2]});
    }
    return dst;
}

std::vector<CudaHex> toCudaHex(const std::vector<MeshBlock::Hex>& src) {
    std::vector<CudaHex> dst(src.size());
    for (std::size_t c = 0; c < src.size(); ++c) {
        for (uint32_t i = 0; i < 8; ++i) {
            dst[c].v[i] = src[c][i];
        }
    }
    return dst;
}

std::vector<CudaEdge> toCudaEdges(const std::vector<MeshBlock::EdgeVerts>& src) {
    std::vector<CudaEdge> dst(src.size());
    for (std::size_t e = 0; e < src.size(); ++e) {
        dst[e].v[0] = src[e][0];
        dst[e].v[1] = src[e][1];
    }
    return dst;
}

std::vector<uint8_t> toBytes(const std::vector<bool>& src) {
    std::vector<uint8_t> dst(src.size(), 0);
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = src[i] ? 1 : 0;
    }
    return dst;
}

std::vector<MeshBlock::Hex> toHostHex(const std::vector<CudaHex>& src) {
    std::vector<MeshBlock::Hex> dst(src.size());
    for (std::size_t c = 0; c < src.size(); ++c) {
        for (uint32_t i = 0; i < 8; ++i) {
            dst[c][i] = src[c].v[i];
        }
    }
    return dst;
}

std::vector<Vec3> toHostVec3(const std::vector<CudaVec3>& src) {
    std::vector<Vec3> dst;
    dst.reserve(src.size());
    for (const CudaVec3& p : src) {
        dst.push_back(Vec3(p.x, p.y, p.z));
    }
    return dst;
}

__device__ uint32_t decodeIndex(int32_t encoded) {
    return encoded >= 0 ? static_cast<uint32_t>(encoded) : static_cast<uint32_t>(-encoded - 1);
}

__device__ CudaVec3 add(CudaVec3 a, CudaVec3 b) {
    return CudaVec3{a.x + b.x, a.y + b.y, a.z + b.z};
}

__device__ CudaVec3 scale(CudaVec3 a, float s) {
    return CudaVec3{a.x * s, a.y * s, a.z * s};
}

__device__ bool sameUndirectedEdge(const CudaEdge& edge, uint32_t a, uint32_t b) {
    return (edge.v[0] == a && edge.v[1] == b) || (edge.v[0] == b && edge.v[1] == a);
}

__device__ uint32_t coordToHexVertex(uint32_t x, uint32_t y, uint32_t z) {
    if (x == 0 && y == 0 && z == 0) return 0;
    if (x == 2 && y == 0 && z == 0) return 1;
    if (x == 2 && y == 2 && z == 0) return 2;
    if (x == 0 && y == 2 && z == 0) return 3;
    if (x == 0 && y == 0 && z == 2) return 4;
    if (x == 2 && y == 0 && z == 2) return 5;
    if (x == 2 && y == 2 && z == 2) return 6;
    return 7;
}

__device__ uint32_t coordToHexFace(uint32_t x, uint32_t y, uint32_t z) {
    if (x == 1 && y == 1 && z == 0) return 0;
    if (x == 1 && y == 1 && z == 2) return 1;
    if (x == 1 && y == 0 && z == 1) return 2;
    if (x == 2 && y == 1 && z == 1) return 3;
    if (x == 1 && y == 2 && z == 1) return 4;
    return 5;
}

__device__ void coordToHexEdgeVerts(uint32_t x, uint32_t y, uint32_t z, uint32_t& a, uint32_t& b) {
    if (x == 1 && y == 0 && z == 0) { a = 0; b = 1; return; }
    if (x == 2 && y == 1 && z == 0) { a = 1; b = 2; return; }
    if (x == 1 && y == 2 && z == 0) { a = 2; b = 3; return; }
    if (x == 0 && y == 1 && z == 0) { a = 3; b = 0; return; }
    if (x == 1 && y == 0 && z == 2) { a = 4; b = 5; return; }
    if (x == 2 && y == 1 && z == 2) { a = 5; b = 6; return; }
    if (x == 1 && y == 2 && z == 2) { a = 6; b = 7; return; }
    if (x == 0 && y == 1 && z == 2) { a = 7; b = 4; return; }
    if (x == 0 && y == 0 && z == 1) { a = 0; b = 4; return; }
    if (x == 2 && y == 0 && z == 1) { a = 1; b = 5; return; }
    if (x == 2 && y == 2 && z == 1) { a = 2; b = 6; return; }
    a = 3; b = 7;
}

__device__ CudaVec3 averageCellsForFace(
    uint32_t f,
    const uint32_t* faceCellsOffset,
    const int32_t* faceCells,
    const CudaVec3* cellPoints) {
    CudaVec3 sum{0.0f, 0.0f, 0.0f};
    uint32_t count = 0;
    for (uint32_t p = faceCellsOffset[f]; p < faceCellsOffset[f + 1]; ++p) {
        sum = add(sum, cellPoints[decodeIndex(faceCells[p])]);
        ++count;
    }
    return count == 0 ? sum : scale(sum, 1.0f / static_cast<float>(count));
}

__global__ void computeEdgeCentersKernel(
    const CudaVec3* verts,
    const CudaEdge* edges,
    CudaVec3* edgeCenters,
    uint32_t edgeCount) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;

    edgeCenters[e] = scale(add(verts[edges[e].v[0]], verts[edges[e].v[1]]), 0.5f);
}

__global__ void computeFacePointsKernel(
    const CudaVec3* verts,
    const CudaEdge* edges,
    const uint32_t* faceEdgesOffset,
    const int32_t* faceEdges,
    const uint32_t* faceCellsOffset,
    const int32_t* faceCells,
    const uint8_t* faceOnSurf,
    const CudaVec3* cellPoints,
    CudaVec3* faceCenters,
    CudaVec3* facePoints,
    uint32_t faceCount) {
    const uint32_t f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= faceCount) return;

    CudaVec3 sum{0.0f, 0.0f, 0.0f};
    for (uint32_t p = faceEdgesOffset[f]; p < faceEdgesOffset[f + 1]; ++p) {
        const int32_t encoded = faceEdges[p];
        const CudaEdge edge = edges[decodeIndex(encoded)];
        const uint32_t v = encoded >= 0 ? edge.v[0] : edge.v[1];
        sum = add(sum, verts[v]);
    }
    const CudaVec3 center = scale(sum, 0.25f);
    faceCenters[f] = center;

    if (faceOnSurf[f] != 0 || faceCellsOffset[f] == faceCellsOffset[f + 1]) {
        facePoints[f] = center;
    } else {
        facePoints[f] = scale(add(center, averageCellsForFace(f, faceCellsOffset, faceCells, cellPoints)), 0.5f);
    }
}

__device__ bool cellSeenForEdge(
    uint32_t edge,
    uint32_t currentFacePos,
    uint32_t currentCellPos,
    uint32_t cell,
    const uint32_t* edgeFacesOffset,
    const int32_t* edgeFaces,
    const uint32_t* faceCellsOffset,
    const int32_t* faceCells) {
    for (uint32_t p = edgeFacesOffset[edge]; p <= currentFacePos; ++p) {
        const uint32_t f = decodeIndex(edgeFaces[p]);
        const uint32_t end = p == currentFacePos ? currentCellPos : faceCellsOffset[f + 1];
        for (uint32_t q = faceCellsOffset[f]; q < end; ++q) {
            if (decodeIndex(faceCells[q]) == cell) return true;
        }
    }
    return false;
}

__global__ void computeEdgePointsKernel(
    const uint32_t* edgeFacesOffset,
    const int32_t* edgeFaces,
    const uint32_t* faceCellsOffset,
    const int32_t* faceCells,
    const uint8_t* faceOnSurf,
    const uint8_t* edgeOnSurf,
    const CudaVec3* edgeCenters,
    const CudaVec3* facePoints,
    const CudaVec3* cellPoints,
    CudaVec3* edgePoints,
    uint32_t edgeCount) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) return;

    CudaVec3 faceSum{0.0f, 0.0f, 0.0f};
    CudaVec3 boundaryFaceSum{0.0f, 0.0f, 0.0f};
    CudaVec3 cellSum{0.0f, 0.0f, 0.0f};
    uint32_t faceCount = 0;
    uint32_t boundaryFaceCount = 0;
    uint32_t cellCount = 0;

    for (uint32_t p = edgeFacesOffset[e]; p < edgeFacesOffset[e + 1]; ++p) {
        const uint32_t f = decodeIndex(edgeFaces[p]);
        faceSum = add(faceSum, facePoints[f]);
        ++faceCount;
        if (faceOnSurf[f] != 0) {
            boundaryFaceSum = add(boundaryFaceSum, facePoints[f]);
            ++boundaryFaceCount;
        }
        for (uint32_t q = faceCellsOffset[f]; q < faceCellsOffset[f + 1]; ++q) {
            const uint32_t c = decodeIndex(faceCells[q]);
            if (!cellSeenForEdge(e, p, q, c, edgeFacesOffset, edgeFaces, faceCellsOffset, faceCells)) {
                cellSum = add(cellSum, cellPoints[c]);
                ++cellCount;
            }
        }
    }

    if (edgeOnSurf[e] != 0 && boundaryFaceCount > 0) {
        edgePoints[e] = scale(add(edgeCenters[e], scale(boundaryFaceSum, 1.0f / boundaryFaceCount)), 0.5f);
        return;
    }

    CudaVec3 sum = edgeCenters[e];
    float weight = 1.0f;
    if (faceCount > 0) {
        sum = add(sum, scale(faceSum, 1.0f / faceCount));
        weight += 1.0f;
    }
    if (cellCount > 0) {
        sum = add(sum, scale(cellSum, 1.0f / cellCount));
        weight += 1.0f;
    }
    edgePoints[e] = scale(sum, 1.0f / weight);
}

__device__ bool faceSeenForVertex(
    uint32_t vertex,
    uint32_t currentEdgePos,
    uint32_t currentFacePos,
    uint32_t face,
    const uint32_t* vertEdgesOffset,
    const int32_t* vertEdges,
    const uint32_t* edgeFacesOffset,
    const int32_t* edgeFaces) {
    for (uint32_t p = vertEdgesOffset[vertex]; p <= currentEdgePos; ++p) {
        const uint32_t e = decodeIndex(vertEdges[p]);
        const uint32_t end = p == currentEdgePos ? currentFacePos : edgeFacesOffset[e + 1];
        for (uint32_t q = edgeFacesOffset[e]; q < end; ++q) {
            if (decodeIndex(edgeFaces[q]) == face) return true;
        }
    }
    return false;
}

__device__ bool cellSeenForVertex(
    uint32_t vertex,
    uint32_t currentEdgePos,
    uint32_t currentFacePos,
    uint32_t currentCellPos,
    uint32_t cell,
    const uint32_t* vertEdgesOffset,
    const int32_t* vertEdges,
    const uint32_t* edgeFacesOffset,
    const int32_t* edgeFaces,
    const uint32_t* faceCellsOffset,
    const int32_t* faceCells) {
    for (uint32_t p = vertEdgesOffset[vertex]; p <= currentEdgePos; ++p) {
        const uint32_t e = decodeIndex(vertEdges[p]);
        const uint32_t faceEnd = p == currentEdgePos ? currentFacePos + 1 : edgeFacesOffset[e + 1];
        for (uint32_t q = edgeFacesOffset[e]; q < faceEnd; ++q) {
            const uint32_t f = decodeIndex(edgeFaces[q]);
            const uint32_t cellEnd = (p == currentEdgePos && q == currentFacePos)
                ? currentCellPos
                : faceCellsOffset[f + 1];
            for (uint32_t r = faceCellsOffset[f]; r < cellEnd; ++r) {
                if (decodeIndex(faceCells[r]) == cell) return true;
            }
        }
    }
    return false;
}

__global__ void computeVertexPointsKernel(
    const CudaVec3* verts,
    const uint32_t* vertEdgesOffset,
    const int32_t* vertEdges,
    const uint32_t* edgeFacesOffset,
    const int32_t* edgeFaces,
    const uint32_t* faceCellsOffset,
    const int32_t* faceCells,
    const uint8_t* vertOnSurf,
    const uint8_t* edgeOnSurf,
    const uint8_t* faceOnSurf,
    const CudaVec3* edgeCenters,
    const CudaVec3* edgePoints,
    const CudaVec3* facePoints,
    const CudaVec3* cellPoints,
    CudaVec3* vertexPoints,
    uint32_t vertexCount) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vertexCount) return;

    CudaVec3 edgePointSum{0.0f, 0.0f, 0.0f};
    CudaVec3 boundaryEdgeCenterSum{0.0f, 0.0f, 0.0f};
    CudaVec3 faceSum{0.0f, 0.0f, 0.0f};
    CudaVec3 boundaryFaceSum{0.0f, 0.0f, 0.0f};
    CudaVec3 cellSum{0.0f, 0.0f, 0.0f};
    uint32_t edgeCount = 0;
    uint32_t boundaryEdgeCount = 0;
    uint32_t faceCount = 0;
    uint32_t boundaryFaceCount = 0;
    uint32_t cellCount = 0;

    for (uint32_t p = vertEdgesOffset[v]; p < vertEdgesOffset[v + 1]; ++p) {
        const uint32_t e = decodeIndex(vertEdges[p]);
        edgePointSum = add(edgePointSum, edgePoints[e]);
        ++edgeCount;
        if (edgeOnSurf[e] != 0) {
            boundaryEdgeCenterSum = add(boundaryEdgeCenterSum, edgeCenters[e]);
            ++boundaryEdgeCount;
        }
        for (uint32_t q = edgeFacesOffset[e]; q < edgeFacesOffset[e + 1]; ++q) {
            const uint32_t f = decodeIndex(edgeFaces[q]);
            if (!faceSeenForVertex(v, p, q, f, vertEdgesOffset, vertEdges, edgeFacesOffset, edgeFaces)) {
                faceSum = add(faceSum, facePoints[f]);
                ++faceCount;
                if (faceOnSurf[f] != 0) {
                    boundaryFaceSum = add(boundaryFaceSum, facePoints[f]);
                    ++boundaryFaceCount;
                }
            }
            for (uint32_t r = faceCellsOffset[f]; r < faceCellsOffset[f + 1]; ++r) {
                const uint32_t c = decodeIndex(faceCells[r]);
                if (!cellSeenForVertex(
                        v, p, q, r, c,
                        vertEdgesOffset, vertEdges,
                        edgeFacesOffset, edgeFaces,
                        faceCellsOffset, faceCells)) {
                    cellSum = add(cellSum, cellPoints[c]);
                    ++cellCount;
                }
            }
        }
    }

    if (vertOnSurf[v] != 0 && boundaryFaceCount > 0 && boundaryEdgeCount > 0) {
        const float n = static_cast<float>(boundaryFaceCount);
        const CudaVec3 faceAverage = scale(boundaryFaceSum, 1.0f / boundaryFaceCount);
        const CudaVec3 edgeAverage = scale(boundaryEdgeCenterSum, 1.0f / boundaryEdgeCount);
        vertexPoints[v] = scale(
            add(add(faceAverage, scale(edgeAverage, 2.0f)), scale(verts[v], n - 3.0f)),
            1.0f / n);
        return;
    }

    CudaVec3 sum = verts[v];
    float weight = 1.0f;
    if (edgeCount > 0) {
        sum = add(sum, scale(edgePointSum, 1.0f / edgeCount));
        weight += 1.0f;
    }
    if (faceCount > 0) {
        sum = add(sum, scale(faceSum, 1.0f / faceCount));
        weight += 1.0f;
    }
    if (cellCount > 0) {
        sum = add(sum, scale(cellSum, 1.0f / cellCount));
        weight += 1.0f;
    }
    vertexPoints[v] = scale(sum, 1.0f / weight);
}

__global__ void assembleVerticesKernel(
    const CudaVec3* vertexPoints,
    const CudaVec3* edgePoints,
    const CudaVec3* facePoints,
    const CudaVec3* cellPoints,
    CudaVec3* outVerts,
    uint32_t vertexCount,
    uint32_t edgeCount,
    uint32_t faceCount,
    uint32_t cellCount) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = vertexCount + edgeCount + faceCount + cellCount;
    if (i >= total) return;

    if (i < vertexCount) {
        outVerts[i] = vertexPoints[i];
    } else if (i < vertexCount + edgeCount) {
        outVerts[i] = edgePoints[i - vertexCount];
    } else if (i < vertexCount + edgeCount + faceCount) {
        outVerts[i] = facePoints[i - vertexCount - edgeCount];
    } else {
        outVerts[i] = cellPoints[i - vertexCount - edgeCount - faceCount];
    }
}

__device__ uint32_t findLocalEdgeId(
    const CudaHex& hex,
    uint32_t localA,
    uint32_t localB,
    const CudaEdge* edges,
    const uint32_t* cellFacesOffset,
    const int32_t* cellFaces,
    const uint32_t* faceEdgesOffset,
    const int32_t* faceEdges,
    uint32_t cell) {
    const uint32_t a = hex.v[localA];
    const uint32_t b = hex.v[localB];
    for (uint32_t fp = cellFacesOffset[cell]; fp < cellFacesOffset[cell + 1]; ++fp) {
        const uint32_t f = decodeIndex(cellFaces[fp]);
        for (uint32_t ep = faceEdgesOffset[f]; ep < faceEdgesOffset[f + 1]; ++ep) {
            const uint32_t e = decodeIndex(faceEdges[ep]);
            if (sameUndirectedEdge(edges[e], a, b)) {
                return e;
            }
        }
    }
    return 0;
}

__device__ uint32_t latticePoint(
    const CudaHex& hex,
    uint32_t cell,
    uint32_t x,
    uint32_t y,
    uint32_t z,
    const CudaEdge* edges,
    const uint32_t* cellFacesOffset,
    const int32_t* cellFaces,
    const uint32_t* faceEdgesOffset,
    const int32_t* faceEdges,
    uint32_t vertexCount,
    uint32_t edgeCount,
    uint32_t faceCount) {
    const uint32_t middleCount =
        (x == 1 ? 1u : 0u) + (y == 1 ? 1u : 0u) + (z == 1 ? 1u : 0u);

    if (middleCount == 0) {
        return hex.v[coordToHexVertex(x, y, z)];
    }
    if (middleCount == 1) {
        uint32_t a = 0;
        uint32_t b = 0;
        coordToHexEdgeVerts(x, y, z, a, b);
        return vertexCount + findLocalEdgeId(
            hex, a, b, edges, cellFacesOffset, cellFaces, faceEdgesOffset, faceEdges, cell);
    }
    if (middleCount == 2) {
        const uint32_t localFace = coordToHexFace(x, y, z);
        const uint32_t face = decodeIndex(cellFaces[cellFacesOffset[cell] + localFace]);
        return vertexCount + edgeCount + face;
    }
    return vertexCount + edgeCount + faceCount + cell;
}

__global__ void buildChildCellsKernel(
    const CudaHex* cells,
    const CudaEdge* edges,
    const uint32_t* cellFacesOffset,
    const int32_t* cellFaces,
    const uint32_t* faceEdgesOffset,
    const int32_t* faceEdges,
    CudaHex* outCells,
    uint32_t vertexCount,
    uint32_t edgeCount,
    uint32_t faceCount,
    uint32_t cellCount) {
    const uint32_t outCell = blockIdx.x * blockDim.x + threadIdx.x;
    if (outCell >= cellCount * 8) return;

    const uint32_t cell = outCell / 8;
    const uint32_t child = outCell % 8;
    const uint32_t x = child & 1u;
    const uint32_t y = (child >> 1) & 1u;
    const uint32_t z = (child >> 2) & 1u;
    const CudaHex hex = cells[cell];

    CudaHex result{};
    result.v[0] = latticePoint(hex, cell, x, y, z, edges, cellFacesOffset, cellFaces, faceEdgesOffset, faceEdges, vertexCount, edgeCount, faceCount);
    result.v[1] = latticePoint(hex, cell, x + 1, y, z, edges, cellFacesOffset, cellFaces, faceEdgesOffset, faceEdges, vertexCount, edgeCount, faceCount);
    result.v[2] = latticePoint(hex, cell, x + 1, y + 1, z, edges, cellFacesOffset, cellFaces, faceEdgesOffset, faceEdges, vertexCount, edgeCount, faceCount);
    result.v[3] = latticePoint(hex, cell, x, y + 1, z, edges, cellFacesOffset, cellFaces, faceEdgesOffset, faceEdges, vertexCount, edgeCount, faceCount);
    result.v[4] = latticePoint(hex, cell, x, y, z + 1, edges, cellFacesOffset, cellFaces, faceEdgesOffset, faceEdges, vertexCount, edgeCount, faceCount);
    result.v[5] = latticePoint(hex, cell, x + 1, y, z + 1, edges, cellFacesOffset, cellFaces, faceEdgesOffset, faceEdges, vertexCount, edgeCount, faceCount);
    result.v[6] = latticePoint(hex, cell, x + 1, y + 1, z + 1, edges, cellFacesOffset, cellFaces, faceEdgesOffset, faceEdges, vertexCount, edgeCount, faceCount);
    result.v[7] = latticePoint(hex, cell, x, y + 1, z + 1, edges, cellFacesOffset, cellFaces, faceEdgesOffset, faceEdges, vertexCount, edgeCount, faceCount);
    outCells[outCell] = result;
}

__global__ void localCellsToGlobalKernel(
    CudaHex* cells,
    const uint32_t* localToGlobal,
    uint32_t cellCount) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;

    CudaHex hex = cells[cell];
    for (uint32_t i = 0; i < 8; ++i) {
        hex.v[i] = localToGlobal[hex.v[i]];
    }
    cells[cell] = hex;
}

bool cudaGraphSubdivisionEnabled() {
    const char* value = std::getenv("PROJECTMESH_CUDA_GRAPH_SUBDIV");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

uint32_t cudaGraphMinCellCount() {
    const char* value = std::getenv("PROJECTMESH_CUDA_GRAPH_MIN_CELLS");
    if (value == nullptr || value[0] == '\0') {
        return 100000u;
    }
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value) {
        return 100000u;
    }
    return static_cast<uint32_t>(std::min<unsigned long>(
        parsed,
        std::numeric_limits<uint32_t>::max()));
}

bool shouldUseCudaGraphSubdivision(uint32_t cellCount) {
    return cudaGraphSubdivisionEnabled() && cellCount >= cudaGraphMinCellCount();
}

struct SubdivisionKernelArgs {
    const CudaVec3* deviceVerts = nullptr;
    const CudaVec3* deviceCellPoints = nullptr;
    const CudaHex* deviceCells = nullptr;
    const CudaEdge* deviceEdges = nullptr;
    const uint32_t* deviceVertEdgesOffset = nullptr;
    const uint32_t* deviceEdgeFacesOffset = nullptr;
    const uint32_t* deviceFaceCellsOffset = nullptr;
    const uint32_t* deviceFaceEdgesOffset = nullptr;
    const uint32_t* deviceCellFacesOffset = nullptr;
    const int32_t* deviceVertEdges = nullptr;
    const int32_t* deviceEdgeFaces = nullptr;
    const int32_t* deviceFaceCells = nullptr;
    const int32_t* deviceFaceEdges = nullptr;
    const int32_t* deviceCellFaces = nullptr;
    const uint8_t* deviceVertOnSurf = nullptr;
    const uint8_t* deviceEdgeOnSurf = nullptr;
    const uint8_t* deviceFaceOnSurf = nullptr;
    const uint32_t* deviceLocalToGlobal = nullptr;
    CudaVec3* deviceEdgeCenters = nullptr;
    CudaVec3* deviceFaceCenters = nullptr;
    CudaVec3* deviceFacePoints = nullptr;
    CudaVec3* deviceEdgePoints = nullptr;
    CudaVec3* deviceVertexPoints = nullptr;
    CudaVec3* deviceOutVerts = nullptr;
    CudaHex* deviceOutCells = nullptr;
    uint32_t vertexCount = 0;
    uint32_t edgeCount = 0;
    uint32_t faceCount = 0;
    uint32_t cellCount = 0;
    uint32_t newVertexCount = 0;
    uint32_t newCellCount = 0;
};

void launchPointKernels(const SubdivisionKernelArgs& args, cudaStream_t stream) {
    constexpr uint32_t threads = 256;
    computeEdgeCentersKernel<<<blocksFor(args.edgeCount), threads, 0, stream>>>(
        args.deviceVerts, args.deviceEdges, args.deviceEdgeCenters, args.edgeCount);

    computeFacePointsKernel<<<blocksFor(args.faceCount), threads, 0, stream>>>(
        args.deviceVerts,
        args.deviceEdges,
        args.deviceFaceEdgesOffset,
        args.deviceFaceEdges,
        args.deviceFaceCellsOffset,
        args.deviceFaceCells,
        args.deviceFaceOnSurf,
        args.deviceCellPoints,
        args.deviceFaceCenters,
        args.deviceFacePoints,
        args.faceCount);

    computeEdgePointsKernel<<<blocksFor(args.edgeCount), threads, 0, stream>>>(
        args.deviceEdgeFacesOffset,
        args.deviceEdgeFaces,
        args.deviceFaceCellsOffset,
        args.deviceFaceCells,
        args.deviceFaceOnSurf,
        args.deviceEdgeOnSurf,
        args.deviceEdgeCenters,
        args.deviceFacePoints,
        args.deviceCellPoints,
        args.deviceEdgePoints,
        args.edgeCount);

    computeVertexPointsKernel<<<blocksFor(args.vertexCount), threads, 0, stream>>>(
        args.deviceVerts,
        args.deviceVertEdgesOffset,
        args.deviceVertEdges,
        args.deviceEdgeFacesOffset,
        args.deviceEdgeFaces,
        args.deviceFaceCellsOffset,
        args.deviceFaceCells,
        args.deviceVertOnSurf,
        args.deviceEdgeOnSurf,
        args.deviceFaceOnSurf,
        args.deviceEdgeCenters,
        args.deviceEdgePoints,
        args.deviceFacePoints,
        args.deviceCellPoints,
        args.deviceVertexPoints,
        args.vertexCount);

    assembleVerticesKernel<<<blocksFor(args.newVertexCount), threads, 0, stream>>>(
        args.deviceVertexPoints,
        args.deviceEdgePoints,
        args.deviceFacePoints,
        args.deviceCellPoints,
        args.deviceOutVerts,
        args.vertexCount,
        args.edgeCount,
        args.faceCount,
        args.cellCount);
}

template <std::size_t N>
cudaGraphNode_t addKernelNode(cudaGraph_t graph,
                              const std::vector<cudaGraphNode_t>& dependencies,
                              const void* kernel,
                              uint32_t itemCount,
                              std::array<void*, N>& kernelArgs,
                              const char* name) {
    cudaKernelNodeParams params{};
    params.func = const_cast<void*>(kernel);
    params.gridDim = dim3(blocksFor(itemCount), 1, 1);
    params.blockDim = dim3(256, 1, 1);
    params.sharedMemBytes = 0;
    params.kernelParams = kernelArgs.data();

    cudaGraphNode_t node = nullptr;
    checkCuda(cudaGraphAddKernelNode(
                  &node,
                  graph,
                  dependencies.empty() ? nullptr : dependencies.data(),
                  dependencies.size(),
                  &params),
              name);
    return node;
}

template <std::size_t N>
cudaKernelNodeParams makeKernelParams(const void* kernel,
                                      uint32_t itemCount,
                                      std::array<void*, N>& kernelArgs) {
    cudaKernelNodeParams params{};
    params.func = const_cast<void*>(kernel);
    params.gridDim = dim3(blocksFor(itemCount), 1, 1);
    params.blockDim = dim3(256, 1, 1);
    params.sharedMemBytes = 0;
    params.kernelParams = kernelArgs.data();
    return params;
}

template <std::size_t N>
cudaError_t setKernelNodeParams(cudaGraphExec_t exec,
                                cudaGraphNode_t node,
                                const void* kernel,
                                uint32_t itemCount,
                                std::array<void*, N>& kernelArgs) {
    cudaKernelNodeParams params = makeKernelParams(kernel, itemCount, kernelArgs);
    return cudaGraphExecKernelNodeSetParams(exec, node, &params);
}

struct PointGraphExecCache {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t edgeCenterNode = nullptr;
    cudaGraphNode_t facePointNode = nullptr;
    cudaGraphNode_t edgePointNode = nullptr;
    cudaGraphNode_t vertexPointNode = nullptr;
    cudaGraphNode_t assembleNode = nullptr;

    ~PointGraphExecCache() {
        reset();
    }

    void reset() {
        if (exec != nullptr) {
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
        edgeCenterNode = nullptr;
        facePointNode = nullptr;
        edgePointNode = nullptr;
        vertexPointNode = nullptr;
        assembleNode = nullptr;
    }

    void instantiate(const SubdivisionKernelArgs& args) {
        reset();
        checkCuda(cudaGraphCreate(&graph, 0), "cudaGraphCreate subdivision point");
        std::array<void*, 4> edgeCenterArgs{
            const_cast<CudaVec3**>(&args.deviceVerts),
            const_cast<CudaEdge**>(&args.deviceEdges),
            const_cast<CudaVec3**>(&args.deviceEdgeCenters),
            &const_cast<SubdivisionKernelArgs&>(args).edgeCount,
        };
        edgeCenterNode = addKernelNode(
            graph, {}, reinterpret_cast<const void*>(computeEdgeCentersKernel),
            args.edgeCount, edgeCenterArgs, "cudaGraph add computeEdgeCentersKernel");

        std::array<void*, 11> facePointArgs{
            const_cast<CudaVec3**>(&args.deviceVerts),
            const_cast<CudaEdge**>(&args.deviceEdges),
            const_cast<uint32_t**>(&args.deviceFaceEdgesOffset),
            const_cast<int32_t**>(&args.deviceFaceEdges),
            const_cast<uint32_t**>(&args.deviceFaceCellsOffset),
            const_cast<int32_t**>(&args.deviceFaceCells),
            const_cast<uint8_t**>(&args.deviceFaceOnSurf),
            const_cast<CudaVec3**>(&args.deviceCellPoints),
            const_cast<CudaVec3**>(&args.deviceFaceCenters),
            const_cast<CudaVec3**>(&args.deviceFacePoints),
            &const_cast<SubdivisionKernelArgs&>(args).faceCount,
        };
        facePointNode = addKernelNode(
            graph, {}, reinterpret_cast<const void*>(computeFacePointsKernel),
            args.faceCount, facePointArgs, "cudaGraph add computeFacePointsKernel");

        std::array<void*, 11> edgePointArgs{
            const_cast<uint32_t**>(&args.deviceEdgeFacesOffset),
            const_cast<int32_t**>(&args.deviceEdgeFaces),
            const_cast<uint32_t**>(&args.deviceFaceCellsOffset),
            const_cast<int32_t**>(&args.deviceFaceCells),
            const_cast<uint8_t**>(&args.deviceFaceOnSurf),
            const_cast<uint8_t**>(&args.deviceEdgeOnSurf),
            const_cast<CudaVec3**>(&args.deviceEdgeCenters),
            const_cast<CudaVec3**>(&args.deviceFacePoints),
            const_cast<CudaVec3**>(&args.deviceCellPoints),
            const_cast<CudaVec3**>(&args.deviceEdgePoints),
            &const_cast<SubdivisionKernelArgs&>(args).edgeCount,
        };
        edgePointNode = addKernelNode(
            graph, {edgeCenterNode, facePointNode}, reinterpret_cast<const void*>(computeEdgePointsKernel),
            args.edgeCount, edgePointArgs, "cudaGraph add computeEdgePointsKernel");

        std::array<void*, 16> vertexPointArgs{
            const_cast<CudaVec3**>(&args.deviceVerts),
            const_cast<uint32_t**>(&args.deviceVertEdgesOffset),
            const_cast<int32_t**>(&args.deviceVertEdges),
            const_cast<uint32_t**>(&args.deviceEdgeFacesOffset),
            const_cast<int32_t**>(&args.deviceEdgeFaces),
            const_cast<uint32_t**>(&args.deviceFaceCellsOffset),
            const_cast<int32_t**>(&args.deviceFaceCells),
            const_cast<uint8_t**>(&args.deviceVertOnSurf),
            const_cast<uint8_t**>(&args.deviceEdgeOnSurf),
            const_cast<uint8_t**>(&args.deviceFaceOnSurf),
            const_cast<CudaVec3**>(&args.deviceEdgeCenters),
            const_cast<CudaVec3**>(&args.deviceEdgePoints),
            const_cast<CudaVec3**>(&args.deviceFacePoints),
            const_cast<CudaVec3**>(&args.deviceCellPoints),
            const_cast<CudaVec3**>(&args.deviceVertexPoints),
            &const_cast<SubdivisionKernelArgs&>(args).vertexCount,
        };
        vertexPointNode = addKernelNode(
            graph, {edgeCenterNode, facePointNode, edgePointNode},
            reinterpret_cast<const void*>(computeVertexPointsKernel),
            args.vertexCount, vertexPointArgs, "cudaGraph add computeVertexPointsKernel");

        std::array<void*, 9> assembleArgs{
            const_cast<CudaVec3**>(&args.deviceVertexPoints),
            const_cast<CudaVec3**>(&args.deviceEdgePoints),
            const_cast<CudaVec3**>(&args.deviceFacePoints),
            const_cast<CudaVec3**>(&args.deviceCellPoints),
            const_cast<CudaVec3**>(&args.deviceOutVerts),
            &const_cast<SubdivisionKernelArgs&>(args).vertexCount,
            &const_cast<SubdivisionKernelArgs&>(args).edgeCount,
            &const_cast<SubdivisionKernelArgs&>(args).faceCount,
            &const_cast<SubdivisionKernelArgs&>(args).cellCount,
        };
        assembleNode = addKernelNode(
            graph, {vertexPointNode}, reinterpret_cast<const void*>(assembleVerticesKernel),
            args.newVertexCount, assembleArgs, "cudaGraph add assembleVerticesKernel");

        checkCuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
                  "cudaGraphInstantiate subdivision point");
    }

    cudaError_t update(const SubdivisionKernelArgs& args) {
        std::array<void*, 4> edgeCenterArgs{
            const_cast<CudaVec3**>(&args.deviceVerts),
            const_cast<CudaEdge**>(&args.deviceEdges),
            const_cast<CudaVec3**>(&args.deviceEdgeCenters),
            &const_cast<SubdivisionKernelArgs&>(args).edgeCount,
        };
        cudaError_t error = setKernelNodeParams(
            exec, edgeCenterNode, reinterpret_cast<const void*>(computeEdgeCentersKernel),
            args.edgeCount, edgeCenterArgs);
        if (error != cudaSuccess) return error;

        std::array<void*, 11> facePointArgs{
            const_cast<CudaVec3**>(&args.deviceVerts),
            const_cast<CudaEdge**>(&args.deviceEdges),
            const_cast<uint32_t**>(&args.deviceFaceEdgesOffset),
            const_cast<int32_t**>(&args.deviceFaceEdges),
            const_cast<uint32_t**>(&args.deviceFaceCellsOffset),
            const_cast<int32_t**>(&args.deviceFaceCells),
            const_cast<uint8_t**>(&args.deviceFaceOnSurf),
            const_cast<CudaVec3**>(&args.deviceCellPoints),
            const_cast<CudaVec3**>(&args.deviceFaceCenters),
            const_cast<CudaVec3**>(&args.deviceFacePoints),
            &const_cast<SubdivisionKernelArgs&>(args).faceCount,
        };
        error = setKernelNodeParams(
            exec, facePointNode, reinterpret_cast<const void*>(computeFacePointsKernel),
            args.faceCount, facePointArgs);
        if (error != cudaSuccess) return error;

        std::array<void*, 11> edgePointArgs{
            const_cast<uint32_t**>(&args.deviceEdgeFacesOffset),
            const_cast<int32_t**>(&args.deviceEdgeFaces),
            const_cast<uint32_t**>(&args.deviceFaceCellsOffset),
            const_cast<int32_t**>(&args.deviceFaceCells),
            const_cast<uint8_t**>(&args.deviceFaceOnSurf),
            const_cast<uint8_t**>(&args.deviceEdgeOnSurf),
            const_cast<CudaVec3**>(&args.deviceEdgeCenters),
            const_cast<CudaVec3**>(&args.deviceFacePoints),
            const_cast<CudaVec3**>(&args.deviceCellPoints),
            const_cast<CudaVec3**>(&args.deviceEdgePoints),
            &const_cast<SubdivisionKernelArgs&>(args).edgeCount,
        };
        error = setKernelNodeParams(
            exec, edgePointNode, reinterpret_cast<const void*>(computeEdgePointsKernel),
            args.edgeCount, edgePointArgs);
        if (error != cudaSuccess) return error;

        std::array<void*, 16> vertexPointArgs{
            const_cast<CudaVec3**>(&args.deviceVerts),
            const_cast<uint32_t**>(&args.deviceVertEdgesOffset),
            const_cast<int32_t**>(&args.deviceVertEdges),
            const_cast<uint32_t**>(&args.deviceEdgeFacesOffset),
            const_cast<int32_t**>(&args.deviceEdgeFaces),
            const_cast<uint32_t**>(&args.deviceFaceCellsOffset),
            const_cast<int32_t**>(&args.deviceFaceCells),
            const_cast<uint8_t**>(&args.deviceVertOnSurf),
            const_cast<uint8_t**>(&args.deviceEdgeOnSurf),
            const_cast<uint8_t**>(&args.deviceFaceOnSurf),
            const_cast<CudaVec3**>(&args.deviceEdgeCenters),
            const_cast<CudaVec3**>(&args.deviceEdgePoints),
            const_cast<CudaVec3**>(&args.deviceFacePoints),
            const_cast<CudaVec3**>(&args.deviceCellPoints),
            const_cast<CudaVec3**>(&args.deviceVertexPoints),
            &const_cast<SubdivisionKernelArgs&>(args).vertexCount,
        };
        error = setKernelNodeParams(
            exec, vertexPointNode, reinterpret_cast<const void*>(computeVertexPointsKernel),
            args.vertexCount, vertexPointArgs);
        if (error != cudaSuccess) return error;

        std::array<void*, 9> assembleArgs{
            const_cast<CudaVec3**>(&args.deviceVertexPoints),
            const_cast<CudaVec3**>(&args.deviceEdgePoints),
            const_cast<CudaVec3**>(&args.deviceFacePoints),
            const_cast<CudaVec3**>(&args.deviceCellPoints),
            const_cast<CudaVec3**>(&args.deviceOutVerts),
            &const_cast<SubdivisionKernelArgs&>(args).vertexCount,
            &const_cast<SubdivisionKernelArgs&>(args).edgeCount,
            &const_cast<SubdivisionKernelArgs&>(args).faceCount,
            &const_cast<SubdivisionKernelArgs&>(args).cellCount,
        };
        return setKernelNodeParams(
            exec, assembleNode, reinterpret_cast<const void*>(assembleVerticesKernel),
            args.newVertexCount, assembleArgs);
    }

    void launch(const SubdivisionKernelArgs& args) {
        if (exec == nullptr) {
            instantiate(args);
        } else {
            const cudaError_t updateError = update(args);
            if (updateError != cudaSuccess) {
                reset();
                instantiate(args);
            }
        }
        checkCuda(cudaGraphLaunch(exec, 0), "cudaGraphLaunch subdivision point");
        checkCuda(cudaStreamSynchronize(0), "CUDA graph subdivision point");
    }
};

struct TopologyGraphExecCache {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t childCellNode = nullptr;
    cudaGraphNode_t localToGlobalNode = nullptr;
    bool hasLocalToGlobal = false;

    ~TopologyGraphExecCache() {
        reset();
    }

    void reset() {
        if (exec != nullptr) {
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
        childCellNode = nullptr;
        localToGlobalNode = nullptr;
        hasLocalToGlobal = false;
    }

    void instantiate(const SubdivisionKernelArgs& args) {
        reset();
        hasLocalToGlobal = args.deviceLocalToGlobal != nullptr;
        checkCuda(cudaGraphCreate(&graph, 0), "cudaGraphCreate subdivision topology");
        std::array<void*, 11> childCellArgs{
            const_cast<CudaHex**>(&args.deviceCells),
            const_cast<CudaEdge**>(&args.deviceEdges),
            const_cast<uint32_t**>(&args.deviceCellFacesOffset),
            const_cast<int32_t**>(&args.deviceCellFaces),
            const_cast<uint32_t**>(&args.deviceFaceEdgesOffset),
            const_cast<int32_t**>(&args.deviceFaceEdges),
            const_cast<CudaHex**>(&args.deviceOutCells),
            &const_cast<SubdivisionKernelArgs&>(args).vertexCount,
            &const_cast<SubdivisionKernelArgs&>(args).edgeCount,
            &const_cast<SubdivisionKernelArgs&>(args).faceCount,
            &const_cast<SubdivisionKernelArgs&>(args).cellCount,
        };
        childCellNode = addKernelNode(
            graph, {}, reinterpret_cast<const void*>(buildChildCellsKernel),
            args.newCellCount, childCellArgs, "cudaGraph add buildChildCellsKernel");

        if (args.deviceLocalToGlobal != nullptr) {
            std::array<void*, 3> localToGlobalArgs{
                const_cast<CudaHex**>(&args.deviceOutCells),
                const_cast<uint32_t**>(&args.deviceLocalToGlobal),
                &const_cast<SubdivisionKernelArgs&>(args).newCellCount,
            };
            localToGlobalNode = addKernelNode(
                graph, {childCellNode}, reinterpret_cast<const void*>(localCellsToGlobalKernel),
                args.newCellCount, localToGlobalArgs, "cudaGraph add localCellsToGlobalKernel");
        }

        checkCuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
                  "cudaGraphInstantiate subdivision topology");
    }

    cudaError_t update(const SubdivisionKernelArgs& args) {
        if (hasLocalToGlobal != (args.deviceLocalToGlobal != nullptr)) {
            return cudaErrorGraphExecUpdateFailure;
        }

        std::array<void*, 11> childCellArgs{
            const_cast<CudaHex**>(&args.deviceCells),
            const_cast<CudaEdge**>(&args.deviceEdges),
            const_cast<uint32_t**>(&args.deviceCellFacesOffset),
            const_cast<int32_t**>(&args.deviceCellFaces),
            const_cast<uint32_t**>(&args.deviceFaceEdgesOffset),
            const_cast<int32_t**>(&args.deviceFaceEdges),
            const_cast<CudaHex**>(&args.deviceOutCells),
            &const_cast<SubdivisionKernelArgs&>(args).vertexCount,
            &const_cast<SubdivisionKernelArgs&>(args).edgeCount,
            &const_cast<SubdivisionKernelArgs&>(args).faceCount,
            &const_cast<SubdivisionKernelArgs&>(args).cellCount,
        };
        cudaError_t error = setKernelNodeParams(
            exec, childCellNode, reinterpret_cast<const void*>(buildChildCellsKernel),
            args.newCellCount, childCellArgs);
        if (error != cudaSuccess || !hasLocalToGlobal) {
            return error;
        }

        std::array<void*, 3> localToGlobalArgs{
            const_cast<CudaHex**>(&args.deviceOutCells),
            const_cast<uint32_t**>(&args.deviceLocalToGlobal),
            &const_cast<SubdivisionKernelArgs&>(args).newCellCount,
        };
        return setKernelNodeParams(
            exec, localToGlobalNode, reinterpret_cast<const void*>(localCellsToGlobalKernel),
            args.newCellCount, localToGlobalArgs);
    }

    void launch(const SubdivisionKernelArgs& args) {
        if (exec == nullptr || hasLocalToGlobal != (args.deviceLocalToGlobal != nullptr)) {
            instantiate(args);
        } else {
            const cudaError_t updateError = update(args);
            if (updateError != cudaSuccess) {
                reset();
                instantiate(args);
            }
        }
        checkCuda(cudaGraphLaunch(exec, 0), "cudaGraphLaunch subdivision topology");
        checkCuda(cudaStreamSynchronize(0), "CUDA graph subdivision topology");
    }
};

void launchPointGraph(const SubdivisionKernelArgs& args) {
    thread_local PointGraphExecCache cache;
    cache.launch(args);
}

void launchTopologyGraph(const SubdivisionKernelArgs& args) {
    thread_local TopologyGraphExecCache cache;
    cache.launch(args);
}

void launchTopologyKernels(const SubdivisionKernelArgs& args, cudaStream_t stream) {
    constexpr uint32_t threads = 256;
    buildChildCellsKernel<<<blocksFor(args.newCellCount), threads, 0, stream>>>(
        args.deviceCells,
        args.deviceEdges,
        args.deviceCellFacesOffset,
        args.deviceCellFaces,
        args.deviceFaceEdgesOffset,
        args.deviceFaceEdges,
        args.deviceOutCells,
        args.vertexCount,
        args.edgeCount,
        args.faceCount,
        args.cellCount);
    if (args.deviceLocalToGlobal != nullptr) {
        localCellsToGlobalKernel<<<blocksFor(args.newCellCount), threads, 0, stream>>>(
            args.deviceOutCells,
            args.deviceLocalToGlobal,
            args.newCellCount);
    }
}

void runPointStage(const SubdivisionKernelArgs& args, bool useGraph) {
    if (!useGraph) {
        launchPointKernels(args, 0);
        checkCuda(cudaGetLastError(), "CUDA subdivision point launch");
        checkCuda(cudaStreamSynchronize(0), "CUDA subdivision point sync");
        return;
    }
    launchPointGraph(args);
}

void runTopologyStage(const SubdivisionKernelArgs& args, bool useGraph) {
    if (!useGraph) {
        launchTopologyKernels(args, 0);
        checkCuda(cudaGetLastError(), "CUDA subdivision topology launch");
        checkCuda(cudaStreamSynchronize(0), "CUDA subdivision topology sync");
        return;
    }
    launchTopologyGraph(args);
}

MeshBlockSubdivisionResult catmullClarkSubdivideCudaRawDeviceResident(
    const MeshBlock& block,
    const MeshBlockDeviceConnectivity& cache,
    const std::vector<uint32_t>* localToGlobal,
    MeshBlockSubdivisionTiming* timing) {
    MeshBlockSubdivisionTiming localTiming;
    const auto totalBegin = std::chrono::steady_clock::now();

    const uint32_t vertexCount = cache.vertexCount;
    const uint32_t edgeCount = cache.edgeCount;
    const uint32_t faceCount = cache.faceCount;
    const uint32_t cellCount = cache.cellCount;
    const uint32_t newVertexCount = vertexCount + edgeCount + faceCount + cellCount;
    const uint32_t newCellCount = cellCount * 8;

    CudaVec3* deviceEdgeCenters = nullptr;
    CudaVec3* deviceFaceCenters = nullptr;
    CudaVec3* deviceFacePoints = nullptr;
    CudaVec3* deviceEdgePoints = nullptr;
    CudaVec3* deviceVertexPoints = nullptr;
    CudaVec3* deviceOutVerts = nullptr;
    CudaHex* deviceOutCells = nullptr;
    uint32_t* deviceLocalToGlobal = nullptr;

    try {
        const CudaVec3* deviceVerts = thrust::raw_pointer_cast(cache.verts.data());
        const CudaVec3* deviceCellPoints = thrust::raw_pointer_cast(cache.cellCentroids.data());
        const CudaHex* deviceCells = thrust::raw_pointer_cast(cache.cells.data());
        const CudaEdge* deviceEdges = thrust::raw_pointer_cast(cache.edgeVerts.data());
        const uint32_t* deviceVertEdgesOffset = thrust::raw_pointer_cast(cache.vertEdgesOffset.data());
        const uint32_t* deviceEdgeFacesOffset = thrust::raw_pointer_cast(cache.edgeFacesOffset.data());
        const uint32_t* deviceFaceCellsOffset = thrust::raw_pointer_cast(cache.faceCellsOffset.data());
        const uint32_t* deviceFaceEdgesOffset = thrust::raw_pointer_cast(cache.faceEdgesOffset.data());
        const uint32_t* deviceCellFacesOffset = thrust::raw_pointer_cast(cache.cellFacesOffset.data());
        const int32_t* deviceVertEdges = thrust::raw_pointer_cast(cache.vertEdges.data());
        const int32_t* deviceEdgeFaces = thrust::raw_pointer_cast(cache.edgeFaces.data());
        const int32_t* deviceFaceCells = thrust::raw_pointer_cast(cache.faceCells.data());
        const int32_t* deviceFaceEdges = thrust::raw_pointer_cast(cache.faceEdges.data());
        const int32_t* deviceCellFaces = thrust::raw_pointer_cast(cache.cellFaces.data());
        const uint8_t* deviceVertOnSurf = thrust::raw_pointer_cast(cache.vertOnSurf.data());
        const uint8_t* deviceEdgeOnSurf = thrust::raw_pointer_cast(cache.edgeOnSurf.data());
        const uint8_t* deviceFaceOnSurf = thrust::raw_pointer_cast(cache.faceOnSurf.data());

        checkCuda(cudaMalloc(&deviceEdgeCenters, edgeCount * sizeof(CudaVec3)), "cudaMalloc edge centers");
        checkCuda(cudaMalloc(&deviceFaceCenters, faceCount * sizeof(CudaVec3)), "cudaMalloc face centers");
        checkCuda(cudaMalloc(&deviceFacePoints, faceCount * sizeof(CudaVec3)), "cudaMalloc face points");
        checkCuda(cudaMalloc(&deviceEdgePoints, edgeCount * sizeof(CudaVec3)), "cudaMalloc edge points");
        checkCuda(cudaMalloc(&deviceVertexPoints, vertexCount * sizeof(CudaVec3)), "cudaMalloc vertex points");
        checkCuda(cudaMalloc(&deviceOutVerts, newVertexCount * sizeof(CudaVec3)), "cudaMalloc output vertices");
        checkCuda(cudaMalloc(&deviceOutCells, newCellCount * sizeof(CudaHex)), "cudaMalloc output cells");
        if (localToGlobal != nullptr) {
            if (localToGlobal->size() != newVertexCount) {
                throw std::runtime_error("localToGlobal size does not match CUDA subdivision vertex count");
            }
            checkCuda(cudaMalloc(&deviceLocalToGlobal, localToGlobal->size() * sizeof(uint32_t)),
                      "cudaMalloc localToGlobal");
            checkCuda(cudaMemcpy(
                          deviceLocalToGlobal,
                          localToGlobal->data(),
                          localToGlobal->size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice),
                      "cudaMemcpy localToGlobal");
        }

        const bool useCudaGraph = shouldUseCudaGraphSubdivision(cellCount);
        SubdivisionKernelArgs kernelArgs;
        kernelArgs.deviceVerts = deviceVerts;
        kernelArgs.deviceCellPoints = deviceCellPoints;
        kernelArgs.deviceCells = deviceCells;
        kernelArgs.deviceEdges = deviceEdges;
        kernelArgs.deviceVertEdgesOffset = deviceVertEdgesOffset;
        kernelArgs.deviceEdgeFacesOffset = deviceEdgeFacesOffset;
        kernelArgs.deviceFaceCellsOffset = deviceFaceCellsOffset;
        kernelArgs.deviceFaceEdgesOffset = deviceFaceEdgesOffset;
        kernelArgs.deviceCellFacesOffset = deviceCellFacesOffset;
        kernelArgs.deviceVertEdges = deviceVertEdges;
        kernelArgs.deviceEdgeFaces = deviceEdgeFaces;
        kernelArgs.deviceFaceCells = deviceFaceCells;
        kernelArgs.deviceFaceEdges = deviceFaceEdges;
        kernelArgs.deviceCellFaces = deviceCellFaces;
        kernelArgs.deviceVertOnSurf = deviceVertOnSurf;
        kernelArgs.deviceEdgeOnSurf = deviceEdgeOnSurf;
        kernelArgs.deviceFaceOnSurf = deviceFaceOnSurf;
        kernelArgs.deviceLocalToGlobal = deviceLocalToGlobal;
        kernelArgs.deviceEdgeCenters = deviceEdgeCenters;
        kernelArgs.deviceFaceCenters = deviceFaceCenters;
        kernelArgs.deviceFacePoints = deviceFacePoints;
        kernelArgs.deviceEdgePoints = deviceEdgePoints;
        kernelArgs.deviceVertexPoints = deviceVertexPoints;
        kernelArgs.deviceOutVerts = deviceOutVerts;
        kernelArgs.deviceOutCells = deviceOutCells;
        kernelArgs.vertexCount = vertexCount;
        kernelArgs.edgeCount = edgeCount;
        kernelArgs.faceCount = faceCount;
        kernelArgs.cellCount = cellCount;
        kernelArgs.newVertexCount = newVertexCount;
        kernelArgs.newCellCount = newCellCount;

        const auto pointBegin = std::chrono::steady_clock::now();
        localTiming.pointComputeBeginTime = pointBegin;

        runPointStage(kernelArgs, useCudaGraph);
        const auto pointEnd = std::chrono::steady_clock::now();
        localTiming.pointComputeEndTime = pointEnd;
        localTiming.pointComputeMs = elapsedMs(pointBegin, pointEnd);

        const auto topologyBegin = std::chrono::steady_clock::now();
        runTopologyStage(kernelArgs, useCudaGraph);
        const auto topologyEnd = std::chrono::steady_clock::now();
        localTiming.childTopologyMs = elapsedMs(topologyBegin, topologyEnd);

        const auto downloadBegin = std::chrono::steady_clock::now();
        std::vector<CudaVec3> hostOutVerts(newVertexCount);
        std::vector<CudaHex> hostOutCells(newCellCount);
        checkCuda(cudaMemcpy(
                      hostOutVerts.data(),
                      deviceOutVerts,
                      hostOutVerts.size() * sizeof(CudaVec3),
                      cudaMemcpyDeviceToHost),
                  "cudaMemcpy output vertices");
        checkCuda(cudaMemcpy(
                      hostOutCells.data(),
                      deviceOutCells,
                      hostOutCells.size() * sizeof(CudaHex),
                      cudaMemcpyDeviceToHost),
                  "cudaMemcpy output cells");
        const auto downloadEnd = std::chrono::steady_clock::now();
        localTiming.gpuDownloadMs = elapsedMs(downloadBegin, downloadEnd);

        MeshBlockSubdivisionResult result;
        result.verts = toHostVec3(hostOutVerts);
        result.cells = toHostHex(hostOutCells);
        result.coreCellCount = static_cast<uint32_t>(
            std::min<std::size_t>(std::size_t(block.coreCellCount) * 8, result.cells.size()));
        localTiming.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
        if (timing != nullptr) {
            *timing = localTiming;
        }

        cudaFree(deviceOutCells);
        cudaFree(deviceLocalToGlobal);
        cudaFree(deviceOutVerts);
        cudaFree(deviceVertexPoints);
        cudaFree(deviceEdgePoints);
        cudaFree(deviceFacePoints);
        cudaFree(deviceFaceCenters);
        cudaFree(deviceEdgeCenters);
        return result;
    } catch (...) {
        cudaFree(deviceOutCells);
        cudaFree(deviceLocalToGlobal);
        cudaFree(deviceOutVerts);
        cudaFree(deviceVertexPoints);
        cudaFree(deviceEdgePoints);
        cudaFree(deviceFacePoints);
        cudaFree(deviceFaceCenters);
        cudaFree(deviceEdgeCenters);
        throw;
    }
}

} // namespace

MeshBlockSubdivisionResult catmullClarkSubdivideCudaRawImpl(
    const MeshBlock& block,
    const std::vector<uint32_t>* localToGlobal,
    MeshBlockSubdivisionTiming* timing) {
    MeshBlockSubdivisionTiming localTiming;
    const auto totalBegin = std::chrono::steady_clock::now();

    if (block.vertsPos.empty() || block.cellVerts.empty()) {
        if (timing != nullptr) {
            *timing = localTiming;
        }
        return {};
    }
    if (block.cellCentroids.size() != block.cellVerts.size()) {
        throw std::runtime_error("MeshBlock CUDA subdivision requires per-cell centroids");
    }
    if (block.deviceConnectivity &&
        block.deviceConnectivity->vertexCount == block.vertsPos.size() &&
        block.deviceConnectivity->cellCount == block.cellVerts.size()) {
        return catmullClarkSubdivideCudaRawDeviceResident(
            block, *block.deviceConnectivity, localToGlobal, timing);
    }

    const uint32_t vertexCount = static_cast<uint32_t>(block.vertsPos.size());
    const uint32_t edgeCount = static_cast<uint32_t>(block.edgeVerts.size());
    const uint32_t faceCount =
        static_cast<uint32_t>(block.faceEdgesOffset.empty() ? 0 : block.faceEdgesOffset.size() - 1);
    const uint32_t cellCount = static_cast<uint32_t>(block.cellVerts.size());
    const uint32_t newVertexCount = vertexCount + edgeCount + faceCount + cellCount;
    const uint32_t newCellCount = cellCount * 8;

    const std::vector<CudaVec3> hostVerts = toCudaVec3(block.vertsPos);
    const std::vector<CudaVec3> hostCellPoints = toCudaVec3(block.cellCentroids);
    const std::vector<CudaHex> hostCells = toCudaHex(block.cellVerts);
    const std::vector<CudaEdge> hostEdges = toCudaEdges(block.edgeVerts);
    const std::vector<uint8_t> hostVertOnSurf = toBytes(block.vertOnSurf);
    const std::vector<uint8_t> hostEdgeOnSurf = toBytes(block.edgeOnSurf);
    const std::vector<uint8_t> hostFaceOnSurf = toBytes(block.faceOnSurf);

    CudaVec3* deviceVerts = nullptr;
    CudaVec3* deviceCellPoints = nullptr;
    CudaVec3* deviceEdgeCenters = nullptr;
    CudaVec3* deviceFaceCenters = nullptr;
    CudaVec3* deviceFacePoints = nullptr;
    CudaVec3* deviceEdgePoints = nullptr;
    CudaVec3* deviceVertexPoints = nullptr;
    CudaVec3* deviceOutVerts = nullptr;
    CudaHex* deviceCells = nullptr;
    CudaHex* deviceOutCells = nullptr;
    CudaEdge* deviceEdges = nullptr;
    uint32_t* deviceVertEdgesOffset = nullptr;
    uint32_t* deviceEdgeFacesOffset = nullptr;
    uint32_t* deviceFaceCellsOffset = nullptr;
    uint32_t* deviceFaceEdgesOffset = nullptr;
    uint32_t* deviceCellFacesOffset = nullptr;
    int32_t* deviceVertEdges = nullptr;
    int32_t* deviceEdgeFaces = nullptr;
    int32_t* deviceFaceCells = nullptr;
    int32_t* deviceFaceEdges = nullptr;
    int32_t* deviceCellFaces = nullptr;
    uint8_t* deviceVertOnSurf = nullptr;
    uint8_t* deviceEdgeOnSurf = nullptr;
    uint8_t* deviceFaceOnSurf = nullptr;
    uint32_t* deviceLocalToGlobal = nullptr;

    try {
        deviceVerts = copyToDevice(hostVerts, "cudaMemcpy verts");
        deviceCellPoints = copyToDevice(hostCellPoints, "cudaMemcpy cell points");
        deviceCells = copyToDevice(hostCells, "cudaMemcpy cells");
        deviceEdges = copyToDevice(hostEdges, "cudaMemcpy edges");
        deviceVertEdgesOffset = copyToDevice(block.vertEdgesOffset, "cudaMemcpy vertEdgesOffset");
        deviceEdgeFacesOffset = copyToDevice(block.edgeFacesOffset, "cudaMemcpy edgeFacesOffset");
        deviceFaceCellsOffset = copyToDevice(block.faceCellsOffset, "cudaMemcpy faceCellsOffset");
        deviceFaceEdgesOffset = copyToDevice(block.faceEdgesOffset, "cudaMemcpy faceEdgesOffset");
        deviceCellFacesOffset = copyToDevice(block.cellFacesOffset, "cudaMemcpy cellFacesOffset");
        deviceVertEdges = copyToDevice(block.vertEdges, "cudaMemcpy vertEdges");
        deviceEdgeFaces = copyToDevice(block.edgeFaces, "cudaMemcpy edgeFaces");
        deviceFaceCells = copyToDevice(block.faceCells, "cudaMemcpy faceCells");
        deviceFaceEdges = copyToDevice(block.faceEdges, "cudaMemcpy faceEdges");
        deviceCellFaces = copyToDevice(block.cellFaces, "cudaMemcpy cellFaces");
        deviceVertOnSurf = copyToDevice(hostVertOnSurf, "cudaMemcpy vertOnSurf");
        deviceEdgeOnSurf = copyToDevice(hostEdgeOnSurf, "cudaMemcpy edgeOnSurf");
        deviceFaceOnSurf = copyToDevice(hostFaceOnSurf, "cudaMemcpy faceOnSurf");

        checkCuda(cudaMalloc(&deviceEdgeCenters, edgeCount * sizeof(CudaVec3)), "cudaMalloc edge centers");
        checkCuda(cudaMalloc(&deviceFaceCenters, faceCount * sizeof(CudaVec3)), "cudaMalloc face centers");
        checkCuda(cudaMalloc(&deviceFacePoints, faceCount * sizeof(CudaVec3)), "cudaMalloc face points");
        checkCuda(cudaMalloc(&deviceEdgePoints, edgeCount * sizeof(CudaVec3)), "cudaMalloc edge points");
        checkCuda(cudaMalloc(&deviceVertexPoints, vertexCount * sizeof(CudaVec3)), "cudaMalloc vertex points");
        checkCuda(cudaMalloc(&deviceOutVerts, newVertexCount * sizeof(CudaVec3)), "cudaMalloc output vertices");
        checkCuda(cudaMalloc(&deviceOutCells, newCellCount * sizeof(CudaHex)), "cudaMalloc output cells");
        if (localToGlobal != nullptr) {
            if (localToGlobal->size() != newVertexCount) {
                throw std::runtime_error("localToGlobal size does not match CUDA subdivision vertex count");
            }
            checkCuda(cudaMalloc(&deviceLocalToGlobal, localToGlobal->size() * sizeof(uint32_t)),
                      "cudaMalloc localToGlobal");
            checkCuda(cudaMemcpy(
                          deviceLocalToGlobal,
                          localToGlobal->data(),
                          localToGlobal->size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice),
                      "cudaMemcpy localToGlobal");
        }

        const bool useCudaGraph = shouldUseCudaGraphSubdivision(cellCount);
        SubdivisionKernelArgs kernelArgs;
        kernelArgs.deviceVerts = deviceVerts;
        kernelArgs.deviceCellPoints = deviceCellPoints;
        kernelArgs.deviceCells = deviceCells;
        kernelArgs.deviceEdges = deviceEdges;
        kernelArgs.deviceVertEdgesOffset = deviceVertEdgesOffset;
        kernelArgs.deviceEdgeFacesOffset = deviceEdgeFacesOffset;
        kernelArgs.deviceFaceCellsOffset = deviceFaceCellsOffset;
        kernelArgs.deviceFaceEdgesOffset = deviceFaceEdgesOffset;
        kernelArgs.deviceCellFacesOffset = deviceCellFacesOffset;
        kernelArgs.deviceVertEdges = deviceVertEdges;
        kernelArgs.deviceEdgeFaces = deviceEdgeFaces;
        kernelArgs.deviceFaceCells = deviceFaceCells;
        kernelArgs.deviceFaceEdges = deviceFaceEdges;
        kernelArgs.deviceCellFaces = deviceCellFaces;
        kernelArgs.deviceVertOnSurf = deviceVertOnSurf;
        kernelArgs.deviceEdgeOnSurf = deviceEdgeOnSurf;
        kernelArgs.deviceFaceOnSurf = deviceFaceOnSurf;
        kernelArgs.deviceLocalToGlobal = deviceLocalToGlobal;
        kernelArgs.deviceEdgeCenters = deviceEdgeCenters;
        kernelArgs.deviceFaceCenters = deviceFaceCenters;
        kernelArgs.deviceFacePoints = deviceFacePoints;
        kernelArgs.deviceEdgePoints = deviceEdgePoints;
        kernelArgs.deviceVertexPoints = deviceVertexPoints;
        kernelArgs.deviceOutVerts = deviceOutVerts;
        kernelArgs.deviceOutCells = deviceOutCells;
        kernelArgs.vertexCount = vertexCount;
        kernelArgs.edgeCount = edgeCount;
        kernelArgs.faceCount = faceCount;
        kernelArgs.cellCount = cellCount;
        kernelArgs.newVertexCount = newVertexCount;
        kernelArgs.newCellCount = newCellCount;

        const auto pointBegin = std::chrono::steady_clock::now();
        localTiming.pointComputeBeginTime = pointBegin;

        runPointStage(kernelArgs, useCudaGraph);
        const auto pointEnd = std::chrono::steady_clock::now();
        localTiming.pointComputeEndTime = pointEnd;
        localTiming.pointComputeMs = elapsedMs(pointBegin, pointEnd);

        const auto topologyBegin = std::chrono::steady_clock::now();
        runTopologyStage(kernelArgs, useCudaGraph);
        const auto topologyEnd = std::chrono::steady_clock::now();
        localTiming.childTopologyMs = elapsedMs(topologyBegin, topologyEnd);

        const auto downloadBegin = std::chrono::steady_clock::now();
        std::vector<CudaVec3> hostOutVerts(newVertexCount);
        std::vector<CudaHex> hostOutCells(newCellCount);
        checkCuda(cudaMemcpy(
                      hostOutVerts.data(),
                      deviceOutVerts,
                      hostOutVerts.size() * sizeof(CudaVec3),
                      cudaMemcpyDeviceToHost),
                  "cudaMemcpy output vertices");
        checkCuda(cudaMemcpy(
                      hostOutCells.data(),
                      deviceOutCells,
                      hostOutCells.size() * sizeof(CudaHex),
                      cudaMemcpyDeviceToHost),
                  "cudaMemcpy output cells");
        const auto downloadEnd = std::chrono::steady_clock::now();
        localTiming.gpuDownloadMs = elapsedMs(downloadBegin, downloadEnd);

        MeshBlockSubdivisionResult result;
        result.verts = toHostVec3(hostOutVerts);
        result.cells = toHostHex(hostOutCells);
        result.coreCellCount = static_cast<uint32_t>(
            std::min<std::size_t>(std::size_t(block.coreCellCount) * 8, result.cells.size()));
        localTiming.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
        if (timing != nullptr) {
            *timing = localTiming;
        }

        cudaFree(deviceFaceOnSurf);
        cudaFree(deviceLocalToGlobal);
        cudaFree(deviceEdgeOnSurf);
        cudaFree(deviceVertOnSurf);
        cudaFree(deviceCellFaces);
        cudaFree(deviceFaceEdges);
        cudaFree(deviceFaceCells);
        cudaFree(deviceEdgeFaces);
        cudaFree(deviceVertEdges);
        cudaFree(deviceCellFacesOffset);
        cudaFree(deviceFaceEdgesOffset);
        cudaFree(deviceFaceCellsOffset);
        cudaFree(deviceEdgeFacesOffset);
        cudaFree(deviceVertEdgesOffset);
        cudaFree(deviceEdges);
        cudaFree(deviceOutCells);
        cudaFree(deviceCells);
        cudaFree(deviceOutVerts);
        cudaFree(deviceVertexPoints);
        cudaFree(deviceEdgePoints);
        cudaFree(deviceFacePoints);
        cudaFree(deviceFaceCenters);
        cudaFree(deviceEdgeCenters);
        cudaFree(deviceCellPoints);
        cudaFree(deviceVerts);
        return result;
    } catch (...) {
        cudaFree(deviceFaceOnSurf);
        cudaFree(deviceLocalToGlobal);
        cudaFree(deviceEdgeOnSurf);
        cudaFree(deviceVertOnSurf);
        cudaFree(deviceCellFaces);
        cudaFree(deviceFaceEdges);
        cudaFree(deviceFaceCells);
        cudaFree(deviceEdgeFaces);
        cudaFree(deviceVertEdges);
        cudaFree(deviceCellFacesOffset);
        cudaFree(deviceFaceEdgesOffset);
        cudaFree(deviceFaceCellsOffset);
        cudaFree(deviceEdgeFacesOffset);
        cudaFree(deviceVertEdgesOffset);
        cudaFree(deviceEdges);
        cudaFree(deviceOutCells);
        cudaFree(deviceCells);
        cudaFree(deviceOutVerts);
        cudaFree(deviceVertexPoints);
        cudaFree(deviceEdgePoints);
        cudaFree(deviceFacePoints);
        cudaFree(deviceFaceCenters);
        cudaFree(deviceEdgeCenters);
        cudaFree(deviceCellPoints);
        cudaFree(deviceVerts);
        throw;
    }
}

MeshBlockSubdivisionResult catmullClarkSubdivideCudaRaw(const MeshBlock& block,
                                                        MeshBlockSubdivisionTiming* timing) {
    return catmullClarkSubdivideCudaRawImpl(block, nullptr, timing);
}

MeshBlockSubdivisionResult catmullClarkSubdivideCudaRawWithGlobalCells(
    const MeshBlock& block,
    const std::vector<uint32_t>& localToGlobal,
    MeshBlockSubdivisionTiming* timing) {
    return catmullClarkSubdivideCudaRawImpl(block, &localToGlobal, timing);
}

MeshBlock catmullClarkSubdivideCuda(const MeshBlock& block, MeshBlockSubdivisionTiming* timing) {
    MeshBlockSubdivisionTiming rawTiming;
    MeshBlockSubdivisionResult raw = catmullClarkSubdivideCudaRaw(block, &rawTiming);

    const auto buildBegin = std::chrono::steady_clock::now();
    MeshBlock subdivided;
    subdivided.buildFromHexes(std::move(raw.verts), std::move(raw.cells));
    const auto buildEnd = std::chrono::steady_clock::now();
    rawTiming.buildTcsrTcscMs += elapsedMs(buildBegin, buildEnd);
    rawTiming.totalMs += rawTiming.buildTcsrTcscMs;

    subdivided.blockId = block.blockId;
    subdivided.coreCellCount = raw.coreCellCount;
    if (timing != nullptr) {
        *timing = rawTiming;
    }
    return subdivided;
}

MeshBlock catmullClarkSubdivideCuda(const MeshBlock& block) {
    return catmullClarkSubdivideCuda(block, nullptr);
}

} // namespace meshblock
