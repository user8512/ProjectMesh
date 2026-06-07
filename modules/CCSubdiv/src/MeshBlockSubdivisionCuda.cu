#include "MeshBlockSubdivisionCuda.cuh"
#include "MeshBlockDeviceConnectivityCuda.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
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

std::size_t alignUp(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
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

__device__ void storePackedHalf3(uint16_t* dst, uint32_t index, CudaVec3 value) {
    const uint32_t base = index * 3u;
    dst[base + 0u] = __half_as_ushort(__float2half(value.x));
    dst[base + 1u] = __half_as_ushort(__float2half(value.y));
    dst[base + 2u] = __half_as_ushort(__float2half(value.z));
}

__device__ CudaVec3 loadPackedHalf3(const uint16_t* src, uint32_t index) {
    const uint32_t base = index * 3u;
    return CudaVec3{
        __half2float(__ushort_as_half(src[base + 0u])),
        __half2float(__ushort_as_half(src[base + 1u])),
        __half2float(__ushort_as_half(src[base + 2u]))};
}

__device__ uint16_t packEncodedIndex(int32_t encoded) {
    return static_cast<uint16_t>((decodeIndex(encoded) << 1u) | (encoded < 0 ? 1u : 0u));
}

__device__ uint32_t decodePackedIndex(uint16_t packed) {
    return static_cast<uint32_t>(packed >> 1u);
}

__device__ int packedSign(uint16_t packed) {
    return (packed & 1u) == 0u ? 1 : -1;
}

__device__ bool bitIsSet(const uint8_t* bits, uint32_t index) {
    return (bits[index >> 3u] & (uint8_t(1u) << (index & 7u))) != 0;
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

__device__ std::size_t alignSharedOffset(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

template <typename T>
__device__ T* carveShared(unsigned char* base, std::size_t& offset, uint32_t count) {
    offset = alignSharedOffset(offset, alignof(T));
    T* ptr = reinterpret_cast<T*>(base + offset);
    offset += sizeof(T) * static_cast<std::size_t>(count);
    return ptr;
}

template <typename T>
__device__ void copyToShared(T* dst, const T* src, uint32_t count) {
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        dst[i] = src[i];
    }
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
    uint32_t vertEdgesCount = 0;
    uint32_t edgeFacesCount = 0;
    uint32_t faceCellsCount = 0;
    uint32_t faceEdgesCount = 0;
    uint32_t vertEdgesOffsetCount = 0;
    uint32_t edgeFacesOffsetCount = 0;
    uint32_t faceCellsOffsetCount = 0;
    uint32_t faceEdgesOffsetCount = 0;
};

__global__ void computeSharedPointStageKernel(SubdivisionKernelArgs args);
__global__ void computeCompressedSharedPointStageKernel(SubdivisionKernelArgs args);

std::size_t sharedPointStageBytes(const SubdivisionKernelArgs& args) {
    std::size_t offset = 0;
    auto add = [&](std::size_t alignment, std::size_t bytes) {
        offset = alignUp(offset, alignment);
        offset += bytes;
    };

    add(alignof(CudaVec3), sizeof(CudaVec3) * std::size_t(args.vertexCount));     // verts
    add(alignof(CudaVec3), sizeof(CudaVec3) * std::size_t(args.cellCount));       // cell points
    add(alignof(CudaEdge), sizeof(CudaEdge) * std::size_t(args.edgeCount));       // edges
    add(alignof(uint32_t), sizeof(uint32_t) * std::size_t(args.vertEdgesOffsetCount));
    add(alignof(uint32_t), sizeof(uint32_t) * std::size_t(args.edgeFacesOffsetCount));
    add(alignof(uint32_t), sizeof(uint32_t) * std::size_t(args.faceCellsOffsetCount));
    add(alignof(uint32_t), sizeof(uint32_t) * std::size_t(args.faceEdgesOffsetCount));
    add(alignof(int32_t), sizeof(int32_t) * std::size_t(args.vertEdgesCount));
    add(alignof(int32_t), sizeof(int32_t) * std::size_t(args.edgeFacesCount));
    add(alignof(int32_t), sizeof(int32_t) * std::size_t(args.faceCellsCount));
    add(alignof(int32_t), sizeof(int32_t) * std::size_t(args.faceEdgesCount));
    add(alignof(uint8_t), sizeof(uint8_t) * std::size_t(args.vertexCount));
    add(alignof(uint8_t), sizeof(uint8_t) * std::size_t(args.edgeCount));
    add(alignof(uint8_t), sizeof(uint8_t) * std::size_t(args.faceCount));
    add(alignof(CudaVec3), sizeof(CudaVec3) * std::size_t(args.edgeCount));       // edge centers
    add(alignof(CudaVec3), sizeof(CudaVec3) * std::size_t(args.faceCount));       // face centers
    add(alignof(CudaVec3), sizeof(CudaVec3) * std::size_t(args.faceCount));       // face points
    add(alignof(CudaVec3), sizeof(CudaVec3) * std::size_t(args.edgeCount));       // edge points
    add(alignof(CudaVec3), sizeof(CudaVec3) * std::size_t(args.vertexCount));     // vertex points
    return offset;
}

std::size_t compressedSharedPointStageBytes(const SubdivisionKernelArgs& args) {
    std::size_t offset = 0;
    auto add = [&](std::size_t alignment, std::size_t bytes) {
        offset = alignUp(offset, alignment);
        offset += bytes;
    };
    auto bitsetBytes = [](std::size_t count) {
        return (count + 7u) / 8u;
    };

    add(alignof(uint16_t), sizeof(uint16_t) * 3u * std::size_t(args.vertexCount));
    add(alignof(uint16_t), sizeof(uint16_t) * 3u * std::size_t(args.cellCount));
    add(alignof(uint16_t), sizeof(uint16_t) * 2u * std::size_t(args.edgeCount));
    add(alignof(uint16_t), sizeof(uint16_t) * std::size_t(args.vertEdgesOffsetCount));
    add(alignof(uint16_t), sizeof(uint16_t) * std::size_t(args.edgeFacesOffsetCount));
    add(alignof(uint16_t), sizeof(uint16_t) * std::size_t(args.faceCellsOffsetCount));
    add(alignof(uint16_t), sizeof(uint16_t) * std::size_t(args.faceEdgesOffsetCount));
    add(alignof(uint16_t), sizeof(uint16_t) * std::size_t(args.vertEdgesCount));
    add(alignof(uint16_t), sizeof(uint16_t) * std::size_t(args.edgeFacesCount));
    add(alignof(uint16_t), sizeof(uint16_t) * std::size_t(args.faceCellsCount));
    add(alignof(uint16_t), sizeof(uint16_t) * std::size_t(args.faceEdgesCount));
    add(alignof(uint8_t), bitsetBytes(args.vertexCount));
    add(alignof(uint8_t), bitsetBytes(args.edgeCount));
    add(alignof(uint8_t), bitsetBytes(args.faceCount));
    add(alignof(uint16_t), sizeof(uint16_t) * 3u * std::size_t(args.edgeCount));
    add(alignof(uint16_t), sizeof(uint16_t) * 3u * std::size_t(args.faceCount));
    add(alignof(uint16_t), sizeof(uint16_t) * 3u * std::size_t(args.faceCount));
    add(alignof(uint16_t), sizeof(uint16_t) * 3u * std::size_t(args.edgeCount));
    add(alignof(uint16_t), sizeof(uint16_t) * 3u * std::size_t(args.vertexCount));
    return offset;
}

bool sharedMemorySubdivisionEnabled() {
    const char* value = std::getenv("PROJECTMESH_SHARED_MEMORY_SUBDIV");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

bool compressedSharedMemorySubdivisionEnabled() {
    const char* value = std::getenv("PROJECTMESH_COMPRESSED_SHARED_MEMORY_SUBDIV");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

bool strictCompressedSharedMemorySubdivisionEnabled() {
    const char* value = std::getenv("PROJECTMESH_STRICT_COMPRESSED_SHARED_MEMORY_SUBDIV");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

bool traceSharedMemorySubdivision() {
    const char* value = std::getenv("PROJECTMESH_TRACE_SHARED_MEMORY_SUBDIV");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

struct SharedPointStageStats {
    std::atomic<uint64_t> eligibleCalls{0};
    std::atomic<uint64_t> sharedCalls{0};
    std::atomic<uint64_t> fallbackCalls{0};
    std::atomic<uint64_t> maxRequestedBytes{0};
    std::atomic<uint64_t> maxLimitBytes{0};
    std::atomic<uint64_t> compressedEligibleCalls{0};
    std::atomic<uint64_t> compressedSharedCalls{0};
    std::atomic<uint64_t> compressedFallbackCalls{0};
    std::atomic<uint64_t> compressedMaxRequestedBytes{0};

    ~SharedPointStageStats() {
        if (!traceSharedMemorySubdivision()) {
            return;
        }
        std::cout << "  shared point eligible calls: " << eligibleCalls.load() << '\n';
        std::cout << "  shared point used calls:     " << sharedCalls.load() << '\n';
        std::cout << "  shared point fallback calls: " << fallbackCalls.load() << '\n';
        std::cout << "  shared point max bytes:      " << maxRequestedBytes.load() << '\n';
        std::cout << "  shared point limit bytes:    " << maxLimitBytes.load() << '\n';
        std::cout << "  compressed shared point eligible calls: "
                  << compressedEligibleCalls.load() << '\n';
        std::cout << "  compressed shared point used calls:     "
                  << compressedSharedCalls.load() << '\n';
        std::cout << "  compressed shared point fallback calls: "
                  << compressedFallbackCalls.load() << '\n';
        std::cout << "  compressed shared point max bytes:      "
                  << compressedMaxRequestedBytes.load() << '\n';
    }
};

SharedPointStageStats& sharedPointStageStats() {
    static SharedPointStageStats stats;
    return stats;
}

void updateAtomicMax(std::atomic<uint64_t>& value, uint64_t candidate) {
    uint64_t current = value.load(std::memory_order_relaxed);
    while (current < candidate &&
           !value.compare_exchange_weak(
               current,
               candidate,
               std::memory_order_relaxed,
               std::memory_order_relaxed)) {
    }
}

std::size_t sharedPointStageLimitBytes() {
    int device = 0;
    checkCuda(cudaGetDevice(&device), "cudaGetDevice");
    int maxOptin = 0;
    cudaError_t attrResult =
        cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (attrResult != cudaSuccess || maxOptin <= 0) {
        checkCuda(cudaGetLastError(), "cudaDeviceGetAttribute max opt-in shared memory");
        checkCuda(
            cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlock, device),
            "cudaDeviceGetAttribute max shared memory");
    }
    const char* overrideValue = std::getenv("PROJECTMESH_SHARED_MEMORY_BYTES");
    if (overrideValue != nullptr && overrideValue[0] != '\0') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(overrideValue, &end, 10);
        if (end != overrideValue && parsed > 0) {
            return std::min<std::size_t>(parsed, static_cast<std::size_t>(maxOptin));
        }
    }
    return static_cast<std::size_t>(maxOptin);
}

bool canUseSharedPointStage(const SubdivisionKernelArgs& args, std::size_t& sharedBytes) {
    if (!sharedMemorySubdivisionEnabled()) {
        return false;
    }
    if (args.cellCount == 0 || args.vertexCount == 0) {
        return false;
    }
    sharedBytes = sharedPointStageBytes(args);
    const std::size_t limitBytes = sharedPointStageLimitBytes();
    SharedPointStageStats& stats = sharedPointStageStats();
    ++stats.eligibleCalls;
    updateAtomicMax(stats.maxRequestedBytes, static_cast<uint64_t>(sharedBytes));
    updateAtomicMax(stats.maxLimitBytes, static_cast<uint64_t>(limitBytes));
    if (sharedBytes <= limitBytes) {
        ++stats.sharedCalls;
        return true;
    }
    ++stats.fallbackCalls;
    return false;
}

bool canUseCompressedSharedPointStage(const SubdivisionKernelArgs& args, std::size_t& sharedBytes) {
    if (!compressedSharedMemorySubdivisionEnabled()) {
        return false;
    }
    if (args.cellCount == 0 || args.vertexCount == 0) {
        return false;
    }
    const bool fitsUint16 =
        args.vertexCount <= 32767u &&
        args.edgeCount <= 32767u &&
        args.faceCount <= 32767u &&
        args.cellCount <= 32767u &&
        args.vertEdgesCount <= 65535u &&
        args.edgeFacesCount <= 65535u &&
        args.faceCellsCount <= 65535u &&
        args.faceEdgesCount <= 65535u &&
        args.vertEdgesOffsetCount <= 65535u &&
        args.edgeFacesOffsetCount <= 65535u &&
        args.faceCellsOffsetCount <= 65535u &&
        args.faceEdgesOffsetCount <= 65535u;

    sharedBytes = compressedSharedPointStageBytes(args);
    const std::size_t limitBytes = sharedPointStageLimitBytes();
    SharedPointStageStats& stats = sharedPointStageStats();
    ++stats.compressedEligibleCalls;
    updateAtomicMax(stats.compressedMaxRequestedBytes, static_cast<uint64_t>(sharedBytes));
    updateAtomicMax(stats.maxLimitBytes, static_cast<uint64_t>(limitBytes));
    if (fitsUint16 && sharedBytes <= limitBytes) {
        ++stats.compressedSharedCalls;
        return true;
    }
    ++stats.compressedFallbackCalls;
    if (strictCompressedSharedMemorySubdivisionEnabled()) {
        throw std::runtime_error(
            "strict compressed shared-memory subdivision fallback: block does not fit");
    }
    return false;
}

void setSharedPointKernelAttribute(std::size_t sharedBytes) {
    int device = 0;
    checkCuda(cudaGetDevice(&device), "cudaGetDevice");
    int maxOptin = 0;
    if (cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess &&
        maxOptin > 0 &&
        sharedBytes > 48u * 1024u) {
        checkCuda(
            cudaFuncSetAttribute(
                computeSharedPointStageKernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                maxOptin),
            "cudaFuncSetAttribute shared point stage");
    }
}

void setCompressedSharedPointKernelAttribute(std::size_t sharedBytes) {
    int device = 0;
    checkCuda(cudaGetDevice(&device), "cudaGetDevice");
    int maxOptin = 0;
    if (cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess &&
        maxOptin > 0 &&
        sharedBytes > 48u * 1024u) {
        checkCuda(
            cudaFuncSetAttribute(
                computeCompressedSharedPointStageKernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                maxOptin),
            "cudaFuncSetAttribute compressed shared point stage");
    }
}

__global__ void computeSharedPointStageKernel(SubdivisionKernelArgs args) {
    extern __shared__ unsigned char shared[];
    std::size_t offset = 0;

    CudaVec3* verts = carveShared<CudaVec3>(shared, offset, args.vertexCount);
    CudaVec3* cellPoints = carveShared<CudaVec3>(shared, offset, args.cellCount);
    CudaEdge* edges = carveShared<CudaEdge>(shared, offset, args.edgeCount);
    uint32_t* vertEdgesOffset = carveShared<uint32_t>(shared, offset, args.vertEdgesOffsetCount);
    uint32_t* edgeFacesOffset = carveShared<uint32_t>(shared, offset, args.edgeFacesOffsetCount);
    uint32_t* faceCellsOffset = carveShared<uint32_t>(shared, offset, args.faceCellsOffsetCount);
    uint32_t* faceEdgesOffset = carveShared<uint32_t>(shared, offset, args.faceEdgesOffsetCount);
    int32_t* vertEdges = carveShared<int32_t>(shared, offset, args.vertEdgesCount);
    int32_t* edgeFaces = carveShared<int32_t>(shared, offset, args.edgeFacesCount);
    int32_t* faceCells = carveShared<int32_t>(shared, offset, args.faceCellsCount);
    int32_t* faceEdges = carveShared<int32_t>(shared, offset, args.faceEdgesCount);
    uint8_t* vertOnSurf = carveShared<uint8_t>(shared, offset, args.vertexCount);
    uint8_t* edgeOnSurf = carveShared<uint8_t>(shared, offset, args.edgeCount);
    uint8_t* faceOnSurf = carveShared<uint8_t>(shared, offset, args.faceCount);
    CudaVec3* edgeCenters = carveShared<CudaVec3>(shared, offset, args.edgeCount);
    CudaVec3* faceCenters = carveShared<CudaVec3>(shared, offset, args.faceCount);
    CudaVec3* facePoints = carveShared<CudaVec3>(shared, offset, args.faceCount);
    CudaVec3* edgePoints = carveShared<CudaVec3>(shared, offset, args.edgeCount);
    CudaVec3* vertexPoints = carveShared<CudaVec3>(shared, offset, args.vertexCount);

    copyToShared(verts, args.deviceVerts, args.vertexCount);
    copyToShared(cellPoints, args.deviceCellPoints, args.cellCount);
    copyToShared(edges, args.deviceEdges, args.edgeCount);
    copyToShared(vertEdgesOffset, args.deviceVertEdgesOffset, args.vertEdgesOffsetCount);
    copyToShared(edgeFacesOffset, args.deviceEdgeFacesOffset, args.edgeFacesOffsetCount);
    copyToShared(faceCellsOffset, args.deviceFaceCellsOffset, args.faceCellsOffsetCount);
    copyToShared(faceEdgesOffset, args.deviceFaceEdgesOffset, args.faceEdgesOffsetCount);
    copyToShared(vertEdges, args.deviceVertEdges, args.vertEdgesCount);
    copyToShared(edgeFaces, args.deviceEdgeFaces, args.edgeFacesCount);
    copyToShared(faceCells, args.deviceFaceCells, args.faceCellsCount);
    copyToShared(faceEdges, args.deviceFaceEdges, args.faceEdgesCount);
    copyToShared(vertOnSurf, args.deviceVertOnSurf, args.vertexCount);
    copyToShared(edgeOnSurf, args.deviceEdgeOnSurf, args.edgeCount);
    copyToShared(faceOnSurf, args.deviceFaceOnSurf, args.faceCount);
    __syncthreads();

    for (uint32_t e = threadIdx.x; e < args.edgeCount; e += blockDim.x) {
        edgeCenters[e] = scale(add(verts[edges[e].v[0]], verts[edges[e].v[1]]), 0.5f);
    }
    __syncthreads();

    for (uint32_t f = threadIdx.x; f < args.faceCount; f += blockDim.x) {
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
    __syncthreads();

    for (uint32_t e = threadIdx.x; e < args.edgeCount; e += blockDim.x) {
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
        } else {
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
    }
    __syncthreads();

    for (uint32_t v = threadIdx.x; v < args.vertexCount; v += blockDim.x) {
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
        } else {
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
    }
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < args.newVertexCount; i += blockDim.x) {
        if (i < args.vertexCount) {
            args.deviceOutVerts[i] = vertexPoints[i];
        } else if (i < args.vertexCount + args.edgeCount) {
            args.deviceOutVerts[i] = edgePoints[i - args.vertexCount];
        } else if (i < args.vertexCount + args.edgeCount + args.faceCount) {
            args.deviceOutVerts[i] = facePoints[i - args.vertexCount - args.edgeCount];
        } else {
            args.deviceOutVerts[i] = cellPoints[i - args.vertexCount - args.edgeCount - args.faceCount];
        }
    }
}

__device__ bool packedCellSeenForEdge(
    uint32_t edge,
    uint32_t currentFacePos,
    uint32_t currentCellPos,
    uint32_t cell,
    const uint16_t* edgeFacesOffset,
    const uint16_t* edgeFaces,
    const uint16_t* faceCellsOffset,
    const uint16_t* faceCells) {
    for (uint32_t p = edgeFacesOffset[edge]; p <= currentFacePos; ++p) {
        const uint32_t f = decodePackedIndex(edgeFaces[p]);
        const uint32_t end = p == currentFacePos ? currentCellPos : faceCellsOffset[f + 1];
        for (uint32_t q = faceCellsOffset[f]; q < end; ++q) {
            if (decodePackedIndex(faceCells[q]) == cell) return true;
        }
    }
    return false;
}

__device__ bool packedFaceSeenForVertex(
    uint32_t vertex,
    uint32_t currentEdgePos,
    uint32_t currentFacePos,
    uint32_t face,
    const uint16_t* vertEdgesOffset,
    const uint16_t* vertEdges,
    const uint16_t* edgeFacesOffset,
    const uint16_t* edgeFaces) {
    for (uint32_t p = vertEdgesOffset[vertex]; p <= currentEdgePos; ++p) {
        const uint32_t e = decodePackedIndex(vertEdges[p]);
        const uint32_t end = p == currentEdgePos ? currentFacePos : edgeFacesOffset[e + 1];
        for (uint32_t q = edgeFacesOffset[e]; q < end; ++q) {
            if (decodePackedIndex(edgeFaces[q]) == face) return true;
        }
    }
    return false;
}

__device__ bool packedCellSeenForVertex(
    uint32_t vertex,
    uint32_t currentEdgePos,
    uint32_t currentFacePos,
    uint32_t currentCellPos,
    uint32_t cell,
    const uint16_t* vertEdgesOffset,
    const uint16_t* vertEdges,
    const uint16_t* edgeFacesOffset,
    const uint16_t* edgeFaces,
    const uint16_t* faceCellsOffset,
    const uint16_t* faceCells) {
    for (uint32_t p = vertEdgesOffset[vertex]; p <= currentEdgePos; ++p) {
        const uint32_t e = decodePackedIndex(vertEdges[p]);
        const uint32_t faceEnd = p == currentEdgePos ? currentFacePos + 1 : edgeFacesOffset[e + 1];
        for (uint32_t q = edgeFacesOffset[e]; q < faceEnd; ++q) {
            const uint32_t f = decodePackedIndex(edgeFaces[q]);
            const uint32_t cellEnd = (p == currentEdgePos && q == currentFacePos)
                ? currentCellPos
                : faceCellsOffset[f + 1];
            for (uint32_t r = faceCellsOffset[f]; r < cellEnd; ++r) {
                if (decodePackedIndex(faceCells[r]) == cell) return true;
            }
        }
    }
    return false;
}

__device__ CudaVec3 averagePackedCellsForFace(
    uint32_t f,
    const uint16_t* faceCellsOffset,
    const uint16_t* faceCells,
    const uint16_t* cellPoints) {
    CudaVec3 sum{0.0f, 0.0f, 0.0f};
    uint32_t count = 0;
    for (uint32_t p = faceCellsOffset[f]; p < faceCellsOffset[f + 1]; ++p) {
        sum = add(sum, loadPackedHalf3(cellPoints, decodePackedIndex(faceCells[p])));
        ++count;
    }
    return count == 0 ? sum : scale(sum, 1.0f / static_cast<float>(count));
}

__global__ void computeCompressedSharedPointStageKernel(SubdivisionKernelArgs args) {
    extern __shared__ unsigned char shared[];
    std::size_t offset = 0;

    uint16_t* verts = carveShared<uint16_t>(shared, offset, args.vertexCount * 3u);
    uint16_t* cellPoints = carveShared<uint16_t>(shared, offset, args.cellCount * 3u);
    uint16_t* edges = carveShared<uint16_t>(shared, offset, args.edgeCount * 2u);
    uint16_t* vertEdgesOffset = carveShared<uint16_t>(shared, offset, args.vertEdgesOffsetCount);
    uint16_t* edgeFacesOffset = carveShared<uint16_t>(shared, offset, args.edgeFacesOffsetCount);
    uint16_t* faceCellsOffset = carveShared<uint16_t>(shared, offset, args.faceCellsOffsetCount);
    uint16_t* faceEdgesOffset = carveShared<uint16_t>(shared, offset, args.faceEdgesOffsetCount);
    uint16_t* vertEdges = carveShared<uint16_t>(shared, offset, args.vertEdgesCount);
    uint16_t* edgeFaces = carveShared<uint16_t>(shared, offset, args.edgeFacesCount);
    uint16_t* faceCells = carveShared<uint16_t>(shared, offset, args.faceCellsCount);
    uint16_t* faceEdges = carveShared<uint16_t>(shared, offset, args.faceEdgesCount);
    const uint32_t vertFlagBytes = (args.vertexCount + 7u) / 8u;
    const uint32_t edgeFlagBytes = (args.edgeCount + 7u) / 8u;
    const uint32_t faceFlagBytes = (args.faceCount + 7u) / 8u;
    uint8_t* vertOnSurf = carveShared<uint8_t>(shared, offset, vertFlagBytes);
    uint8_t* edgeOnSurf = carveShared<uint8_t>(shared, offset, edgeFlagBytes);
    uint8_t* faceOnSurf = carveShared<uint8_t>(shared, offset, faceFlagBytes);
    uint16_t* edgeCenters = carveShared<uint16_t>(shared, offset, args.edgeCount * 3u);
    uint16_t* faceCenters = carveShared<uint16_t>(shared, offset, args.faceCount * 3u);
    uint16_t* facePoints = carveShared<uint16_t>(shared, offset, args.faceCount * 3u);
    uint16_t* edgePoints = carveShared<uint16_t>(shared, offset, args.edgeCount * 3u);
    uint16_t* vertexPoints = carveShared<uint16_t>(shared, offset, args.vertexCount * 3u);

    for (uint32_t i = threadIdx.x; i < args.vertexCount; i += blockDim.x) {
        storePackedHalf3(verts, i, args.deviceVerts[i]);
    }
    for (uint32_t i = threadIdx.x; i < args.cellCount; i += blockDim.x) {
        storePackedHalf3(cellPoints, i, args.deviceCellPoints[i]);
    }
    for (uint32_t i = threadIdx.x; i < args.edgeCount; i += blockDim.x) {
        edges[i * 2u + 0u] = static_cast<uint16_t>(args.deviceEdges[i].v[0]);
        edges[i * 2u + 1u] = static_cast<uint16_t>(args.deviceEdges[i].v[1]);
    }
    for (uint32_t i = threadIdx.x; i < args.vertEdgesOffsetCount; i += blockDim.x) {
        vertEdgesOffset[i] = static_cast<uint16_t>(args.deviceVertEdgesOffset[i]);
    }
    for (uint32_t i = threadIdx.x; i < args.edgeFacesOffsetCount; i += blockDim.x) {
        edgeFacesOffset[i] = static_cast<uint16_t>(args.deviceEdgeFacesOffset[i]);
    }
    for (uint32_t i = threadIdx.x; i < args.faceCellsOffsetCount; i += blockDim.x) {
        faceCellsOffset[i] = static_cast<uint16_t>(args.deviceFaceCellsOffset[i]);
    }
    for (uint32_t i = threadIdx.x; i < args.faceEdgesOffsetCount; i += blockDim.x) {
        faceEdgesOffset[i] = static_cast<uint16_t>(args.deviceFaceEdgesOffset[i]);
    }
    for (uint32_t i = threadIdx.x; i < args.vertEdgesCount; i += blockDim.x) {
        vertEdges[i] = packEncodedIndex(args.deviceVertEdges[i]);
    }
    for (uint32_t i = threadIdx.x; i < args.edgeFacesCount; i += blockDim.x) {
        edgeFaces[i] = packEncodedIndex(args.deviceEdgeFaces[i]);
    }
    for (uint32_t i = threadIdx.x; i < args.faceCellsCount; i += blockDim.x) {
        faceCells[i] = packEncodedIndex(args.deviceFaceCells[i]);
    }
    for (uint32_t i = threadIdx.x; i < args.faceEdgesCount; i += blockDim.x) {
        faceEdges[i] = packEncodedIndex(args.deviceFaceEdges[i]);
    }
    for (uint32_t i = threadIdx.x; i < vertFlagBytes; i += blockDim.x) {
        uint8_t bits = 0;
        for (uint32_t b = 0; b < 8; ++b) {
            const uint32_t item = i * 8u + b;
            if (item < args.vertexCount && args.deviceVertOnSurf[item] != 0) {
                bits |= uint8_t(1u << b);
            }
        }
        vertOnSurf[i] = bits;
    }
    for (uint32_t i = threadIdx.x; i < edgeFlagBytes; i += blockDim.x) {
        uint8_t bits = 0;
        for (uint32_t b = 0; b < 8; ++b) {
            const uint32_t item = i * 8u + b;
            if (item < args.edgeCount && args.deviceEdgeOnSurf[item] != 0) {
                bits |= uint8_t(1u << b);
            }
        }
        edgeOnSurf[i] = bits;
    }
    for (uint32_t i = threadIdx.x; i < faceFlagBytes; i += blockDim.x) {
        uint8_t bits = 0;
        for (uint32_t b = 0; b < 8; ++b) {
            const uint32_t item = i * 8u + b;
            if (item < args.faceCount && args.deviceFaceOnSurf[item] != 0) {
                bits |= uint8_t(1u << b);
            }
        }
        faceOnSurf[i] = bits;
    }
    __syncthreads();

    for (uint32_t e = threadIdx.x; e < args.edgeCount; e += blockDim.x) {
        const uint32_t a = edges[e * 2u + 0u];
        const uint32_t b = edges[e * 2u + 1u];
        storePackedHalf3(edgeCenters, e, scale(add(loadPackedHalf3(verts, a), loadPackedHalf3(verts, b)), 0.5f));
    }
    __syncthreads();

    for (uint32_t f = threadIdx.x; f < args.faceCount; f += blockDim.x) {
        CudaVec3 sum{0.0f, 0.0f, 0.0f};
        for (uint32_t p = faceEdgesOffset[f]; p < faceEdgesOffset[f + 1]; ++p) {
            const uint16_t encoded = faceEdges[p];
            const uint32_t e = decodePackedIndex(encoded);
            const uint32_t v = packedSign(encoded) >= 0 ? edges[e * 2u + 0u] : edges[e * 2u + 1u];
            sum = add(sum, loadPackedHalf3(verts, v));
        }
        const CudaVec3 center = scale(sum, 0.25f);
        storePackedHalf3(faceCenters, f, center);
        if (bitIsSet(faceOnSurf, f) || faceCellsOffset[f] == faceCellsOffset[f + 1]) {
            storePackedHalf3(facePoints, f, center);
        } else {
            storePackedHalf3(facePoints, f, scale(add(center, averagePackedCellsForFace(f, faceCellsOffset, faceCells, cellPoints)), 0.5f));
        }
    }
    __syncthreads();

    for (uint32_t e = threadIdx.x; e < args.edgeCount; e += blockDim.x) {
        CudaVec3 faceSum{0.0f, 0.0f, 0.0f};
        CudaVec3 boundaryFaceSum{0.0f, 0.0f, 0.0f};
        CudaVec3 cellSum{0.0f, 0.0f, 0.0f};
        uint32_t faceCount = 0;
        uint32_t boundaryFaceCount = 0;
        uint32_t cellCount = 0;
        for (uint32_t p = edgeFacesOffset[e]; p < edgeFacesOffset[e + 1]; ++p) {
            const uint32_t f = decodePackedIndex(edgeFaces[p]);
            const CudaVec3 fp = loadPackedHalf3(facePoints, f);
            faceSum = add(faceSum, fp);
            ++faceCount;
            if (bitIsSet(faceOnSurf, f)) {
                boundaryFaceSum = add(boundaryFaceSum, fp);
                ++boundaryFaceCount;
            }
            for (uint32_t q = faceCellsOffset[f]; q < faceCellsOffset[f + 1]; ++q) {
                const uint32_t c = decodePackedIndex(faceCells[q]);
                if (!packedCellSeenForEdge(e, p, q, c, edgeFacesOffset, edgeFaces, faceCellsOffset, faceCells)) {
                    cellSum = add(cellSum, loadPackedHalf3(cellPoints, c));
                    ++cellCount;
                }
            }
        }
        if (bitIsSet(edgeOnSurf, e) && boundaryFaceCount > 0) {
            storePackedHalf3(edgePoints, e, scale(add(loadPackedHalf3(edgeCenters, e), scale(boundaryFaceSum, 1.0f / boundaryFaceCount)), 0.5f));
        } else {
            CudaVec3 sum = loadPackedHalf3(edgeCenters, e);
            float weight = 1.0f;
            if (faceCount > 0) {
                sum = add(sum, scale(faceSum, 1.0f / faceCount));
                weight += 1.0f;
            }
            if (cellCount > 0) {
                sum = add(sum, scale(cellSum, 1.0f / cellCount));
                weight += 1.0f;
            }
            storePackedHalf3(edgePoints, e, scale(sum, 1.0f / weight));
        }
    }
    __syncthreads();

    for (uint32_t v = threadIdx.x; v < args.vertexCount; v += blockDim.x) {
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
            const uint32_t e = decodePackedIndex(vertEdges[p]);
            edgePointSum = add(edgePointSum, loadPackedHalf3(edgePoints, e));
            ++edgeCount;
            if (bitIsSet(edgeOnSurf, e)) {
                boundaryEdgeCenterSum = add(boundaryEdgeCenterSum, loadPackedHalf3(edgeCenters, e));
                ++boundaryEdgeCount;
            }
            for (uint32_t q = edgeFacesOffset[e]; q < edgeFacesOffset[e + 1]; ++q) {
                const uint32_t f = decodePackedIndex(edgeFaces[q]);
                if (!packedFaceSeenForVertex(v, p, q, f, vertEdgesOffset, vertEdges, edgeFacesOffset, edgeFaces)) {
                    const CudaVec3 fp = loadPackedHalf3(facePoints, f);
                    faceSum = add(faceSum, fp);
                    ++faceCount;
                    if (bitIsSet(faceOnSurf, f)) {
                        boundaryFaceSum = add(boundaryFaceSum, fp);
                        ++boundaryFaceCount;
                    }
                }
                for (uint32_t r = faceCellsOffset[f]; r < faceCellsOffset[f + 1]; ++r) {
                    const uint32_t c = decodePackedIndex(faceCells[r]);
                    if (!packedCellSeenForVertex(
                            v, p, q, r, c,
                            vertEdgesOffset, vertEdges,
                            edgeFacesOffset, edgeFaces,
                            faceCellsOffset, faceCells)) {
                        cellSum = add(cellSum, loadPackedHalf3(cellPoints, c));
                        ++cellCount;
                    }
                }
            }
        }
        if (bitIsSet(vertOnSurf, v) && boundaryFaceCount > 0 && boundaryEdgeCount > 0) {
            const float n = static_cast<float>(boundaryFaceCount);
            const CudaVec3 faceAverage = scale(boundaryFaceSum, 1.0f / boundaryFaceCount);
            const CudaVec3 edgeAverage = scale(boundaryEdgeCenterSum, 1.0f / boundaryEdgeCount);
            storePackedHalf3(vertexPoints, v, scale(
                add(add(faceAverage, scale(edgeAverage, 2.0f)), scale(loadPackedHalf3(verts, v), n - 3.0f)),
                1.0f / n));
        } else {
            CudaVec3 sum = loadPackedHalf3(verts, v);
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
            storePackedHalf3(vertexPoints, v, scale(sum, 1.0f / weight));
        }
    }
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < args.newVertexCount; i += blockDim.x) {
        if (i < args.vertexCount) {
            args.deviceOutVerts[i] = loadPackedHalf3(vertexPoints, i);
        } else if (i < args.vertexCount + args.edgeCount) {
            args.deviceOutVerts[i] = loadPackedHalf3(edgePoints, i - args.vertexCount);
        } else if (i < args.vertexCount + args.edgeCount + args.faceCount) {
            args.deviceOutVerts[i] = loadPackedHalf3(facePoints, i - args.vertexCount - args.edgeCount);
        } else {
            args.deviceOutVerts[i] = loadPackedHalf3(cellPoints, i - args.vertexCount - args.edgeCount - args.faceCount);
        }
    }
}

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
    std::size_t compressedSharedBytes = 0;
    if (canUseCompressedSharedPointStage(args, compressedSharedBytes)) {
        setCompressedSharedPointKernelAttribute(compressedSharedBytes);
        computeCompressedSharedPointStageKernel<<<1, 256, compressedSharedBytes, 0>>>(args);
        checkCuda(cudaGetLastError(), "CUDA compressed shared-memory subdivision point launch");
        checkCuda(cudaStreamSynchronize(0), "CUDA compressed shared-memory subdivision point sync");
        return;
    }
    std::size_t sharedBytes = 0;
    if (canUseSharedPointStage(args, sharedBytes)) {
        setSharedPointKernelAttribute(sharedBytes);
        computeSharedPointStageKernel<<<1, 256, sharedBytes, 0>>>(args);
        checkCuda(cudaGetLastError(), "CUDA shared-memory subdivision point launch");
        checkCuda(cudaStreamSynchronize(0), "CUDA shared-memory subdivision point sync");
        return;
    }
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
        kernelArgs.vertEdgesCount = static_cast<uint32_t>(cache.vertEdges.size());
        kernelArgs.edgeFacesCount = static_cast<uint32_t>(cache.edgeFaces.size());
        kernelArgs.faceCellsCount = static_cast<uint32_t>(cache.faceCells.size());
        kernelArgs.faceEdgesCount = static_cast<uint32_t>(cache.faceEdges.size());
        kernelArgs.vertEdgesOffsetCount = static_cast<uint32_t>(cache.vertEdgesOffset.size());
        kernelArgs.edgeFacesOffsetCount = static_cast<uint32_t>(cache.edgeFacesOffset.size());
        kernelArgs.faceCellsOffsetCount = static_cast<uint32_t>(cache.faceCellsOffset.size());
        kernelArgs.faceEdgesOffsetCount = static_cast<uint32_t>(cache.faceEdgesOffset.size());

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
        kernelArgs.vertEdgesCount = static_cast<uint32_t>(block.vertEdges.size());
        kernelArgs.edgeFacesCount = static_cast<uint32_t>(block.edgeFaces.size());
        kernelArgs.faceCellsCount = static_cast<uint32_t>(block.faceCells.size());
        kernelArgs.faceEdgesCount = static_cast<uint32_t>(block.faceEdges.size());
        kernelArgs.vertEdgesOffsetCount = static_cast<uint32_t>(block.vertEdgesOffset.size());
        kernelArgs.edgeFacesOffsetCount = static_cast<uint32_t>(block.edgeFacesOffset.size());
        kernelArgs.faceCellsOffsetCount = static_cast<uint32_t>(block.faceCellsOffset.size());
        kernelArgs.faceEdgesOffsetCount = static_cast<uint32_t>(block.faceEdgesOffset.size());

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
