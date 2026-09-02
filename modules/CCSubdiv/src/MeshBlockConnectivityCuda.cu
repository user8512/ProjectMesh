#include "MeshBlockConnectivityCuda.cuh"
#include "MeshBlockDeviceConnectivityCuda.cuh"

#include <cuda_runtime.h>

#include <thrust/device_vector.h>
#include <thrust/extrema.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace meshblock {
namespace {

double elapsedMs(std::chrono::steady_clock::time_point begin,
                 std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

struct FaceOcc {
    uint32_t key[4];
    uint32_t verts[4];
    uint32_t cell;
    uint32_t localFace;
};

struct EdgeRef {
    uint64_t key;
    uint32_t face;
    uint32_t localEdge;
    uint8_t positive;
};

void checkCuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + " failed: " + cudaGetErrorString(result));
    }
}

template <typename T>
T* copyToDevice(const std::vector<T>& host, const char* operation) {
    if (host.empty()) {
        return nullptr;
    }
    T* device = nullptr;
    checkCuda(cudaMalloc(&device, host.size() * sizeof(T)), operation);
    checkCuda(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), operation);
    return device;
}

std::vector<uint32_t> makeFixedOffsets(uint32_t rowCount, uint32_t width) {
    std::vector<uint32_t> offsets(std::size_t(rowCount) + 1);
    for (uint32_t i = 0; i <= rowCount; ++i) {
        offsets[i] = i * width;
    }
    return offsets;
}

void fillNumsFromOffsets(const std::vector<uint32_t>& offsets,
                         std::vector<uint32_t>& nums) {
    nums.clear();
    if (offsets.empty()) {
        return;
    }
    nums.reserve(offsets.size() - 1);
    for (std::size_t i = 0; i + 1 < offsets.size(); ++i) {
        nums.push_back(offsets[i + 1] - offsets[i]);
    }
}

std::vector<MeshBlock::EncodedIndex> copyEncodedVector(const thrust::device_vector<int32_t>& src) {
    thrust::host_vector<int32_t> host = src;
    return std::vector<MeshBlock::EncodedIndex>(host.begin(), host.end());
}

__host__ __device__ uint64_t edgeKey(uint32_t a, uint32_t b) {
    const uint32_t lo = a < b ? a : b;
    const uint32_t hi = a < b ? b : a;
    return (uint64_t(lo) << 32) | uint64_t(hi);
}

__host__ __device__ bool faceKeyLess(const FaceOcc& a, const FaceOcc& b) {
    for (uint32_t i = 0; i < 4; ++i) {
        if (a.key[i] != b.key[i]) {
            return a.key[i] < b.key[i];
        }
    }
    if (a.cell != b.cell) {
        return a.cell < b.cell;
    }
    return a.localFace < b.localFace;
}

struct FaceOccLess {
    __host__ __device__ bool operator()(const FaceOcc& a, const FaceOcc& b) const {
        return faceKeyLess(a, b);
    }
};

struct EdgeRefLess {
    __host__ __device__ bool operator()(const EdgeRef& a, const EdgeRef& b) const {
        if (a.key != b.key) {
            return a.key < b.key;
        }
        if (a.face != b.face) {
            return a.face < b.face;
        }
        return a.localEdge < b.localEdge;
    }
};

struct MaxIfFlag {
    const uint32_t* flags;

    __host__ __device__ uint32_t operator()(uint32_t i) const {
        return flags[i] != 0 ? i : 0u;
    }
};

__device__ uint32_t decodeIndex(int32_t encoded) {
    return encoded >= 0 ? static_cast<uint32_t>(encoded) : static_cast<uint32_t>(-encoded - 1);
}

__device__ int32_t encodeIndex(uint32_t index, bool positive) {
    return positive ? static_cast<int32_t>(index) : -static_cast<int32_t>(index) - 1;
}

__device__ bool sameFaceKey(const FaceOcc& a, const FaceOcc& b) {
    return a.key[0] == b.key[0] &&
           a.key[1] == b.key[1] &&
           a.key[2] == b.key[2] &&
           a.key[3] == b.key[3];
}

__device__ bool sameOrientedQuad(const uint32_t* a, const uint32_t* b) {
    for (uint32_t shift = 0; shift < 4; ++shift) {
        bool ok = true;
        for (uint32_t i = 0; i < 4; ++i) {
            if (a[i] != b[(i + shift) & 3u]) {
                ok = false;
                break;
            }
        }
        if (ok) {
            return true;
        }
    }
    return false;
}

__device__ bool reversedOrientedQuad(const uint32_t* a, const uint32_t* b) {
    for (uint32_t shift = 0; shift < 4; ++shift) {
        bool ok = true;
        for (uint32_t i = 0; i < 4; ++i) {
            if (a[i] != b[(shift + 4u - i) & 3u]) {
                ok = false;
                break;
            }
        }
        if (ok) {
            return true;
        }
    }
    return false;
}

__device__ void sort4(uint32_t* v) {
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = i + 1; j < 4; ++j) {
            if (v[j] < v[i]) {
                const uint32_t tmp = v[i];
                v[i] = v[j];
                v[j] = tmp;
            }
        }
    }
}

__global__ void generateFaceOccsKernel(
    const uint32_t* cells,
    FaceOcc* occs,
    uint32_t cellCount) {
    constexpr uint32_t faces[6][4] = {
        {0, 3, 2, 1},
        {4, 5, 6, 7},
        {0, 1, 5, 4},
        {1, 2, 6, 5},
        {2, 3, 7, 6},
        {3, 0, 4, 7}
    };

    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cellCount * 6u) {
        return;
    }

    const uint32_t cell = i / 6u;
    const uint32_t localFace = i % 6u;
    FaceOcc occ{};
    occ.cell = cell;
    occ.localFace = localFace;
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t v = cells[cell * 8u + faces[localFace][j]];
        occ.verts[j] = v;
        occ.key[j] = v;
    }
    sort4(occ.key);
    occs[i] = occ;
}

__global__ void flagUniqueFacesKernel(
    const FaceOcc* occs,
    uint32_t* flags,
    uint32_t faceOccCount) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= faceOccCount) {
        return;
    }
    flags[i] = (i == 0 || !sameFaceKey(occs[i], occs[i - 1])) ? 1 : 0;
}

__global__ void fillCellFacesAndUniqueFacesKernel(
    const FaceOcc* occs,
    const uint32_t* faceIds,
    const uint32_t* groupStarts,
    int32_t* cellFaces,
    uint32_t* uniqueFaceVerts,
    uint32_t faceOccCount) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= faceOccCount) {
        return;
    }

    const uint32_t faceId = faceIds[i];
    const FaceOcc current = occs[i];
    const FaceOcc canonical = occs[groupStarts[i]];
    bool positive = true;
    if (i != groupStarts[i]) {
        if (reversedOrientedQuad(current.verts, canonical.verts)) {
            positive = false;
        } else if (sameOrientedQuad(current.verts, canonical.verts)) {
            positive = true;
        }
    }

    cellFaces[current.cell * 6u + current.localFace] = encodeIndex(faceId, positive);

    if (i == groupStarts[i]) {
        for (uint32_t j = 0; j < 4; ++j) {
            uniqueFaceVerts[faceId * 4u + j] = current.verts[j];
        }
    }
}

__global__ void generateEdgeRefsKernel(
    const uint32_t* uniqueFaceVerts,
    EdgeRef* edgeRefs,
    uint32_t faceCount) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= faceCount * 4u) {
        return;
    }

    const uint32_t face = i / 4u;
    const uint32_t localEdge = i & 3u;
    const uint32_t a = uniqueFaceVerts[face * 4u + localEdge];
    const uint32_t b = uniqueFaceVerts[face * 4u + ((localEdge + 1u) & 3u)];
    EdgeRef ref{};
    ref.key = edgeKey(a, b);
    ref.face = face;
    ref.localEdge = localEdge;
    ref.positive = a < b ? 1 : 0;
    edgeRefs[i] = ref;
}

__global__ void flagUniqueEdgesKernel(
    const EdgeRef* refs,
    uint32_t* flags,
    uint32_t edgeRefCount) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= edgeRefCount) {
        return;
    }
    flags[i] = (i == 0 || refs[i].key != refs[i - 1].key) ? 1 : 0;
}

__global__ void fillEdgesAndFaceEdgesKernel(
    const EdgeRef* refs,
    const uint32_t* edgeIds,
    const uint32_t* edgeFlags,
    CudaEdge* edges,
    int32_t* faceEdges,
    uint32_t edgeRefCount) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= edgeRefCount) {
        return;
    }

    const uint32_t edgeId = edgeIds[i];
    const EdgeRef ref = refs[i];
    faceEdges[ref.face * 4u + ref.localEdge] = encodeIndex(edgeId, ref.positive != 0);

    if (edgeFlags[i] != 0) {
        edges[edgeId] = CudaEdge{{
            static_cast<uint32_t>(ref.key >> 32),
            static_cast<uint32_t>(ref.key & 0xffffffffu)
        }};
    }
}

__global__ void countTransposeFixedRowsKernel(
    const int32_t* rowCols,
    uint32_t rowCount,
    uint32_t width,
    uint32_t* colOffsets) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rowCount * width) {
        return;
    }
    const uint32_t col = decodeIndex(rowCols[i]);
    atomicAdd(&colOffsets[col + 1u], 1u);
}

__global__ void scatterTransposeFixedRowsKernel(
    const int32_t* rowCols,
    uint32_t rowCount,
    uint32_t width,
    uint32_t* cursor,
    int32_t* colRows) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rowCount * width) {
        return;
    }
    const uint32_t row = i / width;
    const int32_t encoded = rowCols[i];
    const uint32_t col = decodeIndex(encoded);
    const uint32_t pos = atomicAdd(&cursor[col], 1u);
    colRows[pos] = encodeIndex(row, encoded >= 0);
}

__global__ void countVertEdgesKernel(
    const CudaEdge* edges,
    uint32_t edgeCount,
    uint32_t* vertOffsets) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) {
        return;
    }
    atomicAdd(&vertOffsets[edges[e].v[0] + 1u], 1u);
    atomicAdd(&vertOffsets[edges[e].v[1] + 1u], 1u);
}

__global__ void scatterVertEdgesKernel(
    const CudaEdge* edges,
    uint32_t edgeCount,
    uint32_t* cursor,
    int32_t* vertEdges) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) {
        return;
    }
    const uint32_t p0 = atomicAdd(&cursor[edges[e].v[0]], 1u);
    vertEdges[p0] = encodeIndex(e, true);
    const uint32_t p1 = atomicAdd(&cursor[edges[e].v[1]], 1u);
    vertEdges[p1] = encodeIndex(e, false);
}

__global__ void faceSurfKernel(
    const uint32_t* faceCellsOffset,
    uint8_t* faceOnSurf,
    uint32_t faceCount) {
    const uint32_t f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= faceCount) {
        return;
    }
    faceOnSurf[f] = (faceCellsOffset[f + 1u] - faceCellsOffset[f]) == 1u ? 1 : 0;
}

__global__ void edgeSurfKernel(
    const uint32_t* edgeFacesOffset,
    const int32_t* edgeFaces,
    const uint8_t* faceOnSurf,
    uint8_t* edgeOnSurf,
    uint32_t edgeCount) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= edgeCount) {
        return;
    }
    uint8_t surf = 0;
    for (uint32_t p = edgeFacesOffset[e]; p < edgeFacesOffset[e + 1u]; ++p) {
        if (faceOnSurf[decodeIndex(edgeFaces[p])] != 0) {
            surf = 1;
            break;
        }
    }
    edgeOnSurf[e] = surf;
}

__global__ void vertSurfKernel(
    const uint32_t* vertEdgesOffset,
    const int32_t* vertEdges,
    const uint8_t* edgeOnSurf,
    uint8_t* vertOnSurf,
    uint32_t vertexCount) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vertexCount) {
        return;
    }
    uint8_t surf = 0;
    for (uint32_t p = vertEdgesOffset[v]; p < vertEdgesOffset[v + 1u]; ++p) {
        if (edgeOnSurf[decodeIndex(vertEdges[p])] != 0) {
            surf = 1;
            break;
        }
    }
    vertOnSurf[v] = surf;
}

std::vector<uint32_t> copyOffsets(const thrust::device_vector<uint32_t>& offsets) {
    thrust::host_vector<uint32_t> host = offsets;
    return std::vector<uint32_t>(host.begin(), host.end());
}

std::vector<bool> copyBoolFlags(const thrust::device_vector<uint8_t>& flags) {
    thrust::host_vector<uint8_t> host = flags;
    std::vector<bool> out(host.size(), false);
    for (std::size_t i = 0; i < host.size(); ++i) {
        out[i] = host[i] != 0;
    }
    return out;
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

uint32_t blocksFor(uint32_t count);

void buildTcscFromTcsrCuda(
    MeshBlock& block,
    const thrust::device_vector<CudaEdge>& edges,
    const thrust::device_vector<int32_t>& faceEdges,
    const thrust::device_vector<int32_t>& cellFaces,
    uint32_t vertexCount,
    uint32_t edgeCount,
    uint32_t faceCount,
    uint32_t cellCount,
    bool keepHostConnectivity) {
    thrust::device_vector<uint32_t> edgeFacesOffset(edgeCount + 1u, 0);
    countTransposeFixedRowsKernel<<<blocksFor(faceCount * 4u), 256>>>(
        thrust::raw_pointer_cast(faceEdges.data()),
        faceCount,
        4u,
        thrust::raw_pointer_cast(edgeFacesOffset.data()));
    checkCuda(cudaGetLastError(), "count edgeFaces transpose launch");
    thrust::inclusive_scan(edgeFacesOffset.begin(), edgeFacesOffset.end(), edgeFacesOffset.begin());
    thrust::device_vector<uint32_t> edgeFacesCursor = edgeFacesOffset;
    thrust::device_vector<int32_t> edgeFaces(std::size_t(faceCount) * 4);
    scatterTransposeFixedRowsKernel<<<blocksFor(faceCount * 4u), 256>>>(
        thrust::raw_pointer_cast(faceEdges.data()),
        faceCount,
        4u,
        thrust::raw_pointer_cast(edgeFacesCursor.data()),
        thrust::raw_pointer_cast(edgeFaces.data()));
    checkCuda(cudaGetLastError(), "scatter edgeFaces transpose launch");

    thrust::device_vector<uint32_t> faceCellsOffset(faceCount + 1u, 0);
    countTransposeFixedRowsKernel<<<blocksFor(cellCount * 6u), 256>>>(
        thrust::raw_pointer_cast(cellFaces.data()),
        cellCount,
        6u,
        thrust::raw_pointer_cast(faceCellsOffset.data()));
    checkCuda(cudaGetLastError(), "count faceCells transpose launch");
    thrust::inclusive_scan(faceCellsOffset.begin(), faceCellsOffset.end(), faceCellsOffset.begin());
    thrust::device_vector<uint32_t> faceCellsCursor = faceCellsOffset;
    thrust::device_vector<int32_t> faceCells(std::size_t(cellCount) * 6);
    scatterTransposeFixedRowsKernel<<<blocksFor(cellCount * 6u), 256>>>(
        thrust::raw_pointer_cast(cellFaces.data()),
        cellCount,
        6u,
        thrust::raw_pointer_cast(faceCellsCursor.data()),
        thrust::raw_pointer_cast(faceCells.data()));
    checkCuda(cudaGetLastError(), "scatter faceCells transpose launch");

    thrust::device_vector<uint32_t> vertEdgesOffset(vertexCount + 1u, 0);
    countVertEdgesKernel<<<blocksFor(edgeCount), 256>>>(
        thrust::raw_pointer_cast(edges.data()),
        edgeCount,
        thrust::raw_pointer_cast(vertEdgesOffset.data()));
    checkCuda(cudaGetLastError(), "countVertEdgesKernel launch");
    thrust::inclusive_scan(vertEdgesOffset.begin(), vertEdgesOffset.end(), vertEdgesOffset.begin());
    thrust::device_vector<uint32_t> vertEdgesCursor = vertEdgesOffset;
    thrust::device_vector<int32_t> vertEdges(std::size_t(edgeCount) * 2);
    scatterVertEdgesKernel<<<blocksFor(edgeCount), 256>>>(
        thrust::raw_pointer_cast(edges.data()),
        edgeCount,
        thrust::raw_pointer_cast(vertEdgesCursor.data()),
        thrust::raw_pointer_cast(vertEdges.data()));
    checkCuda(cudaGetLastError(), "scatterVertEdgesKernel launch");

    thrust::device_vector<uint8_t> faceOnSurf(faceCount, 0);
    thrust::device_vector<uint8_t> edgeOnSurf(edgeCount, 0);
    thrust::device_vector<uint8_t> vertOnSurf(vertexCount, 0);
    faceSurfKernel<<<blocksFor(faceCount), 256>>>(
        thrust::raw_pointer_cast(faceCellsOffset.data()),
        thrust::raw_pointer_cast(faceOnSurf.data()),
        faceCount);
    checkCuda(cudaGetLastError(), "faceSurfKernel launch");
    edgeSurfKernel<<<blocksFor(edgeCount), 256>>>(
        thrust::raw_pointer_cast(edgeFacesOffset.data()),
        thrust::raw_pointer_cast(edgeFaces.data()),
        thrust::raw_pointer_cast(faceOnSurf.data()),
        thrust::raw_pointer_cast(edgeOnSurf.data()),
        edgeCount);
    checkCuda(cudaGetLastError(), "edgeSurfKernel launch");
    vertSurfKernel<<<blocksFor(vertexCount), 256>>>(
        thrust::raw_pointer_cast(vertEdgesOffset.data()),
        thrust::raw_pointer_cast(vertEdges.data()),
        thrust::raw_pointer_cast(edgeOnSurf.data()),
        thrust::raw_pointer_cast(vertOnSurf.data()),
        vertexCount);
    checkCuda(cudaGetLastError(), "vertSurfKernel launch");
    checkCuda(cudaStreamSynchronize(0), "buildTcscFromTcsrCuda sync");

    auto cache = std::make_shared<MeshBlockDeviceConnectivity>();
    cache->vertexCount = vertexCount;
    cache->edgeCount = edgeCount;
    cache->faceCount = faceCount;
    cache->cellCount = cellCount;
    cache->verts = toCudaVec3(block.vertsPos);
    cache->cellCentroids = toCudaVec3(block.cellCentroids);
    cache->cells = toCudaHex(block.cellVerts);
    cache->edgeVerts = edges;
    cache->faceEdges = faceEdges;
    cache->cellFaces = cellFaces;
    cache->vertEdges = vertEdges;
    cache->edgeFaces = edgeFaces;
    cache->faceCells = faceCells;
    const std::vector<uint32_t> edgeVertsOffset = makeFixedOffsets(edgeCount, 2u);
    const std::vector<uint32_t> faceEdgesOffset = makeFixedOffsets(faceCount, 4u);
    const std::vector<uint32_t> cellFacesOffset = makeFixedOffsets(cellCount, 6u);
    cache->edgeVertsOffset.assign(edgeVertsOffset.begin(), edgeVertsOffset.end());
    cache->faceEdgesOffset.assign(faceEdgesOffset.begin(), faceEdgesOffset.end());
    cache->cellFacesOffset.assign(cellFacesOffset.begin(), cellFacesOffset.end());
    cache->vertEdgesOffset = vertEdgesOffset;
    cache->edgeFacesOffset = edgeFacesOffset;
    cache->faceCellsOffset = faceCellsOffset;
    cache->vertOnSurf = vertOnSurf;
    cache->edgeOnSurf = edgeOnSurf;
    cache->faceOnSurf = faceOnSurf;
    block.deviceConnectivity = std::move(cache);

    block.faceOnSurf = copyBoolFlags(faceOnSurf);

    if (!keepHostConnectivity) {
        return;
    }

    block.vertEdges = copyEncodedVector(vertEdges);
    block.edgeFaces = copyEncodedVector(edgeFaces);
    block.faceCells = copyEncodedVector(faceCells);
    block.vertEdgesOffset = copyOffsets(vertEdgesOffset);
    block.edgeFacesOffset = copyOffsets(edgeFacesOffset);
    block.faceCellsOffset = copyOffsets(faceCellsOffset);
    fillNumsFromOffsets(block.vertEdgesOffset, block.vertEdgesNums);
    fillNumsFromOffsets(block.edgeFacesOffset, block.edgeFacesNums);
    fillNumsFromOffsets(block.faceCellsOffset, block.faceCellsNums);
    block.edgeOnSurf = copyBoolFlags(edgeOnSurf);
    block.vertOnSurf = copyBoolFlags(vertOnSurf);
}

uint32_t blocksFor(uint32_t count) {
    return (count + 255u) / 256u;
}

} // namespace

void buildConnectivityCuda(MeshBlock& block, bool keepHostConnectivity) {
    MeshBlockBuildTiming timing;
    const auto totalBegin = std::chrono::steady_clock::now();
    const uint32_t vertexCount = static_cast<uint32_t>(block.vertsPos.size());
    const uint32_t cellCount = static_cast<uint32_t>(block.cellVerts.size());
    if (vertexCount == 0 || cellCount == 0) {
        block.lastBuildTiming = timing;
        return;
    }

    std::vector<uint32_t> flatCells(std::size_t(cellCount) * 8);
    for (uint32_t c = 0; c < cellCount; ++c) {
        for (uint32_t i = 0; i < 8; ++i) {
            flatCells[std::size_t(c) * 8 + i] = block.cellVerts[c][i];
        }
    }

    uint32_t* deviceCells = nullptr;
    try {
        const auto uploadBegin = std::chrono::steady_clock::now();
        deviceCells = copyToDevice(flatCells, "cudaMemcpy cells");
        const auto uploadEnd = std::chrono::steady_clock::now();
        timing.connectivityInputUploadMs = elapsedMs(uploadBegin, uploadEnd);

        const auto localEntityBegin = std::chrono::steady_clock::now();
        const uint32_t faceOccCount = cellCount * 6u;
        thrust::device_vector<FaceOcc> faceOccs(faceOccCount);
        generateFaceOccsKernel<<<blocksFor(faceOccCount), 256>>>(
            deviceCells,
            thrust::raw_pointer_cast(faceOccs.data()),
            cellCount);
        checkCuda(cudaGetLastError(), "generateFaceOccsKernel launch");

        thrust::sort(faceOccs.begin(), faceOccs.end(), FaceOccLess{});

        thrust::device_vector<uint32_t> faceFlags(faceOccCount);
        flagUniqueFacesKernel<<<blocksFor(faceOccCount), 256>>>(
            thrust::raw_pointer_cast(faceOccs.data()),
            thrust::raw_pointer_cast(faceFlags.data()),
            faceOccCount);
        checkCuda(cudaGetLastError(), "flagUniqueFacesKernel launch");

        thrust::device_vector<uint32_t> faceIds(faceOccCount);
        thrust::inclusive_scan(faceFlags.begin(), faceFlags.end(), faceIds.begin());
        thrust::transform(faceIds.begin(), faceIds.end(), thrust::make_constant_iterator(1u), faceIds.begin(), thrust::minus<uint32_t>());
        const uint32_t faceCount = faceIds.back() + 1u;

        thrust::device_vector<uint32_t> groupStart(faceOccCount);
        thrust::transform(
            thrust::make_counting_iterator<uint32_t>(0),
            thrust::make_counting_iterator<uint32_t>(faceOccCount),
            groupStart.begin(),
            MaxIfFlag{thrust::raw_pointer_cast(faceFlags.data())});
        thrust::inclusive_scan(groupStart.begin(), groupStart.end(), groupStart.begin(), thrust::maximum<uint32_t>());

        thrust::device_vector<int32_t> cellFaces(std::size_t(cellCount) * 6);
        thrust::device_vector<uint32_t> uniqueFaceVerts(std::size_t(faceCount) * 4);
        fillCellFacesAndUniqueFacesKernel<<<blocksFor(faceOccCount), 256>>>(
            thrust::raw_pointer_cast(faceOccs.data()),
            thrust::raw_pointer_cast(faceIds.data()),
            thrust::raw_pointer_cast(groupStart.data()),
            thrust::raw_pointer_cast(cellFaces.data()),
            thrust::raw_pointer_cast(uniqueFaceVerts.data()),
            faceOccCount);
        checkCuda(cudaGetLastError(), "fillCellFacesAndUniqueFacesKernel launch");

        const uint32_t edgeRefCount = faceCount * 4u;
        thrust::device_vector<EdgeRef> edgeRefs(edgeRefCount);
        generateEdgeRefsKernel<<<blocksFor(edgeRefCount), 256>>>(
            thrust::raw_pointer_cast(uniqueFaceVerts.data()),
            thrust::raw_pointer_cast(edgeRefs.data()),
            faceCount);
        checkCuda(cudaGetLastError(), "generateEdgeRefsKernel launch");

        thrust::sort(edgeRefs.begin(), edgeRefs.end(), EdgeRefLess{});

        thrust::device_vector<uint32_t> edgeFlags(edgeRefCount);
        flagUniqueEdgesKernel<<<blocksFor(edgeRefCount), 256>>>(
            thrust::raw_pointer_cast(edgeRefs.data()),
            thrust::raw_pointer_cast(edgeFlags.data()),
            edgeRefCount);
        checkCuda(cudaGetLastError(), "flagUniqueEdgesKernel launch");

        thrust::device_vector<uint32_t> edgeIds(edgeRefCount);
        thrust::inclusive_scan(edgeFlags.begin(), edgeFlags.end(), edgeIds.begin());
        thrust::transform(edgeIds.begin(), edgeIds.end(), thrust::make_constant_iterator(1u), edgeIds.begin(), thrust::minus<uint32_t>());
        const uint32_t edgeCount = edgeIds.back() + 1u;

        thrust::device_vector<CudaEdge> edges(edgeCount);
        thrust::device_vector<int32_t> faceEdges(std::size_t(faceCount) * 4);
        fillEdgesAndFaceEdgesKernel<<<blocksFor(edgeRefCount), 256>>>(
            thrust::raw_pointer_cast(edgeRefs.data()),
            thrust::raw_pointer_cast(edgeIds.data()),
            thrust::raw_pointer_cast(edgeFlags.data()),
            thrust::raw_pointer_cast(edges.data()),
            thrust::raw_pointer_cast(faceEdges.data()),
            edgeRefCount);
        checkCuda(cudaGetLastError(), "fillEdgesAndFaceEdgesKernel launch");
        const auto localEntityEnd = std::chrono::steady_clock::now();
        timing.localEntityConstructionMs = elapsedMs(localEntityBegin, localEntityEnd);

        const auto hostMaterializeBegin = std::chrono::steady_clock::now();
        thrust::host_vector<CudaEdge> hostEdges = edges;
        block.edgeVerts.resize(hostEdges.size());
        for (std::size_t e = 0; e < hostEdges.size(); ++e) {
            block.edgeVerts[e] = MeshBlock::EdgeVerts{hostEdges[e].v[0], hostEdges[e].v[1]};
        }

        block.cellFaces = copyEncodedVector(cellFaces);
        block.faceEdges = copyEncodedVector(faceEdges);

        block.edgeVertsOffset = makeFixedOffsets(edgeCount, 2u);
        block.faceEdgesOffset = makeFixedOffsets(faceCount, 4u);
        block.cellFacesOffset = makeFixedOffsets(cellCount, 6u);

        fillNumsFromOffsets(block.edgeVertsOffset, block.edgeNums);
        fillNumsFromOffsets(block.faceEdgesOffset, block.faceEdgesNums);
        fillNumsFromOffsets(block.cellFacesOffset, block.cellFacesNums);
        const auto hostMaterializeEnd = std::chrono::steady_clock::now();
        timing.topDownHostMaterializeMs = elapsedMs(hostMaterializeBegin, hostMaterializeEnd);

        // Explicit TCSR -> TCSC GPU stage: transpose top-down adjacency and
        // derive bottom-up adjacency/surface flags before downstream compute.
        const auto tcscBegin = std::chrono::steady_clock::now();
        buildTcscFromTcsrCuda(
            block,
            edges,
            faceEdges,
            cellFaces,
            vertexCount,
            edgeCount,
            faceCount,
            cellCount,
            keepHostConnectivity);
        const auto tcscEnd = std::chrono::steady_clock::now();
        timing.tcscConstructionMs = elapsedMs(tcscBegin, tcscEnd);
        timing.totalConnectivityMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
        block.lastBuildTiming = timing;

        cudaFree(deviceCells);
    } catch (...) {
        timing.totalConnectivityMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
        block.lastBuildTiming = timing;
        cudaFree(deviceCells);
        throw;
    }
}

} // namespace meshblock
