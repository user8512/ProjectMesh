#include "MeshSmoothingCuda.cuh"
#include "MeshBlockDeviceConnectivityCuda.cuh"

#include <cuda_runtime.h>
#include <thrust/device_vector.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace meshblock {
namespace {

void checkCuda(cudaError_t error, const char* context) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(error));
    }
}

template <typename T>
T* copyToDevice(const std::vector<T>& host, const char* context) {
    if (host.empty()) {
        return nullptr;
    }
    T* device = nullptr;
    checkCuda(cudaMalloc(&device, host.size() * sizeof(T)), context);
    checkCuda(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), context);
    return device;
}

std::vector<CudaVec3> packPositions(const std::vector<Vec3>& positions) {
    std::vector<CudaVec3> packed;
    packed.reserve(positions.size());
    for (const Vec3& p : positions) {
        packed.push_back(CudaVec3{p[0], p[1], p[2]});
    }
    return packed;
}

std::vector<Vec3> unpackPositions(const std::vector<CudaVec3>& positions) {
    std::vector<Vec3> unpacked;
    unpacked.reserve(positions.size());
    for (const CudaVec3& p : positions) {
        unpacked.push_back(Vec3(p.x, p.y, p.z));
    }
    return unpacked;
}

std::vector<CudaEdge> packedEdges(const std::vector<MeshBlock::EdgeVerts>& edges) {
    std::vector<CudaEdge> packed(edges.size());
    for (std::size_t e = 0; e < edges.size(); ++e) {
        packed[e] = CudaEdge{edges[e][0], edges[e][1]};
    }
    return packed;
}

std::vector<uint32_t> packedGlobalIds(const MeshBlock& block) {
    std::vector<uint32_t> ids(block.vertsPos.size());
    if (block.globalVertIds.size() == block.vertsPos.size()) {
        ids.assign(block.globalVertIds.begin(), block.globalVertIds.end());
    } else {
        for (uint32_t v = 0; v < ids.size(); ++v) {
            ids[v] = v;
        }
    }
    return ids;
}

__device__ uint32_t decodeIndex(int32_t encoded) {
    return encoded >= 0 ? static_cast<uint32_t>(encoded) : static_cast<uint32_t>(-encoded - 1);
}

__global__ void laplacianSmoothKernel(const CudaVec3* positions,
                                      const CudaEdge* edgeVerts,
                                      const uint32_t* vertEdgesOffset,
                                      const int32_t* vertEdges,
                                      const uint32_t* globalVertIds,
                                      const uint8_t* globalBoundary,
                                      uint32_t vertexCount,
                                      uint32_t globalBoundaryCount,
                                      float lambda,
                                      uint8_t preserveBoundary,
                                      CudaVec3* output) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vertexCount) {
        return;
    }

    const uint32_t globalVertex = globalVertIds[v];
    if (preserveBoundary != 0 &&
        globalVertex < globalBoundaryCount &&
        globalBoundary[globalVertex] != 0) {
        output[v] = positions[v];
        return;
    }

    const uint32_t begin = vertEdgesOffset[v];
    const uint32_t end = vertEdgesOffset[v + 1];
    if (begin == end) {
        output[v] = positions[v];
        return;
    }

    CudaVec3 sum{0.0f, 0.0f, 0.0f};
    uint32_t neighborCount = 0;
    for (uint32_t p = begin; p < end; ++p) {
        const uint32_t edge = decodeIndex(vertEdges[p]);
        const uint32_t a = edgeVerts[edge].v[0];
        const uint32_t b = edgeVerts[edge].v[1];
        const uint32_t other = a == v ? b : a;
        if (other >= vertexCount) {
            continue;
        }
        sum.x += positions[other].x;
        sum.y += positions[other].y;
        sum.z += positions[other].z;
        ++neighborCount;
    }

    if (neighborCount == 0) {
        output[v] = positions[v];
        return;
    }

    const float invCount = 1.0f / static_cast<float>(neighborCount);
    const CudaVec3 average{sum.x * invCount, sum.y * invCount, sum.z * invCount};
    const CudaVec3 p = positions[v];
    output[v] = CudaVec3{
        p.x + lambda * (average.x - p.x),
        p.y + lambda * (average.y - p.y),
        p.z + lambda * (average.z - p.z),
    };
}

} // namespace

struct MeshSmoothingDeviceBoundary {
    thrust::device_vector<uint8_t> values;
};

std::shared_ptr<MeshSmoothingDeviceBoundary> uploadSmoothingBoundaryMask(
    const std::vector<uint8_t>& globalBoundary) {
    auto boundary = std::make_shared<MeshSmoothingDeviceBoundary>();
    boundary->values = globalBoundary;
    return boundary;
}

std::vector<Vec3> laplacianSmoothCudaBlock(const MeshBlock& block,
                                           const std::shared_ptr<MeshSmoothingDeviceBoundary>& deviceBoundary,
                                           uint32_t globalBoundaryCount,
                                           float lambda,
                                           bool preserveBoundary) {
    if (block.vertsPos.empty()) {
        return {};
    }

    const std::vector<uint32_t> hostGlobalIds = packedGlobalIds(block);

    const bool useResidentConnectivity =
        block.deviceConnectivity != nullptr &&
        block.deviceConnectivity->vertexCount == block.vertsPos.size() &&
        !block.deviceConnectivity->verts.empty() &&
        !block.deviceConnectivity->edgeVerts.empty() &&
        !block.deviceConnectivity->vertEdgesOffset.empty() &&
        !block.deviceConnectivity->vertEdges.empty();

    std::vector<CudaVec3> hostPositions;
    std::vector<CudaEdge> hostEdgeVerts;
    CudaVec3* devicePositions = nullptr;
    CudaVec3* deviceOutput = nullptr;
    CudaEdge* deviceEdgeVerts = nullptr;
    uint32_t* deviceVertEdgesOffset = nullptr;
    int32_t* deviceVertEdges = nullptr;
    uint32_t* deviceGlobalIds = nullptr;

    try {
        if (useResidentConnectivity) {
            MeshBlockDeviceConnectivity& cache = *block.deviceConnectivity;
            devicePositions = thrust::raw_pointer_cast(cache.verts.data());
            deviceEdgeVerts = thrust::raw_pointer_cast(cache.edgeVerts.data());
            deviceVertEdgesOffset = thrust::raw_pointer_cast(cache.vertEdgesOffset.data());
            deviceVertEdges = thrust::raw_pointer_cast(cache.vertEdges.data());
        } else {
            hostPositions = packPositions(block.vertsPos);
            hostEdgeVerts = packedEdges(block.edgeVerts);
            devicePositions = copyToDevice(hostPositions, "cudaMemcpy smoothing positions");
            deviceEdgeVerts = copyToDevice(hostEdgeVerts, "cudaMemcpy smoothing edgeVerts");
            deviceVertEdgesOffset = copyToDevice(block.vertEdgesOffset, "cudaMemcpy smoothing vertEdgesOffset");
            deviceVertEdges = copyToDevice(block.vertEdges, "cudaMemcpy smoothing vertEdges");
        }
        deviceGlobalIds = copyToDevice(hostGlobalIds, "cudaMemcpy smoothing global ids");
        const uint8_t* deviceGlobalBoundary =
            deviceBoundary != nullptr && !deviceBoundary->values.empty()
                ? thrust::raw_pointer_cast(deviceBoundary->values.data())
                : nullptr;
        checkCuda(cudaMalloc(&deviceOutput, block.vertsPos.size() * sizeof(CudaVec3)),
                  "cudaMalloc smoothing output");

        constexpr uint32_t kBlockSize = 256;
        const uint32_t vertexCount = static_cast<uint32_t>(block.vertsPos.size());
        const uint32_t gridSize = (vertexCount + kBlockSize - 1u) / kBlockSize;
        laplacianSmoothKernel<<<gridSize, kBlockSize>>>(
            devicePositions,
            deviceEdgeVerts,
            deviceVertEdgesOffset,
            deviceVertEdges,
            deviceGlobalIds,
            deviceGlobalBoundary,
            vertexCount,
            globalBoundaryCount,
            lambda,
            preserveBoundary ? 1 : 0,
            deviceOutput);
        checkCuda(cudaGetLastError(), "laplacian smoothing kernel launch");
        checkCuda(cudaDeviceSynchronize(), "laplacian smoothing kernel");

        std::vector<CudaVec3> hostOutput(block.vertsPos.size());
        checkCuda(cudaMemcpy(hostOutput.data(),
                             deviceOutput,
                             hostOutput.size() * sizeof(CudaVec3),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy smoothing output");

        cudaFree(deviceOutput);
        cudaFree(deviceGlobalIds);
        if (!useResidentConnectivity) {
            cudaFree(deviceVertEdges);
            cudaFree(deviceVertEdgesOffset);
            cudaFree(deviceEdgeVerts);
            cudaFree(devicePositions);
        }
        return unpackPositions(hostOutput);
    } catch (...) {
        cudaFree(deviceOutput);
        cudaFree(deviceGlobalIds);
        if (!useResidentConnectivity) {
            cudaFree(deviceVertEdges);
            cudaFree(deviceVertEdgesOffset);
            cudaFree(deviceEdgeVerts);
            cudaFree(devicePositions);
        }
        throw;
    }
}

std::vector<Vec3> laplacianSmoothCudaBlock(const MeshBlock& block,
                                           const std::vector<uint8_t>& globalBoundary,
                                           float lambda,
                                           bool preserveBoundary) {
    return laplacianSmoothCudaBlock(
        block,
        uploadSmoothingBoundaryMask(globalBoundary),
        static_cast<uint32_t>(globalBoundary.size()),
        lambda,
        preserveBoundary);
}

} // namespace meshblock
