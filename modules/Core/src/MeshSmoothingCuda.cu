#include "MeshSmoothingCuda.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace meshblock {
namespace {

struct DeviceVec3 {
    float x;
    float y;
    float z;
};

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

std::vector<DeviceVec3> packPositions(const std::vector<Vec3>& positions) {
    std::vector<DeviceVec3> packed;
    packed.reserve(positions.size());
    for (const Vec3& p : positions) {
        packed.push_back(DeviceVec3{p[0], p[1], p[2]});
    }
    return packed;
}

std::vector<Vec3> unpackPositions(const std::vector<DeviceVec3>& positions) {
    std::vector<Vec3> unpacked;
    unpacked.reserve(positions.size());
    for (const DeviceVec3& p : positions) {
        unpacked.push_back(Vec3(p.x, p.y, p.z));
    }
    return unpacked;
}

std::vector<uint32_t> packedEdges(const std::vector<MeshBlock::EdgeVerts>& edges) {
    std::vector<uint32_t> packed(edges.size() * 2);
    for (std::size_t e = 0; e < edges.size(); ++e) {
        packed[e * 2 + 0] = edges[e][0];
        packed[e * 2 + 1] = edges[e][1];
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

__global__ void laplacianSmoothKernel(const DeviceVec3* positions,
                                      const uint32_t* edgeVerts,
                                      const uint32_t* vertEdgesOffset,
                                      const int32_t* vertEdges,
                                      const uint32_t* globalVertIds,
                                      const uint8_t* globalBoundary,
                                      uint32_t vertexCount,
                                      uint32_t globalBoundaryCount,
                                      float lambda,
                                      uint8_t preserveBoundary,
                                      DeviceVec3* output) {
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

    DeviceVec3 sum{0.0f, 0.0f, 0.0f};
    uint32_t neighborCount = 0;
    for (uint32_t p = begin; p < end; ++p) {
        const uint32_t edge = decodeIndex(vertEdges[p]);
        const uint32_t a = edgeVerts[edge * 2 + 0];
        const uint32_t b = edgeVerts[edge * 2 + 1];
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
    const DeviceVec3 average{sum.x * invCount, sum.y * invCount, sum.z * invCount};
    const DeviceVec3 p = positions[v];
    output[v] = DeviceVec3{
        p.x + lambda * (average.x - p.x),
        p.y + lambda * (average.y - p.y),
        p.z + lambda * (average.z - p.z),
    };
}

} // namespace

std::vector<Vec3> laplacianSmoothCudaBlock(const MeshBlock& block,
                                           const std::vector<uint8_t>& globalBoundary,
                                           float lambda,
                                           bool preserveBoundary) {
    if (block.vertsPos.empty()) {
        return {};
    }

    const std::vector<DeviceVec3> hostPositions = packPositions(block.vertsPos);
    const std::vector<uint32_t> hostEdgeVerts = packedEdges(block.edgeVerts);
    const std::vector<uint32_t> hostGlobalIds = packedGlobalIds(block);

    DeviceVec3* devicePositions = nullptr;
    DeviceVec3* deviceOutput = nullptr;
    uint32_t* deviceEdgeVerts = nullptr;
    uint32_t* deviceVertEdgesOffset = nullptr;
    int32_t* deviceVertEdges = nullptr;
    uint32_t* deviceGlobalIds = nullptr;
    uint8_t* deviceGlobalBoundary = nullptr;

    try {
        devicePositions = copyToDevice(hostPositions, "cudaMemcpy smoothing positions");
        deviceEdgeVerts = copyToDevice(hostEdgeVerts, "cudaMemcpy smoothing edgeVerts");
        deviceVertEdgesOffset = copyToDevice(block.vertEdgesOffset, "cudaMemcpy smoothing vertEdgesOffset");
        deviceVertEdges = copyToDevice(block.vertEdges, "cudaMemcpy smoothing vertEdges");
        deviceGlobalIds = copyToDevice(hostGlobalIds, "cudaMemcpy smoothing global ids");
        deviceGlobalBoundary = copyToDevice(globalBoundary, "cudaMemcpy smoothing boundary");
        checkCuda(cudaMalloc(&deviceOutput, hostPositions.size() * sizeof(DeviceVec3)),
                  "cudaMalloc smoothing output");

        constexpr uint32_t kBlockSize = 256;
        const uint32_t vertexCount = static_cast<uint32_t>(hostPositions.size());
        const uint32_t gridSize = (vertexCount + kBlockSize - 1u) / kBlockSize;
        laplacianSmoothKernel<<<gridSize, kBlockSize>>>(
            devicePositions,
            deviceEdgeVerts,
            deviceVertEdgesOffset,
            deviceVertEdges,
            deviceGlobalIds,
            deviceGlobalBoundary,
            vertexCount,
            static_cast<uint32_t>(globalBoundary.size()),
            lambda,
            preserveBoundary ? 1 : 0,
            deviceOutput);
        checkCuda(cudaGetLastError(), "laplacian smoothing kernel launch");
        checkCuda(cudaDeviceSynchronize(), "laplacian smoothing kernel");

        std::vector<DeviceVec3> hostOutput(hostPositions.size());
        checkCuda(cudaMemcpy(hostOutput.data(),
                             deviceOutput,
                             hostOutput.size() * sizeof(DeviceVec3),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy smoothing output");

        cudaFree(deviceOutput);
        cudaFree(deviceGlobalBoundary);
        cudaFree(deviceGlobalIds);
        cudaFree(deviceVertEdges);
        cudaFree(deviceVertEdgesOffset);
        cudaFree(deviceEdgeVerts);
        cudaFree(devicePositions);
        return unpackPositions(hostOutput);
    } catch (...) {
        cudaFree(deviceOutput);
        cudaFree(deviceGlobalBoundary);
        cudaFree(deviceGlobalIds);
        cudaFree(deviceVertEdges);
        cudaFree(deviceVertEdgesOffset);
        cudaFree(deviceEdgeVerts);
        cudaFree(devicePositions);
        throw;
    }
}

} // namespace meshblock
