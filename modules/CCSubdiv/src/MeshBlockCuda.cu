#include "MeshBlockCuda.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace meshblock {
namespace {

struct CudaVec3 {
    float x;
    float y;
    float z;
};

struct CudaHex {
    uint32_t v[8];
};

void checkCuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + " failed: " + cudaGetErrorString(result));
    }
}

__global__ void computeHexCentroidsKernel(
    const CudaVec3* verts,
    const CudaHex* cells,
    CudaVec3* centroids,
    uint32_t cellCount) {
    const uint32_t cellId = blockIdx.x * blockDim.x + threadIdx.x;
    if (cellId >= cellCount) {
        return;
    }

    const CudaHex cell = cells[cellId];
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    for (uint32_t i = 0; i < 8; ++i) {
        const CudaVec3 p = verts[cell.v[i]];
        x += p.x;
        y += p.y;
        z += p.z;
    }

    centroids[cellId] = CudaVec3{x / 8.0f, y / 8.0f, z / 8.0f};
}

} // namespace

std::vector<Vec3> computeHexCentroidsCuda(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells) {
    std::vector<Vec3> centroids(cells.size());
    if (cells.empty()) {
        return centroids;
    }

    std::vector<CudaVec3> hostVerts;
    hostVerts.reserve(verts.size());
    for (const Vec3& p : verts) {
        hostVerts.push_back(CudaVec3{p[0], p[1], p[2]});
    }

    std::vector<CudaHex> hostCells(cells.size());
    for (std::size_t c = 0; c < cells.size(); ++c) {
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t vertex = cells[c][i];
            if (vertex >= verts.size()) {
                throw std::runtime_error("Hexahedra vertex index out of range");
            }
            hostCells[c].v[i] = vertex;
        }
    }

    CudaVec3* deviceVerts = nullptr;
    CudaHex* deviceCells = nullptr;
    CudaVec3* deviceCentroids = nullptr;

    try {
        checkCuda(cudaMalloc(&deviceVerts, hostVerts.size() * sizeof(CudaVec3)), "cudaMalloc verts");
        checkCuda(cudaMalloc(&deviceCells, hostCells.size() * sizeof(CudaHex)), "cudaMalloc cells");
        checkCuda(cudaMalloc(&deviceCentroids, cells.size() * sizeof(CudaVec3)), "cudaMalloc centroids");

        checkCuda(cudaMemcpy(
                      deviceVerts,
                      hostVerts.data(),
                      hostVerts.size() * sizeof(CudaVec3),
                      cudaMemcpyHostToDevice),
                  "cudaMemcpy verts");
        checkCuda(cudaMemcpy(
                      deviceCells,
                      hostCells.data(),
                      hostCells.size() * sizeof(CudaHex),
                      cudaMemcpyHostToDevice),
                  "cudaMemcpy cells");

        constexpr uint32_t threadsPerBlock = 256;
        const uint32_t blockCount =
            static_cast<uint32_t>((cells.size() + threadsPerBlock - 1) / threadsPerBlock);
        computeHexCentroidsKernel<<<blockCount, threadsPerBlock>>>(
            deviceVerts,
            deviceCells,
            deviceCentroids,
            static_cast<uint32_t>(cells.size()));
        checkCuda(cudaGetLastError(), "computeHexCentroidsKernel launch");
        checkCuda(cudaStreamSynchronize(0), "computeHexCentroidsKernel sync");

        std::vector<CudaVec3> hostCentroids(cells.size());
        checkCuda(cudaMemcpy(
                      hostCentroids.data(),
                      deviceCentroids,
                      hostCentroids.size() * sizeof(CudaVec3),
                      cudaMemcpyDeviceToHost),
                  "cudaMemcpy centroids");

        for (std::size_t i = 0; i < hostCentroids.size(); ++i) {
            centroids[i] = Vec3(hostCentroids[i].x, hostCentroids[i].y, hostCentroids[i].z);
        }
    } catch (...) {
        cudaFree(deviceCentroids);
        cudaFree(deviceCells);
        cudaFree(deviceVerts);
        throw;
    }

    cudaFree(deviceCentroids);
    cudaFree(deviceCells);
    cudaFree(deviceVerts);
    return centroids;
}

} // namespace meshblock
