#include "MeshQualityCuda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace meshblock::quality {
namespace {

constexpr float kDegenerateEdgeLengthEpsilon = 1.0e-12f;

void checkCuda(cudaError_t error, const char* context) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(error));
    }
}

struct DeviceVec3 {
    float x;
    float y;
    float z;
};

__device__ DeviceVec3 sub(DeviceVec3 a, DeviceVec3 b) {
    return DeviceVec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

__device__ DeviceVec3 cross(DeviceVec3 a, DeviceVec3 b) {
    return DeviceVec3{
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

__device__ float dot(DeviceVec3 a, DeviceVec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ float norm(DeviceVec3 v) {
    return sqrtf(dot(v, v));
}

__device__ float clampUnit(float value) {
    if (value < -1.0f) {
        return -1.0f;
    }
    if (value > 1.0f) {
        return 1.0f;
    }
    return value;
}

__device__ float scaledJacobianAtCorner(const DeviceVec3* p,
                                        const unsigned int* neighbors,
                                        unsigned int corner,
                                        bool& degenerate) {
    const unsigned int base = corner * 3u;
    const DeviceVec3 e0 = sub(p[neighbors[base + 0u]], p[corner]);
    const DeviceVec3 e1 = sub(p[neighbors[base + 1u]], p[corner]);
    const DeviceVec3 e2 = sub(p[neighbors[base + 2u]], p[corner]);
    const float l0 = norm(e0);
    const float l1 = norm(e1);
    const float l2 = norm(e2);
    if (l0 <= kDegenerateEdgeLengthEpsilon ||
        l1 <= kDegenerateEdgeLengthEpsilon ||
        l2 <= kDegenerateEdgeLengthEpsilon) {
        degenerate = true;
        return 0.0f;
    }
    const float denom = l0 * l1 * l2;
    return clampUnit(dot(cross(e0, e1), e2) / denom);
}

__global__ void scaledJacobianKernel(const DeviceVec3* positions,
                                     const unsigned int* cells,
                                     unsigned int cellCount,
                                     float* values) {
    constexpr unsigned int kCornerNeighbors[24] = {
        1, 3, 4,
        2, 0, 5,
        3, 1, 6,
        0, 2, 7,
        7, 5, 0,
        4, 6, 1,
        5, 7, 2,
        6, 4, 3,
    };

    const unsigned int cellId = blockIdx.x * blockDim.x + threadIdx.x;
    if (cellId >= cellCount) {
        return;
    }

    DeviceVec3 p[8];
    const unsigned int cellBase = cellId * 8u;
    for (unsigned int i = 0; i < 8u; ++i) {
        p[i] = positions[cells[cellBase + i]];
    }

    bool degenerate = false;
    float value = 2.0f;
    for (unsigned int corner = 0; corner < 8u; ++corner) {
        value = fminf(value, scaledJacobianAtCorner(p, kCornerNeighbors, corner, degenerate));
    }
    values[cellId] = value == 2.0f ? 0.0f : value;
}

ScaledJacobianResult summarizeValues(std::vector<float> values) {
    ScaledJacobianResult result;
    result.values = std::move(values);
    result.colorValues = result.values;
    if (result.values.empty()) {
        return result;
    }

    result.minValue = std::numeric_limits<float>::max();
    result.maxValue = std::numeric_limits<float>::lowest();
    double sum = 0.0;
    for (float value : result.values) {
        result.minValue = std::min(result.minValue, value);
        result.maxValue = std::max(result.maxValue, value);
        sum += value;
        if (value < 0.0f) {
            ++result.invertedCount;
        }
        if (std::abs(value) <= 1.0e-6f) {
            ++result.degenerateCount;
        }
    }
    result.meanValue = sum / static_cast<double>(result.values.size());
    return result;
}

} // namespace

ScaledJacobianResult computeScaledJacobianCuda(const std::vector<Vec3>& positions,
                                               const std::vector<MeshBlock::Hex>& cells) {
    if (cells.empty()) {
        return {};
    }

    std::vector<DeviceVec3> packedPositions;
    packedPositions.reserve(positions.size());
    for (const Vec3& p : positions) {
        packedPositions.push_back(DeviceVec3{p[0], p[1], p[2]});
    }

    DeviceVec3* devicePositions = nullptr;
    unsigned int* deviceCells = nullptr;
    float* deviceValues = nullptr;

    const std::size_t positionBytes = packedPositions.size() * sizeof(DeviceVec3);
    const std::size_t cellBytes = cells.size() * sizeof(MeshBlock::Hex);
    const std::size_t valueBytes = cells.size() * sizeof(float);

    try {
        checkCuda(cudaMalloc(&devicePositions, positionBytes), "cudaMalloc quality positions");
        checkCuda(cudaMalloc(&deviceCells, cellBytes), "cudaMalloc quality cells");
        checkCuda(cudaMalloc(&deviceValues, valueBytes), "cudaMalloc quality values");
        checkCuda(cudaMemcpy(devicePositions, packedPositions.data(), positionBytes, cudaMemcpyHostToDevice),
                  "cudaMemcpy quality positions");
        checkCuda(cudaMemcpy(deviceCells, cells.data(), cellBytes, cudaMemcpyHostToDevice),
                  "cudaMemcpy quality cells");

        constexpr unsigned int kBlockSize = 256;
        const unsigned int cellCount = static_cast<unsigned int>(cells.size());
        const unsigned int gridSize = (cellCount + kBlockSize - 1u) / kBlockSize;
        scaledJacobianKernel<<<gridSize, kBlockSize>>>(devicePositions, deviceCells, cellCount, deviceValues);
        checkCuda(cudaGetLastError(), "scaled Jacobian kernel launch");
        checkCuda(cudaDeviceSynchronize(), "scaled Jacobian kernel");

        std::vector<float> values(cells.size(), 0.0f);
        checkCuda(cudaMemcpy(values.data(), deviceValues, valueBytes, cudaMemcpyDeviceToHost),
                  "cudaMemcpy quality values");

        cudaFree(deviceValues);
        cudaFree(deviceCells);
        cudaFree(devicePositions);
        return summarizeValues(std::move(values));
    } catch (...) {
        cudaFree(deviceValues);
        cudaFree(deviceCells);
        cudaFree(devicePositions);
        throw;
    }
}

} // namespace meshblock::quality
