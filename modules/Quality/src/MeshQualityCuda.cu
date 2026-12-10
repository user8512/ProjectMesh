#include "MeshQuality.h"
#include "MeshQualityCuda.cuh"

#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace meshblock::quality {
namespace {

using namespace device;

enum class Metric { ScaledJacobian, AspectRatio, Skewness };

void checkCuda(cudaError_t error, const char* context) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(error));
    }
}

__device__ float aspectRatio(const DeviceVec3* points, bool& degenerate) {
    constexpr unsigned int edges[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0},
        {4, 5}, {5, 6}, {6, 7}, {7, 4},
        {0, 4}, {1, 5}, {2, 6}, {3, 7},
    };
    float shortest = CUDART_INF_F;
    float longest = 0.0f;
    for (const auto& edge : edges) {
        const float length = norm(sub(points[edge[1]], points[edge[0]]));
        shortest = fminf(shortest, length);
        longest = fmaxf(longest, length);
    }
    degenerate = shortest <= kDegenerateEdgeEpsilon;
    return degenerate ? CUDART_INF_F : static_cast<float>(static_cast<double>(longest) / shortest);
}

__device__ float skewness(const DeviceVec3* points, bool& degenerate) {
    float value = 0.0f;
    for (unsigned int corner = 0; corner < 8; ++corner) {
        DeviceVec3 edges[3];
        cornerEdges(points, corner, edges);
        const float lengths[3] = {norm(edges[0]), norm(edges[1]), norm(edges[2])};
        for (unsigned int a = 0; a < 3; ++a) {
            for (unsigned int b = a + 1; b < 3; ++b) {
                const double denom = static_cast<double>(lengths[a]) * lengths[b];
                if (denom <= kDegenerateEdgeEpsilon) {
                    degenerate = true;
                    return 1.0f;
                }
                const float cosine = static_cast<float>(dot(edges[a], edges[b]) / denom);
                value = fmaxf(value, fabsf(clampUnit(cosine)));
            }
        }
    }
    return value;
}

struct CellQuality {
    float value;
    bool degenerate;
};

__global__ void qualityKernel(const DeviceVec3* positions,
                              const unsigned int* cells,
                              unsigned int cellCount,
                              Metric metric,
                              CellQuality* output) {
    const unsigned int cellId = blockIdx.x * blockDim.x + threadIdx.x;
    if (cellId >= cellCount) {
        return;
    }

    DeviceVec3 points[8];
    const std::size_t cellBase = std::size_t(cellId) * 8;
    for (unsigned int i = 0; i < 8; ++i) {
        points[i] = positions[cells[cellBase + i]];
    }

    CellQuality result{};
    switch (metric) {
        case Metric::ScaledJacobian:
            result.value = scaledJacobian(points, result.degenerate);
            result.degenerate = result.degenerate || fabsf(result.value) <= 1.0e-6f;
            break;
        case Metric::AspectRatio:
            result.value = aspectRatio(points, result.degenerate);
            break;
        case Metric::Skewness:
            result.value = skewness(points, result.degenerate);
            break;
    }
    output[cellId] = result;
}

float displayScore(float value, Metric metric) {
    switch (metric) {
        case Metric::AspectRatio: return std::clamp((5.0f - value) / 4.0f, 0.0f, 1.0f);
        case Metric::Skewness: return std::clamp(1.0f - value, 0.0f, 1.0f);
        case Metric::ScaledJacobian: return value;
    }
    return 0.0f;
}

HexQualityResult summarizeValues(const std::vector<CellQuality>& values, Metric metric) {
    HexQualityResult result;
    result.values.reserve(values.size());
    result.rawValues.reserve(values.size());
    result.minValue = std::numeric_limits<float>::infinity();
    result.maxValue = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    for (const CellQuality& cell : values) {
        result.rawValues.push_back(cell.value);
        result.values.push_back(displayScore(cell.value, metric));
        result.minValue = std::min(result.minValue, cell.value);
        result.maxValue = std::max(result.maxValue, cell.value);
        sum += cell.value;
        result.invertedCount += cell.value < 0.0f;
        result.degenerateCount += cell.degenerate;
    }
    result.meanValue = sum / static_cast<double>(values.size());
    return result;
}

HexQualityResult computeQualityCuda(const std::vector<Vec3>& positions,
                                    const std::vector<MeshBlock::Hex>& cells,
                                    Metric metric) {
    if (cells.empty()) {
        return {};
    }

    for (const MeshBlock::Hex& cell : cells) {
        for (uint32_t vertex : cell) {
            if (vertex >= positions.size()) {
                throw std::runtime_error("Cell vertex index out of range while computing quality");
            }
        }
    }

    std::vector<DeviceVec3> packedPositions;
    packedPositions.reserve(positions.size());
    for (const Vec3& p : positions) {
        packedPositions.push_back(DeviceVec3{p[0], p[1], p[2]});
    }

    DeviceVec3* devicePositions = nullptr;
    unsigned int* deviceCells = nullptr;
    CellQuality* deviceValues = nullptr;

    const std::size_t positionBytes = packedPositions.size() * sizeof(DeviceVec3);
    const std::size_t cellBytes = cells.size() * sizeof(MeshBlock::Hex);
    const std::size_t valueBytes = cells.size() * sizeof(CellQuality);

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
        qualityKernel<<<gridSize, kBlockSize>>>(devicePositions, deviceCells, cellCount, metric, deviceValues);
        checkCuda(cudaGetLastError(), "quality kernel launch");
        checkCuda(cudaDeviceSynchronize(), "quality kernel");

        std::vector<CellQuality> values(cells.size());
        checkCuda(cudaMemcpy(values.data(), deviceValues, valueBytes, cudaMemcpyDeviceToHost),
                  "cudaMemcpy quality values");

        HexQualityResult result = summarizeValues(values, metric);
        cudaFree(deviceValues);
        cudaFree(deviceCells);
        cudaFree(devicePositions);
        return result;
    } catch (...) {
        cudaFree(deviceValues);
        cudaFree(deviceCells);
        cudaFree(devicePositions);
        throw;
    }
}

} // namespace

ScaledJacobianResult computeScaledJacobianGpu(const std::vector<Vec3>& positions,
                                              const std::vector<MeshBlock::Hex>& cells) {
    return computeQualityCuda(positions, cells, Metric::ScaledJacobian);
}

AspectRatioResult computeAspectRatioGpu(const std::vector<Vec3>& positions,
                                        const std::vector<MeshBlock::Hex>& cells) {
    return computeQualityCuda(positions, cells, Metric::AspectRatio);
}

SkewnessResult computeSkewnessGpu(const std::vector<Vec3>& positions,
                                  const std::vector<MeshBlock::Hex>& cells) {
    return computeQualityCuda(positions, cells, Metric::Skewness);
}

} // namespace meshblock::quality
