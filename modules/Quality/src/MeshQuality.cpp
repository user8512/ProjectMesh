#include "MeshQuality.h"

#ifdef PROJECTMESH_ENABLE_CUDA
#include "MeshQualityCuda.cuh"
#endif

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace meshblock::quality {
namespace {

constexpr double kDegenerateEdgeEpsilon = 1.0e-14;

constexpr std::array<std::array<uint32_t, 3>, 8> kCornerNeighbors = {{
    {{1, 3, 4}},
    {{2, 0, 5}},
    {{3, 1, 6}},
    {{0, 2, 7}},
    {{7, 5, 0}},
    {{4, 6, 1}},
    {{5, 7, 2}},
    {{6, 4, 3}},
}};

float scaledJacobianAtCorner(const std::array<Vec3, 8>& p,
                             uint32_t corner,
                             bool& degenerate) {
    const auto& neighbors = kCornerNeighbors[corner];
    const Vec3 e0 = p[neighbors[0]] - p[corner];
    const Vec3 e1 = p[neighbors[1]] - p[corner];
    const Vec3 e2 = p[neighbors[2]] - p[corner];

    const double l0 = e0.norm();
    const double l1 = e1.norm();
    const double l2 = e2.norm();
    const double denom = l0 * l1 * l2;
    if (denom <= kDegenerateEdgeEpsilon) {
        degenerate = true;
        return 0.0f;
    }

    const double value = e0.cross(e1).dot(e2) / denom;
    return static_cast<float>(std::clamp(value, -1.0, 1.0));
}

float scaledJacobianForHex(const std::vector<Vec3>& positions,
                           const MeshBlock::Hex& cell,
                           bool& degenerate) {
    std::array<Vec3, 8> p{};
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t vertex = cell[i];
        if (vertex >= positions.size()) {
            throw std::runtime_error("Cell vertex index out of range while computing scaled Jacobian");
        }
        p[i] = positions[vertex];
    }

    float value = std::numeric_limits<float>::max();
    for (uint32_t corner = 0; corner < 8; ++corner) {
        value = std::min(value, scaledJacobianAtCorner(p, corner, degenerate));
    }
    return value == std::numeric_limits<float>::max() ? 0.0f : value;
}

} // namespace

ScaledJacobianResult computeScaledJacobianCpu(const std::vector<Vec3>& positions,
                                              const std::vector<MeshBlock::Hex>& cells) {
    ScaledJacobianResult result;
    result.values.resize(cells.size(), 0.0f);
    if (cells.empty()) {
        return result;
    }

    result.minValue = std::numeric_limits<float>::max();
    result.maxValue = std::numeric_limits<float>::lowest();
    double sum = 0.0;

    for (uint32_t cellId = 0; cellId < cells.size(); ++cellId) {
        bool degenerate = false;
        const float value = scaledJacobianForHex(positions, cells[cellId], degenerate);
        result.values[cellId] = value;
        result.minValue = std::min(result.minValue, value);
        result.maxValue = std::max(result.maxValue, value);
        sum += value;
        if (value < 0.0f) {
            ++result.invertedCount;
        }
        if (degenerate || std::abs(value) <= 1.0e-6f) {
            ++result.degenerateCount;
        }
    }

    result.meanValue = sum / static_cast<double>(cells.size());
    return result;
}

ScaledJacobianResult computeScaledJacobianGpu(const std::vector<Vec3>& positions,
                                              const std::vector<MeshBlock::Hex>& cells) {
#ifdef PROJECTMESH_ENABLE_CUDA
    return computeScaledJacobianCuda(positions, cells);
#else
    return computeScaledJacobianCpu(positions, cells);
#endif
}

} // namespace meshblock::quality
