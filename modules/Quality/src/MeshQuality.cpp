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
#include <string>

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

constexpr std::array<std::array<uint32_t, 2>, 12> kHexEdges = {{
    {{0, 1}}, {{1, 2}}, {{2, 3}}, {{3, 0}},
    {{4, 5}}, {{5, 6}}, {{6, 7}}, {{7, 4}},
    {{0, 4}}, {{1, 5}}, {{2, 6}}, {{3, 7}},
}};

std::array<Vec3, 8> gatherHexPoints(const std::vector<Vec3>& positions,
                                    const MeshBlock::Hex& cell,
                                    const char* context) {
    std::array<Vec3, 8> p{};
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t vertex = cell[i];
        if (vertex >= positions.size()) {
            throw std::runtime_error(std::string("Cell vertex index out of range while computing ") + context);
        }
        p[i] = positions[vertex];
    }
    return p;
}

void updateSummary(HexQualityResult& result, float rawValue) {
    result.minValue = std::min(result.minValue, rawValue);
    result.maxValue = std::max(result.maxValue, rawValue);
    result.meanValue += rawValue;
}

float aspectRatioDisplayScore(float aspectRatio) {
    constexpr float kPoorAspectRatio = 5.0f;
    if (!std::isfinite(aspectRatio)) {
        return 0.0f;
    }
    return std::clamp((kPoorAspectRatio - aspectRatio) / (kPoorAspectRatio - 1.0f), 0.0f, 1.0f);
}

float skewnessDisplayScore(float skewness) {
    if (!std::isfinite(skewness)) {
        return 0.0f;
    }
    return std::clamp(1.0f - skewness, 0.0f, 1.0f);
}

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
    const std::array<Vec3, 8> p = gatherHexPoints(positions, cell, "scaled Jacobian");

    float value = std::numeric_limits<float>::max();
    for (uint32_t corner = 0; corner < 8; ++corner) {
        value = std::min(value, scaledJacobianAtCorner(p, corner, degenerate));
    }
    return value == std::numeric_limits<float>::max() ? 0.0f : value;
}

float aspectRatioForHex(const std::vector<Vec3>& positions,
                        const MeshBlock::Hex& cell,
                        bool& degenerate) {
    const std::array<Vec3, 8> p = gatherHexPoints(positions, cell, "aspect ratio");
    double minLength = std::numeric_limits<double>::max();
    double maxLength = 0.0;
    for (const auto& edge : kHexEdges) {
        const double length = static_cast<double>((p[edge[1]] - p[edge[0]]).norm());
        minLength = std::min(minLength, length);
        maxLength = std::max(maxLength, length);
    }
    if (minLength <= kDegenerateEdgeEpsilon) {
        degenerate = true;
        return std::numeric_limits<float>::infinity();
    }
    return static_cast<float>(maxLength / minLength);
}

float skewnessForHex(const std::vector<Vec3>& positions,
                     const MeshBlock::Hex& cell,
                     bool& degenerate) {
    const std::array<Vec3, 8> p = gatherHexPoints(positions, cell, "skewness");
    double skewness = 0.0;
    for (uint32_t corner = 0; corner < 8; ++corner) {
        const auto& neighbors = kCornerNeighbors[corner];
        const std::array<Vec3, 3> edges{{
            p[neighbors[0]] - p[corner],
            p[neighbors[1]] - p[corner],
            p[neighbors[2]] - p[corner],
        }};
        for (uint32_t a = 0; a < 3; ++a) {
            for (uint32_t b = a + 1; b < 3; ++b) {
                const double denom = static_cast<double>(edges[a].norm()) *
                                     static_cast<double>(edges[b].norm());
                if (denom <= kDegenerateEdgeEpsilon) {
                    degenerate = true;
                    return 1.0f;
                }
                const double cosine = static_cast<double>(edges[a].dot(edges[b])) / denom;
                skewness = std::max(skewness, std::abs(std::clamp(cosine, -1.0, 1.0)));
            }
        }
    }
    return static_cast<float>(std::clamp(skewness, 0.0, 1.0));
}

} // namespace

ScaledJacobianResult computeScaledJacobianCpu(const std::vector<Vec3>& positions,
                                              const std::vector<MeshBlock::Hex>& cells) {
    ScaledJacobianResult result;
    result.values.resize(cells.size(), 0.0f);
    result.rawValues.resize(cells.size(), 0.0f);
    if (cells.empty()) {
        return result;
    }

    result.minValue = std::numeric_limits<float>::max();
    result.maxValue = std::numeric_limits<float>::lowest();

    for (uint32_t cellId = 0; cellId < cells.size(); ++cellId) {
        bool degenerate = false;
        const float value = scaledJacobianForHex(positions, cells[cellId], degenerate);
        result.rawValues[cellId] = value;
        result.values[cellId] = value;
        updateSummary(result, value);
        if (value < 0.0f) {
            ++result.invertedCount;
        }
        if (degenerate || std::abs(value) <= 1.0e-6f) {
            ++result.degenerateCount;
        }
    }

    result.meanValue /= static_cast<double>(cells.size());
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

AspectRatioResult computeAspectRatioCpu(const std::vector<Vec3>& positions,
                                        const std::vector<MeshBlock::Hex>& cells) {
    AspectRatioResult result;
    result.values.resize(cells.size(), 0.0f);
    result.rawValues.resize(cells.size(), 0.0f);
    if (cells.empty()) {
        return result;
    }

    result.minValue = std::numeric_limits<float>::max();
    result.maxValue = std::numeric_limits<float>::lowest();
    for (uint32_t cellId = 0; cellId < cells.size(); ++cellId) {
        bool degenerate = false;
        const float value = aspectRatioForHex(positions, cells[cellId], degenerate);
        result.rawValues[cellId] = value;
        result.values[cellId] = aspectRatioDisplayScore(value);
        updateSummary(result, value);
        if (degenerate) {
            ++result.degenerateCount;
        }
    }
    result.meanValue /= static_cast<double>(cells.size());
    return result;
}

AspectRatioResult computeAspectRatioGpu(const std::vector<Vec3>& positions,
                                        const std::vector<MeshBlock::Hex>& cells) {
    return computeAspectRatioCpu(positions, cells);
}

SkewnessResult computeSkewnessCpu(const std::vector<Vec3>& positions,
                                  const std::vector<MeshBlock::Hex>& cells) {
    SkewnessResult result;
    result.values.resize(cells.size(), 0.0f);
    result.rawValues.resize(cells.size(), 0.0f);
    if (cells.empty()) {
        return result;
    }

    result.minValue = std::numeric_limits<float>::max();
    result.maxValue = std::numeric_limits<float>::lowest();
    for (uint32_t cellId = 0; cellId < cells.size(); ++cellId) {
        bool degenerate = false;
        const float value = skewnessForHex(positions, cells[cellId], degenerate);
        result.rawValues[cellId] = value;
        result.values[cellId] = skewnessDisplayScore(value);
        updateSummary(result, value);
        if (degenerate) {
            ++result.degenerateCount;
        }
    }
    result.meanValue /= static_cast<double>(cells.size());
    return result;
}

SkewnessResult computeSkewnessGpu(const std::vector<Vec3>& positions,
                                  const std::vector<MeshBlock::Hex>& cells) {
    return computeSkewnessCpu(positions, cells);
}

} // namespace meshblock::quality
