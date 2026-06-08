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

constexpr double kDegenerateEdgeLengthEpsilon = 1.0e-12;

constexpr std::array<std::array<uint32_t, 2>, 12> kHexEdges = {{
    {{0, 1}}, {{1, 2}}, {{2, 3}}, {{3, 0}},
    {{4, 5}}, {{5, 6}}, {{6, 7}}, {{7, 4}},
    {{0, 4}}, {{1, 5}}, {{2, 6}}, {{3, 7}},
}};

constexpr std::array<std::array<uint32_t, 4>, 6> kHexFaces = {{
    {{0, 1, 2, 3}},
    {{4, 5, 6, 7}},
    {{0, 4, 5, 1}},
    {{1, 5, 6, 2}},
    {{2, 6, 7, 3}},
    {{3, 7, 4, 0}},
}};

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
    if (l0 <= kDegenerateEdgeLengthEpsilon ||
        l1 <= kDegenerateEdgeLengthEpsilon ||
        l2 <= kDegenerateEdgeLengthEpsilon) {
        degenerate = true;
        return 0.0f;
    }

    const double denom = l0 * l1 * l2;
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

std::array<Vec3, 8> loadHexPoints(const std::vector<Vec3>& positions,
                                  const MeshBlock::Hex& cell,
                                  const char* metricName) {
    std::array<Vec3, 8> p{};
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t vertex = cell[i];
        if (vertex >= positions.size()) {
            throw std::runtime_error(std::string("Cell vertex index out of range while computing ") + metricName);
        }
        p[i] = positions[vertex];
    }
    return p;
}

float aspectRatioForHex(const std::array<Vec3, 8>& p, bool& degenerate) {
    double minLength = std::numeric_limits<double>::max();
    double maxLength = 0.0;
    for (const auto& edge : kHexEdges) {
        const double length = (p[edge[1]] - p[edge[0]]).norm();
        minLength = std::min(minLength, length);
        maxLength = std::max(maxLength, length);
    }
    if (minLength <= kDegenerateEdgeLengthEpsilon || maxLength <= kDegenerateEdgeLengthEpsilon) {
        degenerate = true;
        return std::numeric_limits<float>::infinity();
    }
    return static_cast<float>(maxLength / minLength);
}

float skewnessForFaceCorner(const std::array<Vec3, 8>& p,
                            uint32_t previous,
                            uint32_t corner,
                            uint32_t next,
                            bool& degenerate) {
    const Vec3 a = p[previous] - p[corner];
    const Vec3 b = p[next] - p[corner];
    const double la = a.norm();
    const double lb = b.norm();
    if (la <= kDegenerateEdgeLengthEpsilon || lb <= kDegenerateEdgeLengthEpsilon) {
        degenerate = true;
        return 1.0f;
    }

    const double cosine = std::clamp(a.dot(b) / (la * lb), -1.0, 1.0);
    const double angle = std::acos(cosine);
    constexpr double kHalfPi = 1.57079632679489661923;
    return static_cast<float>(std::clamp(std::abs(angle - kHalfPi) / kHalfPi, 0.0, 1.0));
}

float skewnessForHex(const std::array<Vec3, 8>& p, bool& degenerate) {
    float value = 0.0f;
    for (const auto& face : kHexFaces) {
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t previous = face[(i + 3) % 4];
            const uint32_t corner = face[i];
            const uint32_t next = face[(i + 1) % 4];
            value = std::max(value, skewnessForFaceCorner(p, previous, corner, next, degenerate));
        }
    }
    return value;
}

HexQualityResult makeEmptyResult(std::size_t cellCount) {
    HexQualityResult result;
    result.values.resize(cellCount, 0.0f);
    result.colorValues.resize(cellCount, 0.0f);
    return result;
}

void summarizeFiniteValues(HexQualityResult& result) {
    if (result.values.empty()) {
        return;
    }

    result.minValue = std::numeric_limits<float>::max();
    result.maxValue = std::numeric_limits<float>::lowest();
    double sum = 0.0;
    uint32_t finiteCount = 0;
    for (float value : result.values) {
        if (!std::isfinite(value)) {
            continue;
        }
        result.minValue = std::min(result.minValue, value);
        result.maxValue = std::max(result.maxValue, value);
        sum += value;
        ++finiteCount;
    }
    if (finiteCount == 0) {
        result.minValue = 0.0f;
        result.maxValue = 0.0f;
        result.meanValue = 0.0;
    } else {
        result.meanValue = sum / static_cast<double>(finiteCount);
    }
}

} // namespace

HexQualityResult computeScaledJacobianCpu(const std::vector<Vec3>& positions,
                                          const std::vector<MeshBlock::Hex>& cells) {
    HexQualityResult result = makeEmptyResult(cells.size());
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
        result.colorValues[cellId] = value;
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

HexQualityResult computeScaledJacobianGpu(const std::vector<Vec3>& positions,
                                          const std::vector<MeshBlock::Hex>& cells) {
#ifdef PROJECTMESH_ENABLE_CUDA
    return computeScaledJacobianCuda(positions, cells);
#else
    return computeScaledJacobianCpu(positions, cells);
#endif
}

HexQualityResult computeAspectRatioCpu(const std::vector<Vec3>& positions,
                                       const std::vector<MeshBlock::Hex>& cells) {
    HexQualityResult result = makeEmptyResult(cells.size());
    for (uint32_t cellId = 0; cellId < cells.size(); ++cellId) {
        bool degenerate = false;
        const std::array<Vec3, 8> p = loadHexPoints(positions, cells[cellId], "aspect ratio");
        const float value = aspectRatioForHex(p, degenerate);
        result.values[cellId] = value;
        result.colorValues[cellId] = std::isfinite(value) && value > 0.0f ? 1.0f / value : 0.0f;
        if (degenerate) {
            ++result.degenerateCount;
        }
    }
    summarizeFiniteValues(result);
    return result;
}

HexQualityResult computeAspectRatioGpu(const std::vector<Vec3>& positions,
                                       const std::vector<MeshBlock::Hex>& cells) {
    return computeAspectRatioCpu(positions, cells);
}

HexQualityResult computeSkewnessCpu(const std::vector<Vec3>& positions,
                                    const std::vector<MeshBlock::Hex>& cells) {
    HexQualityResult result = makeEmptyResult(cells.size());
    for (uint32_t cellId = 0; cellId < cells.size(); ++cellId) {
        bool degenerate = false;
        const std::array<Vec3, 8> p = loadHexPoints(positions, cells[cellId], "skewness");
        const float value = skewnessForHex(p, degenerate);
        result.values[cellId] = value;
        result.colorValues[cellId] = 1.0f - std::clamp(value, 0.0f, 1.0f);
        if (degenerate) {
            ++result.degenerateCount;
        }
    }
    summarizeFiniteValues(result);
    return result;
}

HexQualityResult computeSkewnessGpu(const std::vector<Vec3>& positions,
                                    const std::vector<MeshBlock::Hex>& cells) {
    return computeSkewnessCpu(positions, cells);
}

} // namespace meshblock::quality
