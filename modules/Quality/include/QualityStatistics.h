#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace meshblock::quality {

enum class QualityMetric { None, ScaledJacobian, AspectRatio, Skewness };

bool isWorseThanQualityThreshold(QualityMetric metric, float value, float threshold);

struct QualityHistogram {
    static constexpr std::size_t binCount = 24;
    std::array<std::size_t, binCount> bins{};
    double lower = 0.0;
    double upper = 1.0;
    std::size_t sampleCount = 0;
    std::size_t nonFiniteCount = 0;
    std::size_t belowRange = 0;
    std::size_t aboveRange = 0;
    std::size_t lowQualityCount = 0;

    double binEdge(std::size_t index) const;
};

QualityHistogram buildQualityHistogram(QualityMetric metric,
                                       const std::vector<float>& values,
                                       std::optional<float> threshold);

struct QualityDifferences {
    QualityHistogram histogram;
    std::size_t improved = 0;
    std::size_t worsened = 0;
    // Signed mean over finite pairs, with improvements represented by positive changes.
    double meanChange = 0.0;
    // Relative to the magnitude of the mean baseline over those same pairs.
    std::optional<double> relativeMeanChangePercent;
};

struct SameTopologyQualityComparison {
    QualityHistogram before;
    QualityHistogram after;
    QualityDifferences differences;
};

// Both arrays must use the same cell order.
SameTopologyQualityComparison compareSameTopologyQuality(QualityMetric metric,
                                                         const std::vector<float>& before,
                                                         const std::vector<float>& after,
                                                         float threshold,
                                                         std::vector<float>* normalizedChanges = nullptr);

struct SubdivisionQualityComparison {
    QualityHistogram parents;
    QualityHistogram children;
    QualityHistogram worstChildren;
    // One difference per parent. Positive values indicate improved quality.
    QualityDifferences worstChildDifferences;
    std::array<std::size_t, 9> parentsByLowQualityChildCount{};
    std::size_t alreadyLowQualityParents = 0;
    std::size_t newlyLowQualityRegions = 0;
    std::size_t unknownParentQualityRegions = 0;
};

SubdivisionQualityComparison compareSubdivisionQuality(QualityMetric metric,
                                                        const std::vector<float>& parents,
                                                        const std::vector<float>& children,
                                                        float threshold,
                                                        std::vector<float>* normalizedChanges = nullptr);

} // namespace meshblock::quality
