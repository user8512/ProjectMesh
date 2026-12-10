#include "QualityStatistics.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace meshblock::quality {
namespace {

QualityHistogram histogramForMetric(QualityMetric metric,
                                    const std::vector<float>& values,
                                    const std::vector<float>* comparisonValues = nullptr) {
    QualityHistogram histogram;
    switch (metric) {
    case QualityMetric::ScaledJacobian:
        histogram.lower = -1.0;
        break;
    case QualityMetric::AspectRatio: {
        histogram.lower = 1.0;
        histogram.upper = 2.0;
        const auto extendRange = [&](const std::vector<float>& samples) {
            for (float value : samples) {
                if (std::isfinite(value)) {
                    histogram.upper = std::max(histogram.upper, static_cast<double>(value));
                }
            }
        };
        extendRange(values);
        if (comparisonValues) {
            extendRange(*comparisonValues);
        }
        break;
    }
    case QualityMetric::Skewness:
        break;
    case QualityMetric::None:
        throw std::invalid_argument("Select a quality metric");
    }
    return histogram;
}

void addSample(QualityHistogram& histogram, float value, bool lowQuality) {
    ++histogram.sampleCount;
    histogram.lowQualityCount += lowQuality;
    if (!std::isfinite(value)) {
        ++histogram.nonFiniteCount;
    } else if (value < histogram.lower) {
        ++histogram.belowRange;
    } else if (value > histogram.upper) {
        ++histogram.aboveRange;
    } else {
        const double fraction = (value - histogram.lower) / (histogram.upper - histogram.lower);
        const auto index = static_cast<std::size_t>(fraction * QualityHistogram::binCount);
        ++histogram.bins[std::min(index, QualityHistogram::binCount - 1)];
    }
}

} // namespace

bool isWorseThanQualityThreshold(QualityMetric metric, float value, float threshold) {
    switch (metric) {
    case QualityMetric::ScaledJacobian:
        return value < threshold;
    case QualityMetric::AspectRatio:
    case QualityMetric::Skewness:
        return value > threshold;
    case QualityMetric::None:
        return false;
    }
    return false;
}

double QualityHistogram::binEdge(std::size_t index) const {
    return lower + (upper - lower) * (static_cast<double>(index) / binCount);
}

QualityHistogram buildQualityHistogram(QualityMetric metric,
                                       const std::vector<float>& values,
                                       std::optional<float> threshold) {
    auto histogram = histogramForMetric(metric, values);
    for (float value : values) {
        addSample(histogram, value, threshold && isWorseThanQualityThreshold(metric, value, *threshold));
    }
    return histogram;
}

SubdivisionQualityComparison compareSubdivisionQuality(QualityMetric metric,
                                                        const std::vector<float>& parents,
                                                        const std::vector<float>& children,
                                                        float threshold) {
    SubdivisionQualityComparison comparison;
    const std::size_t childrenPerParent = comparison.parentsByLowQualityChildCount.size() - 1;
    if (children.size() % childrenPerParent != 0 || children.size() / childrenPerParent != parents.size()) {
        throw std::invalid_argument("Subdivision quality comparison requires exactly eight children per parent");
    }

    comparison.parents = histogramForMetric(metric, parents, &children);
    comparison.children = comparison.parents;
    comparison.worstChildren = comparison.parents;
    const bool lowerIsWorse = metric == QualityMetric::ScaledJacobian;

    for (std::size_t parent = 0; parent < parents.size(); ++parent) {
        const float parentValue = parents[parent];
        const bool lowQualityParent = isWorseThanQualityThreshold(metric, parentValue, threshold);
        addSample(comparison.parents, parentValue, lowQualityParent);

        std::size_t lowQualityChildren = 0;
        float worst = std::numeric_limits<float>::quiet_NaN();
        // Both subdivision paths assign each parent a contiguous group of eight child IDs.
        for (std::size_t child = 0; child < childrenPerParent; ++child) {
            const float value = children[parent * childrenPerParent + child];
            const bool lowQualityChild = isWorseThanQualityThreshold(metric, value, threshold);
            addSample(comparison.children, value, lowQualityChild);
            lowQualityChildren += lowQualityChild;
            if (!std::isnan(value) && (std::isnan(worst) || (lowerIsWorse ? value < worst : value > worst))) {
                worst = value;
            }
        }

        addSample(comparison.worstChildren, worst, lowQualityChildren > 0);
        ++comparison.parentsByLowQualityChildCount[lowQualityChildren];
        if (lowQualityChildren > 0) {
            if (lowQualityParent) {
                ++comparison.alreadyLowQualityParents;
            } else if (std::isnan(parentValue)) {
                ++comparison.unknownParentQualityRegions;
            } else {
                ++comparison.newlyLowQualityRegions;
            }
        }
    }
    return comparison;
}

} // namespace meshblock::quality
