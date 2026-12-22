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

void addSample(QualityHistogram& histogram, double value, bool lowQuality) {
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

QualityDifferences comparePairedValues(QualityMetric metric,
                                       const std::vector<float>& before,
                                       const std::vector<float>& after,
                                       std::vector<float>* normalizedChanges) {
    const auto differenceAt = [&](std::size_t cell) {
        if (!std::isfinite(before[cell]) || !std::isfinite(after[cell])) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double difference = static_cast<double>(after[cell]) - before[cell];
        return metric == QualityMetric::ScaledJacobian ? difference : -difference;
    };
    QualityDifferences result;
    std::size_t validCount = 0;
    double changeSum = 0.0;
    double baselineSum = 0.0;
    double maxDifference = 0.0;
    for (std::size_t cell = 0; cell < before.size(); ++cell) {
        const double difference = differenceAt(cell);
        if (std::isfinite(difference)) {
            ++validCount;
            changeSum += difference;
            baselineSum += before[cell];
            maxDifference = std::max(maxDifference, std::abs(difference));
            result.improved += difference > 0.0;
            result.worsened += difference < 0.0;
        }
    }
    if (validCount > 0) {
        result.meanChange = changeSum / validCount;
        const double baselineMean = baselineSum / validCount;
        if (baselineMean != 0.0) {
            result.relativeMeanChangePercent = 100.0 * result.meanChange / std::abs(baselineMean);
        }
    }
    result.histogram.upper = maxDifference > 0.0 ? maxDifference : 1.0;
    result.histogram.lower = -result.histogram.upper;
    if (normalizedChanges) normalizedChanges->resize(before.size());
    for (std::size_t cell = 0; cell < before.size(); ++cell) {
        const double delta = differenceAt(cell);
        addSample(result.histogram, delta, false);
        if (normalizedChanges)
            (*normalizedChanges)[cell] = static_cast<float>(delta / result.histogram.upper);
    }
    return result;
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

SameTopologyQualityComparison compareSameTopologyQuality(QualityMetric metric,
                                                         const std::vector<float>& before,
                                                         const std::vector<float>& after,
                                                         float threshold,
                                                         std::vector<float>* normalizedChanges) {
    if (before.size() != after.size()) {
        throw std::invalid_argument("Quality comparison requires the same number of cells");
    }
    SameTopologyQualityComparison result;
    result.before = histogramForMetric(metric, before, &after);
    result.after = result.before;
    for (std::size_t cell = 0; cell < before.size(); ++cell) {
        addSample(result.before, before[cell], isWorseThanQualityThreshold(metric, before[cell], threshold));
        addSample(result.after, after[cell], isWorseThanQualityThreshold(metric, after[cell], threshold));
    }
    result.differences = comparePairedValues(metric, before, after, normalizedChanges);
    return result;
}

SubdivisionQualityComparison compareSubdivisionQuality(QualityMetric metric,
                                                        const std::vector<float>& parents,
                                                        const std::vector<float>& children,
                                                        float threshold,
                                                        std::vector<float>* normalizedChanges) {
    SubdivisionQualityComparison comparison;
    const std::size_t childrenPerParent = comparison.parentsByLowQualityChildCount.size() - 1;
    if (children.size() % childrenPerParent != 0 || children.size() / childrenPerParent != parents.size()) {
        throw std::invalid_argument("Subdivision quality comparison requires exactly eight children per parent");
    }

    comparison.parents = histogramForMetric(metric, parents, &children);
    comparison.children = comparison.parents;
    comparison.worstChildren = comparison.parents;
    const bool lowerIsWorse = metric == QualityMetric::ScaledJacobian;
    // Retain only the worst value per parent until the symmetric bin range is known.
    std::vector<float> worstChildValues;
    worstChildValues.reserve(parents.size());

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
        worstChildValues.push_back(worst);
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
    comparison.worstChildDifferences = comparePairedValues(metric, parents, worstChildValues, normalizedChanges);
    return comparison;
}

} // namespace meshblock::quality
