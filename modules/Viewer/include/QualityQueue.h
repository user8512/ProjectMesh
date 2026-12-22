#pragma once

#include "MeshDocument.h"
#include "MeshQuality.h"
#include "QualityStatistics.h"

#include <array>
#include <chrono>
#include <future>
#include <memory>
#include <optional>

namespace meshblock::viewer {

using quality::QualityMetric;
inline constexpr std::array qualityMetrics{
    QualityMetric::ScaledJacobian, QualityMetric::Skewness, QualityMetric::AspectRatio
};
inline constexpr char subdivisionUndoLabel[] = "Subdiv";
inline constexpr char laplacianUndoLabel[] = "Laplacian";
inline constexpr char caeUndoLabel[] = "CAE_Optimize";

using QualityClock = std::chrono::steady_clock;
using QualityData = std::shared_ptr<const quality::HexQualityResult>;
using RawQuality = std::shared_ptr<const std::vector<float>>;
using QualityCache = std::array<QualityData, qualityMetrics.size()>;
struct PreparedSource;
// CPU-only preparation. Never capture live viewer state or issue GL calls.
using PrepareSource = std::shared_ptr<PreparedSource> (*)(const Mesh&);

std::size_t qualityIndex(QualityMetric metric);

enum class QualityView { Current, Change, NewLow };
enum QualityAction { Color, Histogram, Compare, ActionCount };
struct QualityRequest {
    QualityAction action;
    QualityMetric metric;
    std::optional<float> threshold;
    uint64_t id;
    uint64_t revision;
    QualityClock::time_point requested;
    PrepareSource prepare = nullptr;
    double longestFrame = 0;
    QualityView view = QualityView::Current;
    bool needsPair() const { return action == Compare || view != QualityView::Current; }
};

struct QualityWork {
    QualityRequest request{};
    workbench::MeshDocument::Snapshot current, previous;
    bool subdivision = false;
    bool cached = false;
    QualityData data;
    RawQuality before;
    std::shared_ptr<PreparedSource> source;
    std::vector<uint32_t> mask;
    std::vector<float> changes;
    double changeScale = 0;
    quality::QualityHistogram histogram;
    std::optional<quality::SubdivisionQualityComparison> subdivisionResult;
    std::optional<quality::SameTopologyQualityComparison> smoothingResult;
    QualityClock::time_point started, computed, summarized, finished;
};

// Only the UI thread owns the queue. The worker gets its own immutable inputs.
class QualityQueue {
public:
    explicit QualityQueue(const workbench::MeshDocument& doc, bool synchronous = false)
        : document(doc), synchronous(synchronous) {}

    void request(QualityAction action, QualityMetric metric, std::optional<float> threshold = {},
                 PrepareSource prepare = nullptr, QualityView view = QualityView::Current);
    void cancel(QualityAction action);
    void cancelAll();
    const std::optional<QualityRequest>& pending(QualityAction action) const { return slots[action]; }
    bool busy() const { return worker.valid(); }
    void recordFrame(double ms);
    const QualityCache& cache() const { return currentCache; }
    QualityAction runningAction() const { return running.action; }
    uint64_t discarded() const { return discardedCount; }

    // A nonblocking poll returns only results still matching their request and document.
    // Errors from obsolete jobs are discarded just like obsolete results.
    std::optional<QualityWork> poll();

private:
    const workbench::MeshDocument& document;
    bool synchronous;
    std::array<std::optional<QualityRequest>, ActionCount> slots;
    uint64_t sequence = 0;
    uint64_t discardedCount = 0;
    QualityRequest running{};
    std::future<QualityWork> worker;
    std::shared_ptr<PreparedSource> pendingSource;

    QualityCache currentCache{};
    std::array<RawQuality, qualityMetrics.size()> previousCache{};
    std::weak_ptr<const workbench::MeshDocumentState> cachedState;
    uint64_t cachedRevision = 0;
    void syncDocument();
    bool matches() const;
    bool startNext();
};

} // namespace meshblock::viewer
