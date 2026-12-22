#include "QualityQueue.h"

#include <cmath>
#include <limits>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace meshblock;
using namespace meshblock::workbench;
using namespace meshblock::viewer;
using namespace meshblock::quality;

constexpr auto sj = QualityMetric::ScaledJacobian;
constexpr auto skew = QualityMetric::Skewness;
constexpr auto aspect = QualityMetric::AspectRatio;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// One parent or a 2x2x2 subdivision. Moving one corner changes quality without renumbering.
Mesh grid(int n, float shift = 0) {
    std::vector<Vec3> points;
    std::vector<MeshBlock::Hex> cells;
    auto id = [n](int x, int y, int z) {
        return static_cast<uint32_t>(x + (n + 1) * (y + (n + 1) * z));
    };
    for (int z = 0; z <= n; ++z)
        for (int y = 0; y <= n; ++y)
            for (int x = 0; x <= n; ++x) {
                points.emplace_back(float(x)/n, float(y)/n, float(z)/n);
                if (x < n && y < n && z < n)
                    cells.push_back({id(x,y,z), id(x+1,y,z), id(x+1,y+1,z), id(x,y+1,z),
                                     id(x,y,z+1), id(x+1,y,z+1), id(x+1,y+1,z+1), id(x,y+1,z+1)});
            }
    points.back()[0] += shift;
    return Mesh(std::move(points), std::move(cells));
}

void launch(QualityQueue& queue, QualityAction action, QualityMetric metric, std::optional<float> t = {}) {
    queue.request(action, metric, t);
    check(!queue.poll() && queue.busy(), "expected an outstanding background job");
}

QualityWork finish(QualityQueue& queue) {
    const auto deadline = QualityClock::now() + std::chrono::seconds(20);
    while (QualityClock::now() < deadline) {
        if (auto result = queue.poll()) return std::move(*result);
        std::this_thread::yield();
    }
    throw std::runtime_error("timed out waiting for a matching result");
}

void expectDiscard(QualityQueue& queue) {
    const auto count = queue.discarded();
    while (queue.busy()) {
        check(!queue.poll(), "obsolete result submitted");
        std::this_thread::yield();
    }
    check(queue.discarded() == count + 1, "discard count mismatch");
}

void metricAndThreshold() {
    MeshDocument doc(grid(2, 0.35f), "test");
    QualityQueue queue(doc), sync(doc, true);
    launch(queue, Color, sj);
    queue.request(Color, aspect);
    queue.request(Color, skew);
    auto result = finish(queue);
    check(result.request.metric == skew && !result.cached && queue.discarded() == 1,
          "metric switch committed a superseded request");
    check(!queue.cache()[qualityIndex(sj)] && !queue.cache()[qualityIndex(aspect)],
          "obsolete metric cached");
    for (auto metric : qualityMetrics) {
        sync.request(Color, metric);
        const auto reference = sync.poll();
        check(reference.has_value(), "sync baseline deferred a request");
        launch(queue, Color, metric, 0.1f);
        for (int i = 0; i < 20; ++i) queue.request(Color, metric, i * 0.01f);
        const float threshold = metric == aspect ? 1.1f : metric == sj ? 0.95f : 0.3f;
        queue.request(Color, metric, threshold);
        auto filtered = finish(queue);
        check(filtered.data->rawValues == reference->data->rawValues &&
              filtered.data->values == reference->data->values, "quality array mismatch");
        check(filtered.mask.size() == 8 && filtered.request.threshold == threshold, "wrong filter version");
        std::size_t low = 0;
        for (std::size_t i = 0; i < filtered.mask.size(); ++i) {
            const float v = reference->data->rawValues[i];
            const bool expected = metric == sj ? v < threshold : v > threshold;
            check(filtered.mask[i] == static_cast<uint32_t>(expected), "incorrect cell mask");
            low += expected;
        }
        check(low > 0 && low < 8, "test grid should exercise both filter outcomes");
        launch(queue, Histogram, metric, 0.01f);
        queue.request(Histogram, metric, threshold);
        auto hist = finish(queue);
        sync.request(Histogram, metric, threshold);
        check(hist.cached && hist.data == filtered.data && hist.histogram.lowQualityCount == low &&
              hist.histogram.bins == sync.poll()->histogram.bins, "histogram/cache mismatch");
    }
    launch(queue, Histogram, sj, 0.5f);
    queue.cancel(Histogram);
    expectDiscard(queue);
    std::cout << "PASS metric switches, filter coalescing, histograms and cancellation\n";
}

void changeViews() {
    for (auto metric : qualityMetrics) {
        std::vector<float> changes;
        const float inf = std::numeric_limits<float>::infinity();
        compareSameTopologyQuality(metric, {1, 2, 3, inf}, {3, 1, 3, 1}, 1, &changes);
        const float sign = metric == sj ? 1.f : -1.f;
        check(changes[0] == sign && changes[1] == -0.5f * sign && changes[2] == 0 &&
              std::isnan(changes[3]), "signed difference or nonfinite value");
    }
    MeshDocument doc(grid(1), "parent");
    QualityQueue queue(doc);
    doc.replaceCurrent({grid(2, 0.35f), "child", 1}, subdivisionUndoLabel);
    queue.request(Color, sj, 1.f, nullptr, QualityView::NewLow);
    auto child = finish(queue);
    check(child.changes == std::vector<float>(8, -1.f) &&
          child.mask == std::vector<uint32_t>({0,0,0,0,0,0,0,1}), "parent color or child threshold equality");
    doc.replaceCurrent({grid(2, 0.5f), "smooth", 1}, laplacianUndoLabel);
    queue.request(Color, sj, 1.f, nullptr, QualityView::NewLow);
    auto smooth = finish(queue);
    check(smooth.changes.back() == -1 && smooth.mask == std::vector<uint32_t>(8, 0),
          "existing low quality counted again");
    doc.replaceCurrent({grid(2), "optimized", 1}, caeUndoLabel);
    queue.request(Color, sj, {}, nullptr, QualityView::Change);
    auto optimized = finish(queue);
    check(optimized.changes.back() == 1 && optimized.changes.front() == 0 &&
          optimized.mask.empty(), "same topology change mapping");
    queue.request(Color, sj, {}, nullptr, QualityView::Change);
    check(!queue.poll() && queue.busy(), "change job not asynchronous");
    doc.undo();
    expectDiscard(queue);
    std::cout << "PASS signed differences, parent mapping, individual masks and undo\n";
}

void documentChanges() {
    MeshDocument doc(grid(1), "parent");
    QualityQueue queue(doc);
    launch(queue, Color, sj);
    queue.request(Histogram, sj, 0.4f);
    doc.replaceCurrent({grid(2), "import", 0}, "Import");
    expectDiscard(queue);
    check(!queue.pending(Histogram) && !queue.cache()[qualityIndex(sj)], "import kept pending data");
    launch(queue, Color, sj);
    check(doc.undo(), "import undo failed");
    expectDiscard(queue);
    const auto parent = doc.snapshot();
    launch(queue, Color, sj);
    doc.replaceCurrent({grid(2), "temporary", 1}, subdivisionUndoLabel);
    check(doc.undo() && doc.snapshot() == parent, "undo did not restore original snapshot");
    expectDiscard(queue); // Even a return to the same snapshot invalidates the old request.

    launch(queue, Color, sj);
    auto original = finish(queue);
    doc.replaceCurrent({grid(2, 0.35f), "child", 1}, subdivisionUndoLabel);
    launch(queue, Compare, sj, 0.95f);
    auto comparison = finish(queue);
    check(comparison.before.get() == &original.data->rawValues && comparison.subdivisionResult &&
          comparison.subdivisionResult->newlyLowQualityRegions == 1, "parent cache or comparison failed");
    launch(queue, Compare, sj, 0.99f);
    check(doc.undo(), "subdivision undo failed");
    doc.replaceCurrent({grid(2), "child", 1}, subdivisionUndoLabel);
    queue.request(Compare, sj, 0.95f);
    expectDiscard(queue);
    auto branch = finish(queue);
    check(branch.current == doc.snapshot() && branch.subdivisionResult &&
          branch.subdivisionResult->newlyLowQualityRegions == 0, "old branch won");
    doc.replaceCurrent({grid(2, 0.35f), "smooth", 1}, laplacianUndoLabel);
    launch(queue, Compare, sj, 0.95f);
    auto smooth = finish(queue);
    check(smooth.smoothingResult && smooth.smoothingResult->differences.worsened == 1, "smoothing mismatch");
    doc.replaceCurrent({grid(2), "optimized", 1}, caeUndoLabel);
    launch(queue, Compare, sj, 0.95f);
    auto cae = finish(queue);
    check(cae.smoothingResult && cae.smoothingResult->differences.improved == 1, "optimization mismatch");
    std::cout << "PASS import, undo, re-edit, subdivision, smoothing and CAE pairs\n";
}

void failureAndShutdown() {
    MeshDocument doc(grid(1), "source");
    QualityQueue queue(doc);
    doc.replaceCurrent({grid(2), "bad topology", 0}, laplacianUndoLabel);
    launch(queue, Compare, skew, 0.5f);
    bool failed = false;
    try { finish(queue); } catch (const std::runtime_error&) { failed = true; }
    check(failed && !queue.pending(Compare) && !queue.busy(), "worker error was not cleared");
    launch(queue, Compare, skew, 0.5f);
    doc.undo();
    doc.replaceCurrent({grid(1, 0.2f), "retry", 0}, laplacianUndoLabel);
    expectDiscard(queue); // An old exception must not invalidate a new comparison.
    launch(queue, Compare, skew, 0.5f);
    check(finish(queue).smoothingResult.has_value(), "retry failed");
    std::weak_ptr<const MeshDocumentState> retained;
    {
        QualityQueue closing(doc);
        retained = doc.snapshot();
        launch(closing, Color, sj);
        doc.replaceCurrent({grid(1), "new", 0}, "Import");
        doc.clearUndo();
    }
    check(retained.expired(), "closing leaked a snapshot");
    std::cout << "PASS failure, stale exception, retry and shutdown\n";
}
} // namespace

int main() {
    try {
        metricAndThreshold();
        changeViews();
        documentChanges();
        failureAndShutdown();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
