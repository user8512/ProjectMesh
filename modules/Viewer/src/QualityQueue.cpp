#include "QualityQueue.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace meshblock::viewer {
using namespace meshblock::quality;
namespace {

HexQualityResult computeQuality(QualityMetric metric, const meshblock::Mesh& mesh) {
    switch (metric) {
    case QualityMetric::ScaledJacobian:
        return computeScaledJacobianGpu(mesh.positions(), mesh.cells());
    case QualityMetric::AspectRatio:
        return computeAspectRatioGpu(mesh.positions(), mesh.cells());
    case QualityMetric::Skewness:
        return computeSkewnessGpu(mesh.positions(), mesh.cells());
    case QualityMetric::None:
        break;
    }
    throw std::invalid_argument("Select a quality metric");
}

QualityWork evaluate(QualityWork work) {
    work.started = QualityClock::now();
    const auto& req = work.request;
    const auto metric = req.metric;
    if (req.action == Compare) {
        if (!work.subdivision && work.previous->mesh.cells() != work.current->mesh.cells())
            throw std::runtime_error("操作前后的单元连接关系不同");
        if (!work.before)
            work.before = std::make_shared<std::vector<float>>(computeQuality(metric, work.previous->mesh).rawValues);
    }
    if (!work.data)
        work.data = std::make_shared<HexQualityResult>(computeQuality(metric, work.current->mesh));
    work.computed = QualityClock::now();
    const auto& raw = work.data->rawValues;
    if (req.action == Color && req.threshold) {
        work.mask.resize(raw.size());
        std::transform(raw.begin(), raw.end(), work.mask.begin(), [&](float v) {
            return isWorseThanQualityThreshold(metric, v, *req.threshold) ? 1u : 0u;
        });
    } else if (req.action == Histogram) {
        work.histogram = buildQualityHistogram(metric, raw, req.threshold);
    } else if (req.action == Compare) {
        if (work.subdivision)
            work.subdivisionResult = compareSubdivisionQuality(metric, *work.before, raw, *req.threshold);
        else
            work.smoothingResult = compareSameTopologyQuality(metric, *work.before, raw, *req.threshold);
    }
    work.summarized = QualityClock::now();
    if (req.prepare && !work.source) work.source = req.prepare(work.current->mesh);
    work.finished = QualityClock::now();
    return work;
}

} // namespace

std::size_t qualityIndex(QualityMetric metric) {
    const auto it = std::find(qualityMetrics.begin(), qualityMetrics.end(), metric);
    if (it == qualityMetrics.end()) throw std::invalid_argument("Select a quality metric");
    return it - qualityMetrics.begin();
}

void QualityQueue::syncDocument() {
    if (cachedRevision == document.revision() && cachedState.lock() == document.snapshot()) return;
    slots = {};
    pendingSource.reset();
    previousCache = {};
    // A replacement moves the old current state into the single undo slot.
    // Reuse its raw values only for the immediately following geometry operation.
    const auto previous = document.previousSnapshot();
    if (previous && previous == cachedState.lock() && document.undoLabel() != "Import") {
        for (std::size_t i = 0; i < currentCache.size(); ++i) {
            const auto& data = currentCache[i];
            if (data) previousCache[i] = RawQuality(data, &data->rawValues);
        }
    }
    currentCache = {};
    cachedState = document.snapshot();
    cachedRevision = document.revision();
}

void QualityQueue::cancel(QualityAction action) {
    slots[action].reset();
    if (action == Color) pendingSource.reset();
}

void QualityQueue::cancelAll() {
    slots = {};
    pendingSource.reset();
    syncDocument();
}

void QualityQueue::request(QualityAction action, QualityMetric metric, std::optional<float> threshold,
                           PrepareSource prepare) {
    syncDocument();
    qualityIndex(metric);
    if (action == Compare && !threshold) throw std::invalid_argument("Missing comparison threshold");
    if (threshold && !std::isfinite(*threshold)) throw std::invalid_argument("Invalid quality threshold");
    if (action == Color && (!slots[Color] || slots[Color]->prepare != prepare)) pendingSource.reset();
    slots[action] = QualityRequest{action, metric, threshold, ++sequence, document.revision(),
                                   QualityClock::now(), prepare};
}

void QualityQueue::recordFrame(double ms) {
    for (auto& slot : slots)
        if (slot) slot->longestFrame = std::max(ms, slot->longestFrame);
}

bool QualityQueue::matches() const {
    const auto& slot = slots[running.action];
    return slot && slot->id == running.id && running.revision == document.revision();
}

bool QualityQueue::startNext() {
    const QualityRequest* next = nullptr;
    for (const auto& slot : slots)
        if (slot && (!next || slot->id < next->id)) next = &*slot;
    if (!next) return false;
    running = *next;
    return true;
}

std::optional<QualityWork> QualityQueue::poll() {
    syncDocument();
    QualityWork work;
    try {
        if (worker.valid()) {
            if (worker.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) return {};
            work = worker.get();
        } else {
            if (!startNext()) return {};
            work.request = running;
            work.current = document.snapshot();
            if (running.action == Color) work.source = std::move(pendingSource);
            const auto index = qualityIndex(running.metric);
            work.data = currentCache[index];
            if (running.action == Compare) {
                work.previous = document.previousSnapshot();
                const auto& label = document.undoLabel();
                work.subdivision = label == subdivisionUndoLabel;
                if (!work.previous || (!work.subdivision && label != laplacianUndoLabel && label != caeUndoLabel))
                    throw std::invalid_argument("没有可比较的网格操作");
                work.before = previousCache[index];
            }
            work.cached = work.data && (running.action != Compare || work.before);
            const bool displayOnly = running.action == Color && work.cached && !running.threshold && !running.prepare;
            if (!synchronous && !displayOnly) {
                worker = std::async(std::launch::async, evaluate, std::move(work));
                return {};
            }
            work = evaluate(std::move(work));
        }
    } catch (...) {
        if (matches()) {
            cancel(running.action);
            throw;
        }
        ++discardedCount;
        return {};
    }
    if (!matches()) {
        // Threshold edits supersede the mask, but the face table depends only on the mesh.
        if (running.action == Color && running.revision == document.revision() && slots[Color] &&
            slots[Color]->prepare == running.prepare)
            pendingSource = std::move(work.source);
        ++discardedCount;
        return {};
    }
    work.request.longestFrame = slots[running.action]->longestFrame;
    cancel(running.action);
    const auto index = qualityIndex(running.metric);
    currentCache[index] = work.data;
    if (running.action == Compare) previousCache[index] = work.before;
    return work;
}

} // namespace meshblock::viewer
