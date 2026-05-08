#include "clustering.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_set>
#include <unordered_map>

namespace meshblock {
namespace {

constexpr uint32_t HEX_FACES[6][4] = {
    {0, 3, 2, 1},
    {4, 5, 6, 7},
    {0, 1, 5, 4},
    {1, 2, 6, 5},
    {2, 3, 7, 6},
    {3, 0, 4, 7}
};

struct FaceKey {
    std::array<uint32_t, 4> v{};

    bool operator==(const FaceKey& other) const {
        return v == other.v;
    }
};

struct FaceKeyHash {
    std::size_t operator()(const FaceKey& key) const {
        std::size_t h = 1469598103934665603ull;
        for (uint32_t x : key.v) {
            h ^= std::size_t(x);
            h *= 1099511628211ull;
        }
        return h;
    }
};

struct KMeansResult {
    std::vector<uint32_t> labels;
    std::vector<Vec3> centers;
};

struct FrontierEntry {
    double score = 0.0;
    uint32_t cell = 0;

    bool operator>(const FrontierEntry& other) const {
        if (score != other.score) {
            return score > other.score;
        }
        return cell > other.cell;
    }
};

struct TransferCandidate {
    uint32_t cell = 0;
    uint32_t from = 0;
    uint32_t to = 0;
    double score = 0.0;
};

struct LabelComponent {
    uint32_t label = 0;
    std::vector<uint32_t> cells;
};

Vec3 computeHexCentroid(const std::vector<Vec3>& verts, const MeshBlock::Hex& cell) {
    Vec3 centroid = Vec3::Zero();
    for (uint32_t v : cell) {
        centroid += verts[v];
    }
    return centroid / 8.0;
}

std::vector<Vec3> computeCellCentroids(const std::vector<Vec3>& verts,
                                       const std::vector<MeshBlock::Hex>& cells) {
    std::vector<Vec3> centroids;
    centroids.reserve(cells.size());
    for (const MeshBlock::Hex& cell : cells) {
        centroids.push_back(computeHexCentroid(verts, cell));
    }
    return centroids;
}

FaceKey makeFaceKey(const MeshBlock::Hex& cell, uint32_t localFace) {
    FaceKey key;
    for (uint32_t i = 0; i < 4; ++i) {
        key.v[i] = cell[HEX_FACES[localFace][i]];
    }
    std::sort(key.v.begin(), key.v.end());
    return key;
}

std::vector<std::vector<uint32_t>> buildCellFaceAdjacency(
    const std::vector<MeshBlock::Hex>& cells) {
    std::unordered_map<FaceKey, std::vector<uint32_t>, FaceKeyHash> faceCells;
    faceCells.reserve(cells.size() * 6);

    for (uint32_t c = 0; c < cells.size(); ++c) {
        for (uint32_t f = 0; f < 6; ++f) {
            faceCells[makeFaceKey(cells[c], f)].push_back(c);
        }
    }

    std::vector<std::vector<uint32_t>> adjacency(cells.size());
    for (const auto& item : faceCells) {
        const std::vector<uint32_t>& incident = item.second;
        if (incident.size() == 2) {
            const uint32_t a = incident[0];
            const uint32_t b = incident[1];
            adjacency[a].push_back(b);
            adjacency[b].push_back(a);
        }
    }

    return adjacency;
}

std::vector<uint32_t> enforceConnectedLabels(
    std::vector<uint32_t> labels,
    const std::vector<std::vector<uint32_t>>& adjacency,
    uint32_t clusterCount) {
    if (labels.empty() || clusterCount <= 1) {
        return labels;
    }

    const uint32_t maxIterations = std::max<uint32_t>(
        1,
        std::min<uint32_t>(64, static_cast<uint32_t>(labels.size())));

    for (uint32_t iter = 0; iter < maxIterations; ++iter) {
        std::vector<uint8_t> visited(labels.size(), 0);
        std::vector<LabelComponent> detached;

        for (uint32_t label = 0; label < clusterCount; ++label) {
            std::vector<std::vector<uint32_t>> components;

            for (uint32_t start = 0; start < labels.size(); ++start) {
                if (visited[start] || labels[start] != label) {
                    continue;
                }

                components.emplace_back();
                std::deque<uint32_t> queue;
                queue.push_back(start);
                visited[start] = 1;

                while (!queue.empty()) {
                    const uint32_t cell = queue.front();
                    queue.pop_front();
                    components.back().push_back(cell);

                    for (uint32_t nb : adjacency[cell]) {
                        if (!visited[nb] && labels[nb] == label) {
                            visited[nb] = 1;
                            queue.push_back(nb);
                        }
                    }
                }
            }

            if (components.size() <= 1) {
                continue;
            }

            std::size_t largest = 0;
            for (std::size_t i = 1; i < components.size(); ++i) {
                if (components[i].size() > components[largest].size()) {
                    largest = i;
                }
            }

            for (std::size_t i = 0; i < components.size(); ++i) {
                if (i != largest) {
                    detached.push_back(LabelComponent{label, std::move(components[i])});
                }
            }
        }

        if (detached.empty()) {
            return labels;
        }

        bool changed = false;
        for (const LabelComponent& component : detached) {
            std::vector<uint32_t> contactCounts(clusterCount, 0);

            for (uint32_t cell : component.cells) {
                for (uint32_t nb : adjacency[cell]) {
                    const uint32_t nbLabel = labels[nb];
                    if (nbLabel < clusterCount && nbLabel != component.label) {
                        ++contactCounts[nbLabel];
                    }
                }
            }

            uint32_t bestLabel = component.label;
            uint32_t bestContact = 0;
            for (uint32_t label = 0; label < clusterCount; ++label) {
                if (contactCounts[label] > bestContact) {
                    bestContact = contactCounts[label];
                    bestLabel = label;
                }
            }

            if (bestLabel == component.label || bestContact == 0) {
                continue;
            }

            for (uint32_t cell : component.cells) {
                labels[cell] = bestLabel;
            }
            changed = true;
        }

        if (!changed) {
            break;
        }
    }

    return labels;
}

std::vector<std::vector<uint32_t>> buildVertexCells(
    uint32_t vertexCount,
    const std::vector<MeshBlock::Hex>& cells) {
    std::vector<std::vector<uint32_t>> vertexCells(vertexCount);
    for (uint32_t c = 0; c < cells.size(); ++c) {
        for (uint32_t v : cells[c]) {
            if (v >= vertexCount) {
                throw std::runtime_error("Cell vertex index out of range while clustering");
            }
            vertexCells[v].push_back(c);
        }
    }
    return vertexCells;
}

KMeansResult runKMeansOnCentroids(const std::vector<Vec3>& centroids,
                                  const ClusteringParams& params) {
    KMeansResult result;
    if (centroids.empty()) {
        return result;
    }

    const uint32_t k = std::max<uint32_t>(
        1,
        std::min<uint32_t>(params.clusterCount, static_cast<uint32_t>(centroids.size())));
    const uint32_t maxIterations = std::max<uint32_t>(1, params.maxIterations);

    result.labels.assign(centroids.size(), 0);
    result.centers.resize(k);

    std::vector<double> nearestCenterDist(centroids.size(), std::numeric_limits<double>::max());
    result.centers[0] = centroids[0];
    for (uint32_t center = 1; center < k; ++center) {
        uint32_t farthest = 0;
        double farthestDist = -1.0;
        for (uint32_t c = 0; c < centroids.size(); ++c) {
            const double dist = (centroids[c] - result.centers[center - 1]).squaredNorm();
            nearestCenterDist[c] = std::min(nearestCenterDist[c], dist);
            if (nearestCenterDist[c] > farthestDist) {
                farthestDist = nearestCenterDist[c];
                farthest = c;
            }
        }
        result.centers[center] = centroids[farthest];
    }

    std::vector<uint32_t> counts(k, 0);
    std::vector<Vec3> sums(k, Vec3::Zero());

    for (uint32_t iter = 0; iter < maxIterations; ++iter) {
        bool changed = false;

        for (uint32_t c = 0; c < centroids.size(); ++c) {
            double bestDist = std::numeric_limits<double>::max();
            uint32_t bestCluster = 0;
            for (uint32_t cluster = 0; cluster < k; ++cluster) {
                const double dist = (centroids[c] - result.centers[cluster]).squaredNorm();
                if (dist < bestDist) {
                    bestDist = dist;
                    bestCluster = cluster;
                }
            }

            if (result.labels[c] != bestCluster) {
                result.labels[c] = bestCluster;
                changed = true;
            }
        }

        std::fill(counts.begin(), counts.end(), 0);
        std::fill(sums.begin(), sums.end(), Vec3::Zero());

        for (uint32_t c = 0; c < centroids.size(); ++c) {
            ++counts[result.labels[c]];
            sums[result.labels[c]] += centroids[c];
        }

        for (uint32_t cluster = 0; cluster < k; ++cluster) {
            if (counts[cluster] > 0) {
                result.centers[cluster] = sums[cluster] / static_cast<double>(counts[cluster]);
            }
        }

        if (!changed) {
            break;
        }
    }

    return result;
}

std::vector<uint32_t> chooseSeedCellsWithKMeans(const std::vector<Vec3>& centroids,
                                                const ClusteringParams& params) {
    const KMeansResult kmeans = runKMeansOnCentroids(centroids, params);
    const uint32_t k = static_cast<uint32_t>(kmeans.centers.size());

    std::vector<uint32_t> seeds;
    seeds.reserve(k);
    std::vector<char> used(centroids.size(), 0);

    for (uint32_t cluster = 0; cluster < k; ++cluster) {
        std::vector<uint32_t> members;
        for (uint32_t c = 0; c < kmeans.labels.size(); ++c) {
            if (kmeans.labels[c] == cluster) {
                members.push_back(c);
            }
        }

        if (members.empty()) {
            throw std::runtime_error("K-Means produced an empty cluster while selecting seeds");
        }

        std::sort(members.begin(), members.end(), [&](uint32_t a, uint32_t b) {
            const double da = (centroids[a] - kmeans.centers[cluster]).squaredNorm();
            const double db = (centroids[b] - kmeans.centers[cluster]).squaredNorm();
            if (da != db) {
                return da < db;
            }
            return a < b;
        });

        uint32_t chosen = std::numeric_limits<uint32_t>::max();
        for (uint32_t c : members) {
            if (!used[c]) {
                chosen = c;
                break;
            }
        }

        if (chosen == std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Failed to choose a unique seed cell");
        }

        seeds.push_back(chosen);
        used[chosen] = 1;
    }

    return seeds;
}

double bboxAspectRatio(const Vec3& minCorner, const Vec3& maxCorner) {
    const Vec3 extent = maxCorner - minCorner;
    const double maxExtent = extent.maxCoeff();
    if (maxExtent <= 1e-12) {
        return 1.0;
    }

    double minPositiveExtent = std::numeric_limits<double>::max();
    for (int axis = 0; axis < 3; ++axis) {
        if (extent[axis] > 1e-12) {
            minPositiveExtent = std::min(minPositiveExtent, extent[axis]);
        }
    }

    if (minPositiveExtent == std::numeric_limits<double>::max()) {
        return 1.0;
    }
    return maxExtent / minPositiveExtent;
}

double candidateScore(uint32_t cell,
                      uint32_t cluster,
                      const std::vector<Vec3>& centroids,
                      const std::vector<uint32_t>& seeds,
                      const std::vector<std::vector<uint32_t>>& adjacency,
                      const std::vector<int32_t>& labels,
                      const std::vector<Vec3>& bboxMin,
                      const std::vector<Vec3>& bboxMax,
                      double globalDiag,
                      const ClusteringParams& params) {
    const double distSeed = (centroids[cell] - centroids[seeds[cluster]]).norm();

    const std::vector<uint32_t>& neighbors = adjacency[cell];
    const int deg = static_cast<int>(neighbors.size());
    int nIn = 0;
    for (uint32_t nb : neighbors) {
        if (labels[nb] == static_cast<int32_t>(cluster)) {
            ++nIn;
        }
    }

    const double boundaryPenalty = static_cast<double>(deg - 2 * nIn);
    const double tipPenalty = 1.0 / (static_cast<double>(nIn) + 1e-6);
    const double oldDiag = (bboxMax[cluster] - bboxMin[cluster]).norm();
    const double oldAspect = bboxAspectRatio(bboxMin[cluster], bboxMax[cluster]);
    const Vec3 newMin = bboxMin[cluster].cwiseMin(centroids[cell]);
    const Vec3 newMax = bboxMax[cluster].cwiseMax(centroids[cell]);
    const double newDiag = (newMax - newMin).norm();
    const double newAspect = bboxAspectRatio(newMin, newMax);
    const double normalizedDiagGrowth =
        (newDiag - oldDiag) / std::max(globalDiag, 1e-12);
    const double bboxPenalty =
        normalizedDiagGrowth
        + params.bboxAspectWeight * std::max(0.0, newAspect - oldAspect);

    return params.alpha * distSeed
        + params.beta * boundaryPenalty
        + params.gamma * tipPenalty
        + params.lambda * bboxPenalty;
}

void splitAabbNode(std::vector<uint32_t>& cellIds,
                   uint32_t begin,
                   uint32_t end,
                   uint32_t labelBegin,
                   uint32_t leafCount,
                   const std::vector<Vec3>& centroids,
                   std::vector<uint32_t>& labels) {
    if (leafCount <= 1 || end - begin <= 1) {
        for (uint32_t i = begin; i < end; ++i) {
            labels[cellIds[i]] = labelBegin;
        }
        return;
    }

    Vec3 minCorner = centroids[cellIds[begin]];
    Vec3 maxCorner = minCorner;
    for (uint32_t i = begin + 1; i < end; ++i) {
        minCorner = minCorner.cwiseMin(centroids[cellIds[i]]);
        maxCorner = maxCorner.cwiseMax(centroids[cellIds[i]]);
    }

    const Vec3 extent = maxCorner - minCorner;
    int axis = 0;
    if (extent[1] > extent[axis]) {
        axis = 1;
    }
    if (extent[2] > extent[axis]) {
        axis = 2;
    }

    const uint32_t leftLeafCount = leafCount / 2;
    const uint32_t rightLeafCount = leafCount - leftLeafCount;
    const uint32_t count = end - begin;
    uint32_t split = begin + static_cast<uint32_t>(
        (uint64_t(count) * leftLeafCount) / leafCount);
    split = std::max<uint32_t>(begin + 1, std::min<uint32_t>(split, end - 1));

    auto mid = cellIds.begin() + split;
    std::nth_element(
        cellIds.begin() + begin,
        mid,
        cellIds.begin() + end,
        [&](uint32_t a, uint32_t b) {
            const double av = centroids[a][axis];
            const double bv = centroids[b][axis];
            if (av != bv) {
                return av < bv;
            }
            return a < b;
        });

    splitAabbNode(cellIds, begin, split, labelBegin, leftLeafCount, centroids, labels);
    splitAabbNode(cellIds, split, end, labelBegin + leftLeafCount, rightLeafCount, centroids, labels);
}

std::vector<uint32_t> aabbTreePartitionCentroids(const std::vector<Vec3>& centroids,
                                                 const ClusteringParams& params) {
    if (centroids.empty()) {
        return {};
    }

    const uint32_t k = std::max<uint32_t>(
        1,
        std::min<uint32_t>(params.clusterCount, static_cast<uint32_t>(centroids.size())));

    std::vector<uint32_t> cellIds(centroids.size());
    for (uint32_t i = 0; i < cellIds.size(); ++i) {
        cellIds[i] = i;
    }

    std::vector<uint32_t> labels(centroids.size(), 0);
    splitAabbNode(
        cellIds,
        0,
        static_cast<uint32_t>(cellIds.size()),
        0,
        k,
        centroids,
        labels);
    return labels;
}

std::vector<uint32_t> connectedRegionGrowing(
    const std::vector<Vec3>& centroids,
    const std::vector<std::vector<uint32_t>>& adjacency,
    const std::vector<uint32_t>& seeds,
    const ClusteringParams& params) {
    const uint32_t numCells = static_cast<uint32_t>(centroids.size());
    const uint32_t k = static_cast<uint32_t>(seeds.size());
    const double targetSize = static_cast<double>(numCells) / static_cast<double>(k);
    Vec3 globalMin = centroids[0];
    Vec3 globalMax = centroids[0];
    for (const Vec3& centroid : centroids) {
        globalMin = globalMin.cwiseMin(centroid);
        globalMax = globalMax.cwiseMax(centroid);
    }
    const double globalDiag = (globalMax - globalMin).norm();

    std::vector<int32_t> labels(numCells, -1);
    std::vector<std::priority_queue<FrontierEntry,
                                    std::vector<FrontierEntry>,
                                    std::greater<FrontierEntry>>> frontiers(k);

    std::vector<Vec3> clusterSums(k, Vec3::Zero());
    std::vector<Vec3> clusterCentroids(k, Vec3::Zero());
    std::vector<Vec3> bboxMin(k, Vec3::Zero());
    std::vector<Vec3> bboxMax(k, Vec3::Zero());
    std::vector<uint32_t> clusterCounts(k, 0);

    for (uint32_t cluster = 0; cluster < k; ++cluster) {
        const uint32_t seed = seeds[cluster];
        labels[seed] = static_cast<int32_t>(cluster);
        clusterSums[cluster] = centroids[seed];
        clusterCentroids[cluster] = centroids[seed];
        bboxMin[cluster] = centroids[seed];
        bboxMax[cluster] = centroids[seed];
        clusterCounts[cluster] = 1;
    }

    auto pushFrontier = [&](uint32_t cell, uint32_t cluster) {
        const double score = candidateScore(
            cell,
            cluster,
            centroids,
            seeds,
            adjacency,
            labels,
            bboxMin,
            bboxMax,
            globalDiag,
            params);
        frontiers[cluster].push(FrontierEntry{score, cell});
    };

    for (uint32_t cluster = 0; cluster < k; ++cluster) {
        for (uint32_t nb : adjacency[seeds[cluster]]) {
            if (labels[nb] == -1) {
                pushFrontier(nb, cluster);
            }
        }
    }

    auto cleanFrontier = [&](uint32_t cluster) {
        while (!frontiers[cluster].empty() && labels[frontiers[cluster].top().cell] != -1) {
            frontiers[cluster].pop();
        }
    };

    const double lowerCapacity = targetSize * params.lowerCapacityRatio;
    const double upperCapacity = targetSize * params.upperCapacityRatio;

    uint32_t assignedCount = k;

    auto assignCellToCluster = [&](uint32_t cell, uint32_t cluster) {
        labels[cell] = static_cast<int32_t>(cluster);
        ++assignedCount;

        clusterSums[cluster] += centroids[cell];
        ++clusterCounts[cluster];
        clusterCentroids[cluster] =
            clusterSums[cluster] / static_cast<double>(clusterCounts[cluster]);
        bboxMin[cluster] = bboxMin[cluster].cwiseMin(centroids[cell]);
        bboxMax[cluster] = bboxMax[cluster].cwiseMax(centroids[cell]);

        for (uint32_t nb : adjacency[cell]) {
            if (labels[nb] == -1) {
                pushFrontier(nb, cluster);
            }
        }
    };

    auto growOneCell = [&](uint32_t cluster) {
        cleanFrontier(cluster);
        if (frontiers[cluster].empty()) {
            return false;
        }

        const uint32_t cell = frontiers[cluster].top().cell;
        frontiers[cluster].pop();
        if (labels[cell] != -1) {
            return false;
        }

        assignCellToCluster(cell, cluster);
        return true;
    };

    auto chooseBestCluster = [&](double capacityLimit) {
        uint32_t bestCluster = std::numeric_limits<uint32_t>::max();
        double bestAdjustedScore = std::numeric_limits<double>::max();

        for (uint32_t cluster = 0; cluster < k; ++cluster) {
            cleanFrontier(cluster);
            if (frontiers[cluster].empty()) {
                continue;
            }
            if (capacityLimit > 0.0 && static_cast<double>(clusterCounts[cluster]) >= capacityLimit) {
                continue;
            }

            const double adjustedScore = frontiers[cluster].top().score;

            if (adjustedScore < bestAdjustedScore) {
                bestAdjustedScore = adjustedScore;
                bestCluster = cluster;
            }
        }

        return bestCluster;
    };

    if (params.enableDeficitRoundRobin) {
        bool phaseProgress = true;
        while (assignedCount < numCells && phaseProgress) {
            phaseProgress = false;

            std::vector<uint32_t> underfullClusters;
            underfullClusters.reserve(k);
            for (uint32_t cluster = 0; cluster < k; ++cluster) {
                if (static_cast<double>(clusterCounts[cluster]) < lowerCapacity) {
                    underfullClusters.push_back(cluster);
                }
            }

            if (underfullClusters.empty()) {
                break;
            }

            std::sort(underfullClusters.begin(), underfullClusters.end(), [&](uint32_t a, uint32_t b) {
                if (clusterCounts[a] != clusterCounts[b]) {
                    return clusterCounts[a] < clusterCounts[b];
                }
                return a < b;
            });

            const uint32_t growBatch = std::max<uint32_t>(1, params.deficitGrowBatch);
            for (uint32_t cluster : underfullClusters) {
                for (uint32_t step = 0; step < growBatch &&
                                      assignedCount < numCells &&
                                      static_cast<double>(clusterCounts[cluster]) < lowerCapacity; ++step) {
                    if (growOneCell(cluster)) {
                        phaseProgress = true;
                    } else {
                        break;
                    }
                }
            }
        }
    }

    while (assignedCount < numCells) {
        uint32_t bestCluster = chooseBestCluster(upperCapacity);
        if (bestCluster == std::numeric_limits<uint32_t>::max()) {
            bestCluster = chooseBestCluster(0.0);
        }

        if (bestCluster == std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Constrained clustering failed: frontier is empty before all cells are assigned");
        }

        growOneCell(bestCluster);
    }

    if (params.enablePostBalance) {
        const uint32_t maxIterations = params.maxPostBalanceIterations;
        const uint32_t maxCheckVisits = params.maxConnectivityCheckVisits;

        auto donorRemainsLocallyConnected = [&](uint32_t cell, uint32_t donor) {
            std::vector<uint32_t> donorNeighbors;
            for (uint32_t nb : adjacency[cell]) {
                if (labels[nb] == static_cast<int32_t>(donor)) {
                    donorNeighbors.push_back(nb);
                }
            }

            if (donorNeighbors.size() <= 1) {
                return true;
            }

            std::unordered_set<uint32_t> targets(donorNeighbors.begin(), donorNeighbors.end());
            std::unordered_set<uint32_t> visited;
            std::deque<uint32_t> queue;
            queue.push_back(donorNeighbors[0]);
            visited.insert(donorNeighbors[0]);

            uint32_t visits = 0;
            while (!queue.empty() && visits < maxCheckVisits) {
                const uint32_t current = queue.front();
                queue.pop_front();
                ++visits;

                targets.erase(current);
                if (targets.empty()) {
                    return true;
                }

                for (uint32_t nb : adjacency[current]) {
                    if (nb == cell || labels[nb] != static_cast<int32_t>(donor)) {
                        continue;
                    }
                    if (visited.insert(nb).second) {
                        queue.push_back(nb);
                    }
                }
            }

            return false;
        };

        auto chooseTransferCandidate = [&](uint32_t underfull,
                                           const std::unordered_set<uint32_t>& rejectedCells) {
            TransferCandidate best;
            best.cell = std::numeric_limits<uint32_t>::max();
            best.score = std::numeric_limits<double>::max();

            for (uint32_t cell = 0; cell < numCells; ++cell) {
                if (labels[cell] != static_cast<int32_t>(underfull)) {
                    continue;
                }

                for (uint32_t nb : adjacency[cell]) {
                    if (rejectedCells.find(nb) != rejectedCells.end()) {
                        continue;
                    }
                    const int32_t donorLabel = labels[nb];
                    if (donorLabel < 0 || donorLabel == static_cast<int32_t>(underfull)) {
                        continue;
                    }
                    const uint32_t donor = static_cast<uint32_t>(donorLabel);
                    if (static_cast<double>(clusterCounts[donor] - 1) < lowerCapacity) {
                        continue;
                    }

                    uint32_t contact = 0;
                    for (uint32_t candidateNb : adjacency[nb]) {
                        if (labels[candidateNb] == static_cast<int32_t>(underfull)) {
                            ++contact;
                        }
                    }
                    if (contact < params.minTransferTargetContact) {
                        continue;
                    }

                    const Vec3 newMin = bboxMin[underfull].cwiseMin(centroids[nb]);
                    const Vec3 newMax = bboxMax[underfull].cwiseMax(centroids[nb]);
                    if (bboxAspectRatio(newMin, newMax) > params.maxTransferAspectRatio) {
                        continue;
                    }

                    const double distance = (centroids[nb] - clusterCentroids[underfull]).norm();
                    const double score = distance - params.transferContactWeight * static_cast<double>(contact);

                    if (score < best.score) {
                        best = TransferCandidate{nb, donor, underfull, score};
                    }
                }
            }

            return best;
        };

        for (uint32_t iter = 0; iter < maxIterations; ++iter) {
            bool changed = false;
            std::vector<uint32_t> underfullClusters;
            for (uint32_t cluster = 0; cluster < k; ++cluster) {
                if (static_cast<double>(clusterCounts[cluster]) < lowerCapacity) {
                    underfullClusters.push_back(cluster);
                }
            }

            std::sort(underfullClusters.begin(), underfullClusters.end(), [&](uint32_t a, uint32_t b) {
                if (clusterCounts[a] != clusterCounts[b]) {
                    return clusterCounts[a] < clusterCounts[b];
                }
                return a < b;
            });

            for (uint32_t underfull : underfullClusters) {
                const uint32_t targetTransfers = static_cast<uint32_t>(
                    std::max<double>(1.0, std::ceil(params.postBalanceTransferRatio * targetSize)));
                uint32_t transfers = 0;
                std::unordered_set<uint32_t> rejectedCells;

                while (static_cast<double>(clusterCounts[underfull]) < lowerCapacity &&
                       transfers < targetTransfers) {
                    const TransferCandidate candidate = chooseTransferCandidate(underfull, rejectedCells);
                    if (candidate.cell == std::numeric_limits<uint32_t>::max()) {
                        break;
                    }
                    if (!donorRemainsLocallyConnected(candidate.cell, candidate.from)) {
                        rejectedCells.insert(candidate.cell);
                        continue;
                    }

                    labels[candidate.cell] = static_cast<int32_t>(candidate.to);

                    clusterSums[candidate.from] -= centroids[candidate.cell];
                    --clusterCounts[candidate.from];
                    if (clusterCounts[candidate.from] > 0) {
                        clusterCentroids[candidate.from] =
                            clusterSums[candidate.from] / static_cast<double>(clusterCounts[candidate.from]);
                    }

                    clusterSums[candidate.to] += centroids[candidate.cell];
                    ++clusterCounts[candidate.to];
                    clusterCentroids[candidate.to] =
                        clusterSums[candidate.to] / static_cast<double>(clusterCounts[candidate.to]);
                    bboxMin[candidate.to] = bboxMin[candidate.to].cwiseMin(centroids[candidate.cell]);
                    bboxMax[candidate.to] = bboxMax[candidate.to].cwiseMax(centroids[candidate.cell]);

                    ++transfers;
                    changed = true;
                }
            }

            if (!changed) {
                break;
            }
        }
    }

    std::vector<uint32_t> unsignedLabels(numCells, 0);
    for (uint32_t c = 0; c < numCells; ++c) {
        unsignedLabels[c] = static_cast<uint32_t>(labels[c]);
    }
    return unsignedLabels;
}

} // namespace

std::vector<uint32_t> kMeansClusterHexCentroids(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    if (cells.empty()) {
        return {};
    }

    const std::vector<Vec3> centroids = computeCellCentroids(verts, cells);
    return runKMeansOnCentroids(centroids, params).labels;
}

std::vector<uint32_t> aabbTreePartitionHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    if (cells.empty()) {
        return {};
    }

    const std::vector<Vec3> centroids = computeCellCentroids(verts, cells);
    std::vector<uint32_t> labels = aabbTreePartitionCentroids(centroids, params);
    const std::vector<std::vector<uint32_t>> adjacency = buildCellFaceAdjacency(cells);
    const uint32_t clusterCount = std::max<uint32_t>(
        1,
        std::min<uint32_t>(params.clusterCount, static_cast<uint32_t>(cells.size())));
    return enforceConnectedLabels(std::move(labels), adjacency, clusterCount);
}

std::vector<uint32_t> constrainedGrowthClusterHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    if (cells.empty()) {
        return {};
    }

    if (params.partitionMethod == PartitionMethod::AabbTree) {
        return aabbTreePartitionHexes(verts, cells, params);
    }

    const std::vector<Vec3> centroids = computeCellCentroids(verts, cells);
    const std::vector<std::vector<uint32_t>> adjacency = buildCellFaceAdjacency(cells);
    const std::vector<uint32_t> seeds = chooseSeedCellsWithKMeans(centroids, params);
    std::vector<uint32_t> labels = connectedRegionGrowing(centroids, adjacency, seeds, params);
    return enforceConnectedLabels(
        std::move(labels),
        adjacency,
        static_cast<uint32_t>(seeds.size()));
}

std::vector<MeshBlock> buildClusteredMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    if (verts.empty() || cells.empty()) {
        return {};
    }

    const std::vector<uint32_t> labels = constrainedGrowthClusterHexes(verts, cells, params);
    uint32_t clusterCount = 0;
    for (uint32_t label : labels) {
        clusterCount = std::max(clusterCount, label + 1);
    }

    std::vector<std::vector<uint32_t>> coreCells(clusterCount);
    for (uint32_t c = 0; c < labels.size(); ++c) {
        coreCells[labels[c]].push_back(c);
    }

    const std::vector<std::vector<uint32_t>> vertexCells =
        buildVertexCells(static_cast<uint32_t>(verts.size()), cells);

    std::vector<MeshBlock> blocks;
    blocks.reserve(clusterCount);

    for (uint32_t cluster = 0; cluster < clusterCount; ++cluster) {
        if (coreCells[cluster].empty()) {
            continue;
        }

        std::vector<char> includeCell(cells.size(), 0);
        std::vector<char> coreVert(verts.size(), 0);

        for (uint32_t c : coreCells[cluster]) {
            includeCell[c] = 1;
            for (uint32_t v : cells[c]) {
                coreVert[v] = 1;
            }
        }

        for (uint32_t v = 0; v < coreVert.size(); ++v) {
            if (!coreVert[v]) {
                continue;
            }
            for (uint32_t adjacentCell : vertexCells[v]) {
                includeCell[adjacentCell] = 1;
            }
        }

        std::vector<uint32_t> orderedCells;
        orderedCells.reserve(coreCells[cluster].size());
        for (uint32_t c : coreCells[cluster]) {
            orderedCells.push_back(c);
        }
        for (uint32_t c = 0; c < includeCell.size(); ++c) {
            if (includeCell[c] && labels[c] != cluster) {
                orderedCells.push_back(c);
            }
        }

        std::unordered_map<uint32_t, uint32_t> globalToLocalVert;
        globalToLocalVert.reserve(orderedCells.size() * 8);

        std::vector<Vec3> localVerts;
        std::vector<uint32_t> globalVertIds;
        std::vector<MeshBlock::Hex> localCells;
        std::vector<uint32_t> globalCellIds;
        localCells.reserve(orderedCells.size());
        globalCellIds.reserve(orderedCells.size());

        auto localVertex = [&](uint32_t globalId) -> uint32_t {
            auto it = globalToLocalVert.find(globalId);
            if (it != globalToLocalVert.end()) {
                return it->second;
            }
            const uint32_t localId = static_cast<uint32_t>(localVerts.size());
            globalToLocalVert.emplace(globalId, localId);
            localVerts.push_back(verts[globalId]);
            globalVertIds.push_back(globalId);
            return localId;
        };

        for (uint32_t globalCell : orderedCells) {
            MeshBlock::Hex localHex{};
            for (uint32_t i = 0; i < 8; ++i) {
                localHex[i] = localVertex(cells[globalCell][i]);
            }
            localCells.push_back(localHex);
            globalCellIds.push_back(globalCell);
        }

        MeshBlock block;
        block.buildFromHexes(std::move(localVerts), std::move(localCells));
        block.blockId = cluster;
        block.coreCellCount = static_cast<uint32_t>(coreCells[cluster].size());
        block.globalVertIds = std::move(globalVertIds);
        block.globalCellIds = std::move(globalCellIds);
        blocks.push_back(std::move(block));
    }

    return blocks;
}

} // namespace meshblock
