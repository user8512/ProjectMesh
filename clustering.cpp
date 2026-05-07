#include "clustering.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace meshblock {
namespace {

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

} // namespace

std::vector<uint32_t> kMeansClusterHexCentroids(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    if (cells.empty()) {
        return {};
    }

    const uint32_t k = std::max<uint32_t>(1, std::min<uint32_t>(params.clusterCount, static_cast<uint32_t>(cells.size())));
    const uint32_t maxIterations = std::max<uint32_t>(1, params.maxIterations);
    const std::vector<Vec3> centroids = computeCellCentroids(verts, cells);

    std::vector<Vec3> centers(k);
    for (uint32_t i = 0; i < k; ++i) {
        const uint32_t sample = static_cast<uint32_t>((uint64_t(i) * cells.size()) / k);
        centers[i] = centroids[sample];
    }

    std::vector<uint32_t> labels(cells.size(), 0);
    std::vector<uint32_t> counts(k, 0);
    std::vector<Vec3> sums(k, Vec3::Zero());

    for (uint32_t iter = 0; iter < maxIterations; ++iter) {
        bool changed = false;

        for (uint32_t c = 0; c < centroids.size(); ++c) {
            double bestDist = std::numeric_limits<double>::max();
            uint32_t bestCluster = 0;
            for (uint32_t cluster = 0; cluster < k; ++cluster) {
                const double dist = (centroids[c] - centers[cluster]).squaredNorm();
                if (dist < bestDist) {
                    bestDist = dist;
                    bestCluster = cluster;
                }
            }
            if (labels[c] != bestCluster) {
                labels[c] = bestCluster;
                changed = true;
            }
        }

        std::fill(counts.begin(), counts.end(), 0);
        std::fill(sums.begin(), sums.end(), Vec3::Zero());

        for (uint32_t c = 0; c < centroids.size(); ++c) {
            ++counts[labels[c]];
            sums[labels[c]] += centroids[c];
        }

        for (uint32_t cluster = 0; cluster < k; ++cluster) {
            if (counts[cluster] > 0) {
                centers[cluster] = sums[cluster] / static_cast<double>(counts[cluster]);
            }
        }

        if (!changed) {
            break;
        }
    }

    return labels;
}

std::vector<MeshBlock> buildClusteredMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    if (verts.empty() || cells.empty()) {
        return {};
    }

    const std::vector<uint32_t> labels = kMeansClusterHexCentroids(verts, cells, params);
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
