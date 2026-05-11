#include "clustering.h"

#ifdef PROJECTMESH_ENABLE_CUDA
#include "MeshBlockCuda.cuh"
#endif

#include <algorithm>
#include <array>
#include <deque>
#include <future>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace meshblock {
namespace {

// 与 MeshBlock 中一致的六面体局部面定义。
// 输入 hex 顶点顺序假设与当前内部约定一致。
uint32_t effectiveClusterCount(std::size_t cellCount, const ClusteringParams& params) {
    if (cellCount == 0) {
        return 0;
    }
    if (params.clusterCount > 0) {
        return std::max<uint32_t>(
            1,
            std::min<uint32_t>(params.clusterCount, static_cast<uint32_t>(cellCount)));
    }

    const uint32_t target = std::max<uint32_t>(1, params.targetCellsPerCluster);
    const uint64_t count = (static_cast<uint64_t>(cellCount) + target - 1) / target;
    return static_cast<uint32_t>(std::max<uint64_t>(1, count));
}

constexpr uint32_t HEX_FACES[6][4] = {
    {0, 3, 2, 1},
    {4, 5, 6, 7},
    {0, 1, 5, 4},
    {1, 2, 6, 5},
    {2, 3, 7, 6},
    {3, 0, 4, 7}
};

// 无向四边形面 key：排序后的 4 个顶点编号用于识别共享面。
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

// detached component 表示某个 label 下除最大连通分量外的小连通分量。
struct LabelComponent {
    uint32_t label = 0;
    std::vector<uint32_t> cells;
};

struct BoundaryMove {
    uint32_t cell = 0;
    uint32_t from = 0;
    uint32_t to = 0;
    double score = 0.0;
};

#ifdef PROJECTMESH_ENABLE_CUDA
constexpr std::size_t CUDA_CENTROID_MIN_CELLS = 1000000;
#endif

// 六面体体心，用于 AABB 空间切分。
MeshBlock buildMeshBlockFromLocalData(uint32_t cluster,
                                      uint32_t coreCellCount,
                                      std::vector<Vec3> localVerts,
                                      std::vector<MeshBlock::Hex> localCells,
                                      std::vector<Vec3> localCellCentroids,
                                      std::vector<uint32_t> globalVertIds,
                                      std::vector<uint32_t> globalCellIds) {
    MeshBlock block;
    block.buildFromHexes(std::move(localVerts), std::move(localCells), std::move(localCellCentroids));
    block.blockId = cluster;
    block.coreCellCount = coreCellCount;
    block.globalVertIds = std::move(globalVertIds);
    block.globalCellIds = std::move(globalCellIds);
    return block;
}

Vec3 computeHexCentroid(const std::vector<Vec3>& verts, const MeshBlock::Hex& cell) {
    Vec3 centroid = Vec3::Zero();
    for (uint32_t v : cell) {
        centroid += verts[v];
    }
    return centroid / 8.0;
}

// 为每个 cell 预计算体心。后续 AABB tree 只操作 cell id 和体心。
std::vector<Vec3> computeCellCentroids(const std::vector<Vec3>& verts,
                                       const std::vector<MeshBlock::Hex>& cells) {
#ifdef PROJECTMESH_ENABLE_CUDA
    if (cells.size() >= CUDA_CENTROID_MIN_CELLS) {
        return computeHexCentroidsCuda(verts, cells);
    }
#endif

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

// 构建共享面邻接图。两个 cell 拥有相同 FaceKey 时认为它们 face-adjacent。
// 这个邻接图用于单连通修复和 ribbon 构建中的辅助关系。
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

// vertex -> incident cells，用于 ribbon 扩张。
// 当前 ribbon 规则是：core cell 所有顶点 incident 到的 cell 都加入 block。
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

// 强制每个 label 在 face-adjacency 意义下单连通。
//
// 对每个 label：
// 1. BFS 找出所有连通分量。
// 2. 保留最大分量。
// 3. 将其它 detached 分量并入接触面最多的相邻 label。
//
// 注意：该步骤优先保证连通性，会牺牲严格的块大小均衡。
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

bool donorRemainsConnectedAfterRemoving(uint32_t cell,
                                        uint32_t donor,
                                        const std::vector<uint32_t>& labels,
                                        const std::vector<std::vector<uint32_t>>& adjacency) {
    std::vector<uint32_t> donorNeighbors;
    for (uint32_t nb : adjacency[cell]) {
        if (labels[nb] == donor) {
            donorNeighbors.push_back(nb);
        }
    }

    if (donorNeighbors.size() <= 1) {
        return true;
    }

    std::vector<uint8_t> visited(labels.size(), 0);
    std::deque<uint32_t> queue;
    queue.push_back(donorNeighbors[0]);
    visited[donorNeighbors[0]] = 1;

    while (!queue.empty()) {
        const uint32_t current = queue.front();
        queue.pop_front();

        for (uint32_t nb : adjacency[current]) {
            if (nb == cell || visited[nb] || labels[nb] != donor) {
                continue;
            }
            visited[nb] = 1;
            queue.push_back(nb);
        }
    }

    for (uint32_t nb : donorNeighbors) {
        if (!visited[nb]) {
            return false;
        }
    }
    return true;
}

std::vector<uint32_t> refineBoundaryLabels(
    std::vector<uint32_t> labels,
    const std::vector<std::vector<uint32_t>>& adjacency,
    uint32_t clusterCount,
    const ClusteringParams& params) {
    if (!params.enableBoundaryRefinement ||
        params.boundaryRefinementIterations == 0 ||
        labels.empty() ||
        clusterCount <= 1) {
        return labels;
    }

    const double targetSize = static_cast<double>(labels.size()) / static_cast<double>(clusterCount);
    const double minCount = std::max(1.0, targetSize * (1.0 - params.boundaryRefinementBalanceTolerance));
    const double maxCount = targetSize * (1.0 + params.boundaryRefinementBalanceTolerance);

    std::vector<uint32_t> counts(clusterCount, 0);

    for (uint32_t iter = 0; iter < params.boundaryRefinementIterations; ++iter) {
        std::fill(counts.begin(), counts.end(), 0);
        for (uint32_t label : labels) {
            if (label < clusterCount) {
                ++counts[label];
            }
        }

        bool changed = false;
        for (uint32_t cell = 0; cell < labels.size(); ++cell) {
            const uint32_t from = labels[cell];
            if (from >= clusterCount || static_cast<double>(counts[from] - 1) < minCount) {
                continue;
            }

            std::vector<uint32_t> contacts(clusterCount, 0);
            uint32_t currentContact = 0;
            for (uint32_t nb : adjacency[cell]) {
                const uint32_t nbLabel = labels[nb];
                if (nbLabel >= clusterCount) {
                    continue;
                }
                if (nbLabel == from) {
                    ++currentContact;
                } else {
                    ++contacts[nbLabel];
                }
            }

            BoundaryMove best;
            best.cell = cell;
            best.from = from;
            best.to = from;
            best.score = 0.0;

            for (uint32_t to = 0; to < clusterCount; ++to) {
                const uint32_t targetContact = contacts[to];
                if (to == from || targetContact == 0 || static_cast<double>(counts[to] + 1) > maxCount) {
                    continue;
                }

                const int cutGain = static_cast<int>(targetContact) - static_cast<int>(currentContact);
                const double beforeBalance =
                    std::abs(static_cast<double>(counts[from]) - targetSize) +
                    std::abs(static_cast<double>(counts[to]) - targetSize);
                const double afterBalance =
                    std::abs(static_cast<double>(counts[from] - 1) - targetSize) +
                    std::abs(static_cast<double>(counts[to] + 1) - targetSize);
                const double balanceGain = (beforeBalance - afterBalance) / std::max(targetSize, 1.0);

                if (cutGain < 0 || (cutGain == 0 && balanceGain <= 0.0)) {
                    continue;
                }

                const double score = 4.0 * static_cast<double>(cutGain) + balanceGain;
                if (score > best.score) {
                    best = BoundaryMove{cell, from, to, score};
                }
            }

            if (best.to == from) {
                continue;
            }
            if (!donorRemainsConnectedAfterRemoving(best.cell, best.from, labels, adjacency)) {
                continue;
            }

            labels[best.cell] = best.to;
            --counts[best.from];
            ++counts[best.to];
            changed = true;
        }

        labels = enforceConnectedLabels(std::move(labels), adjacency, clusterCount);

        if (!changed) {
            break;
        }
    }

    return labels;
}

// AABB tree 的递归节点切分。
//
// cellIds[begin, end) 表示当前节点包含的 cell。
// leafCount 表示该节点最终需要切成多少个叶子块。
// 切分策略为最长轴 + 按目标叶子数量比例进行 nth_element 中位数切分。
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

// 对 cell 体心集合执行 AABB tree 分割，输出初始 labels。
// 这里还没有考虑拓扑连通性，连通性由后续 enforceConnectedLabels() 修复。
std::vector<uint32_t> aabbTreePartitionCentroids(const std::vector<Vec3>& centroids,
                                                 uint32_t clusterCount) {
    if (centroids.empty()) {
        return {};
    }

    const uint32_t k = std::max<uint32_t>(
        1,
        std::min<uint32_t>(clusterCount, static_cast<uint32_t>(centroids.size())));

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

} // namespace

// 对外分割接口：AABB 空间切分 + 共享面单连通修复。
std::vector<uint32_t> aabbTreePartitionHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    if (cells.empty()) {
        return {};
    }

    const uint32_t clusterCount = effectiveClusterCount(cells.size(), params);
    const std::vector<Vec3> centroids = computeCellCentroids(verts, cells);
    std::vector<uint32_t> labels = aabbTreePartitionCentroids(centroids, clusterCount);
    const std::vector<std::vector<uint32_t>> adjacency = buildCellFaceAdjacency(cells);
    labels = enforceConnectedLabels(std::move(labels), adjacency, clusterCount);
    labels = refineBoundaryLabels(std::move(labels), adjacency, clusterCount, params);
    return enforceConnectedLabels(std::move(labels), adjacency, clusterCount);
}

// 根据分割 labels 构建每个 MeshBlock。
//
// 每个 block 的 cell 顺序为：
// 1. 当前 label 对应的 core cells。
// 2. core 顶点 1-ring incident 到的非 core cells，作为 ribbon。
std::vector<MeshBlock> buildClusteredMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    if (verts.empty() || cells.empty()) {
        return {};
    }

    const uint32_t activeClusterCount = effectiveClusterCount(cells.size(), params);
    const std::vector<Vec3> centroids = computeCellCentroids(verts, cells);
    std::vector<uint32_t> labels = aabbTreePartitionCentroids(centroids, activeClusterCount);
    const std::vector<std::vector<uint32_t>> adjacency = buildCellFaceAdjacency(cells);
    labels = enforceConnectedLabels(std::move(labels), adjacency, activeClusterCount);
    labels = refineBoundaryLabels(std::move(labels), adjacency, activeClusterCount, params);
    labels = enforceConnectedLabels(std::move(labels), adjacency, activeClusterCount);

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
    std::future<MeshBlock> pendingBlock;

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
        std::vector<Vec3> localCellCentroids;
        std::vector<uint32_t> globalVertIds;
        std::vector<MeshBlock::Hex> localCells;
        std::vector<uint32_t> globalCellIds;
        localCells.reserve(orderedCells.size());
        localCellCentroids.reserve(orderedCells.size());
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
            localCellCentroids.push_back(centroids[globalCell]);
            globalCellIds.push_back(globalCell);
        }

        if (pendingBlock.valid()) {
            blocks.push_back(pendingBlock.get());
        }

        pendingBlock = std::async(
            std::launch::async,
            buildMeshBlockFromLocalData,
            cluster,
            static_cast<uint32_t>(coreCells[cluster].size()),
            std::move(localVerts),
            std::move(localCells),
            std::move(localCellCentroids),
            std::move(globalVertIds),
            std::move(globalCellIds));
    }

    if (pendingBlock.valid()) {
        blocks.push_back(pendingBlock.get());
    }

    return blocks;
}

} // namespace meshblock
