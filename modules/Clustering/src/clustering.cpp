#include "clustering.h"

#ifdef PROJECTMESH_ENABLE_CUDA
#include "MeshBlockCuda.cuh"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

namespace meshblock {
namespace {

double elapsedMs(std::chrono::steady_clock::time_point begin,
                 std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

bool clusteringTraceEnabled() {
    const char* value = std::getenv("PROJECTMESH_TRACE_CLUSTERING");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

uint32_t automaticSingleBlockMaxCells(const ClusteringParams& params) {
    if (const char* value = std::getenv("PROJECTMESH_SINGLE_BLOCK_MAX_CELLS")) {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        if (end != value) {
            return static_cast<uint32_t>(std::min<unsigned long>(
                parsed,
                std::numeric_limits<uint32_t>::max()));
        }
    }
    return params.singleBlockFastPathMaxCells;
}

// 计算实际块数：显式 clusterCount 优先；auto 模式下小网格使用单块 fast path，
// 大网格按目标块大小切分，避免单个超大 MeshBlock 构建成本失控。
uint32_t effectiveClusterCountImpl(std::size_t cellCount, const ClusteringParams& params) {
    if (cellCount == 0) {
        return 0;
    }
    if (params.clusterCount > 0) {
        return std::max<uint32_t>(
            1,
            std::min<uint32_t>(params.clusterCount, static_cast<uint32_t>(cellCount)));
    }

    const uint32_t singleBlockMaxCells = automaticSingleBlockMaxCells(params);
    if (singleBlockMaxCells > 0 && cellCount <= singleBlockMaxCells) {
        return 1;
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

// 鏃犲悜鍥涜竟褰㈤潰 key锛氭帓搴忓悗鐨?4 涓《鐐圭紪鍙风敤浜庤瘑鍒叡浜潰銆?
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

// detached component 琛ㄧず鏌愪釜 label 涓嬮櫎鏈€澶ц繛閫氬垎閲忓鐨勫皬杩為€氬垎閲忋€?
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

struct WorkRange {
    uint32_t begin = 0;
    uint32_t end = 0;
};

struct VertexCellAdjacency {
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> cells;
};

#ifdef PROJECTMESH_ENABLE_CUDA
constexpr std::size_t CUDA_CENTROID_MIN_CELLS = 1000000;
#endif

std::vector<WorkRange> makeWorkRanges(uint32_t itemCount, uint32_t workerCount) {
    if (itemCount == 0 || workerCount == 0) {
        return {};
    }

    workerCount = std::max<uint32_t>(1, std::min(workerCount, itemCount));
    std::vector<WorkRange> ranges;
    ranges.reserve(workerCount);

    const uint32_t base = itemCount / workerCount;
    const uint32_t extra = itemCount % workerCount;
    uint32_t begin = 0;
    for (uint32_t worker = 0; worker < workerCount; ++worker) {
        const uint32_t size = base + (worker < extra ? 1u : 0u);
        ranges.push_back(WorkRange{begin, begin + size});
        begin += size;
    }
    return ranges;
}

uint32_t envUnsignedOrDefault(const char* name, uint32_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }

    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value) {
        return fallback;
    }
    return static_cast<uint32_t>(std::min<unsigned long>(
        parsed,
        std::numeric_limits<uint32_t>::max()));
}

uint32_t chooseRawBlockThreadCount(uint32_t clusterCount,
                                   std::size_t vertexCount,
                                   std::size_t cellCount) {
    if (clusterCount <= 1) {
        return 1;
    }

    const uint32_t hardwareThreads = std::max(1u, std::thread::hardware_concurrency());
    uint32_t requestedThreads = envUnsignedOrDefault("PROJECTMESH_CLUSTER_BUILD_THREADS", hardwareThreads);
    requestedThreads = std::max<uint32_t>(1, requestedThreads);

    const uint64_t scratchBytesPerThread =
        static_cast<uint64_t>(vertexCount + cellCount) * sizeof(uint32_t);
    const uint64_t scratchBudgetMb = std::max<uint32_t>(
        1,
        envUnsignedOrDefault("PROJECTMESH_CLUSTER_SCRATCH_MB", 512));
    const uint64_t scratchBudgetBytes = scratchBudgetMb * 1024ull * 1024ull;
    uint32_t memoryLimitedThreads = 1;
    if (scratchBytesPerThread > 0) {
        memoryLimitedThreads = static_cast<uint32_t>(std::max<uint64_t>(
            1,
            scratchBudgetBytes / scratchBytesPerThread));
    }

    return std::max<uint32_t>(
        1,
        std::min<uint32_t>({clusterCount, requestedThreads, memoryLimitedThreads}));
}

// 鍏潰浣撲綋蹇冿紝鐢ㄤ簬 AABB 绌洪棿鍒囧垎銆?
MeshBlock buildMeshBlockFromRaw(RawMeshBlock raw, bool deviceResidentCompute = false) {
    MeshBlock block;
    if (deviceResidentCompute) {
        block.buildFromHexesForGpuCompute(
            std::move(raw.verts), std::move(raw.cells), std::move(raw.cellCentroids));
    } else {
        block.buildFromHexes(std::move(raw.verts), std::move(raw.cells), std::move(raw.cellCentroids));
    }
    block.blockId = raw.blockId;
    block.coreCellCount = raw.coreCellCount;
    block.globalVertIds = std::move(raw.globalVertIds);
    block.globalCellIds = std::move(raw.globalCellIds);
    return block;
}

Vec3 computeHexCentroid(const std::vector<Vec3>& verts, const MeshBlock::Hex& cell) {
    Vec3 centroid = Vec3::Zero();
    for (uint32_t v : cell) {
        centroid += verts[v];
    }
    return centroid / 8.0;
}

// 涓烘瘡涓?cell 棰勮绠椾綋蹇冦€傚悗缁?AABB tree 鍙搷浣?cell id 鍜屼綋蹇冦€?
std::vector<Vec3> computeCellCentroids(const std::vector<Vec3>& verts,
                                       const std::vector<MeshBlock::Hex>& cells) {
#ifdef PROJECTMESH_ENABLE_CUDA
    if (cells.size() >= CUDA_CENTROID_MIN_CELLS) {
        return computeHexCentroidsCuda(verts, cells);
    }
#endif

    std::vector<Vec3> centroids(cells.size());
    const uint32_t workerCount = std::min<uint32_t>(
        std::max(1u, std::thread::hardware_concurrency()),
        static_cast<uint32_t>((cells.size() + 32767) / 32768));
    const std::vector<WorkRange> ranges = makeWorkRanges(static_cast<uint32_t>(cells.size()), workerCount);
    if (ranges.size() <= 1) {
        for (uint32_t c = 0; c < cells.size(); ++c) {
            centroids[c] = computeHexCentroid(verts, cells[c]);
        }
        return centroids;
    }

    std::vector<std::thread> workers;
    workers.reserve(ranges.size() - 1);
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        workers.emplace_back([&, i]() {
            for (uint32_t c = ranges[i].begin; c < ranges[i].end; ++c) {
                centroids[c] = computeHexCentroid(verts, cells[c]);
            }
        });
    }
    for (uint32_t c = ranges[0].begin; c < ranges[0].end; ++c) {
        centroids[c] = computeHexCentroid(verts, cells[c]);
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    return centroids;
}

RawMeshBlock buildSingleRawMeshBlock(const std::vector<Vec3>& verts,
                                     const std::vector<MeshBlock::Hex>& cells) {
    RawMeshBlock raw;
    raw.blockId = 0;
    raw.coreCellCount = static_cast<uint32_t>(cells.size());
    raw.verts = verts;
    raw.cells = cells;
    raw.cellCentroids = computeCellCentroids(verts, cells);
    raw.globalVertIds.resize(verts.size());
    for (uint32_t v = 0; v < raw.globalVertIds.size(); ++v) {
        raw.globalVertIds[v] = v;
    }
    raw.globalCellIds.resize(cells.size());
    for (uint32_t c = 0; c < raw.globalCellIds.size(); ++c) {
        raw.globalCellIds[c] = c;
    }
    return raw;
}

FaceKey makeFaceKey(const MeshBlock::Hex& cell, uint32_t localFace) {
    FaceKey key;
    for (uint32_t i = 0; i < 4; ++i) {
        key.v[i] = cell[HEX_FACES[localFace][i]];
    }
    std::sort(key.v.begin(), key.v.end());
    return key;
}

// 鏋勫缓鍏变韩闈㈤偦鎺ュ浘銆備袱涓?cell 鎷ユ湁鐩稿悓 FaceKey 鏃惰涓哄畠浠?face-adjacent銆?
// 杩欎釜閭绘帴鍥剧敤浜庡崟杩為€氫慨澶嶅拰 ribbon 鏋勫缓涓殑杈呭姪鍏崇郴銆?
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

// vertex -> incident cells锛岀敤浜?ribbon 鎵╁紶銆?
// 褰撳墠 ribbon 瑙勫垯鏄細core cell 鎵€鏈夐《鐐?incident 鍒扮殑 cell 閮藉姞鍏?block銆?
VertexCellAdjacency buildVertexCells(
    uint32_t vertexCount,
    const std::vector<MeshBlock::Hex>& cells) {
    VertexCellAdjacency adjacency;
    adjacency.offsets.assign(static_cast<std::size_t>(vertexCount) + 1, 0);
    for (uint32_t c = 0; c < cells.size(); ++c) {
        for (uint32_t v : cells[c]) {
            if (v >= vertexCount) {
                throw std::runtime_error("Cell vertex index out of range while clustering");
            }
            ++adjacency.offsets[static_cast<std::size_t>(v) + 1];
        }
    }

    for (uint32_t v = 0; v < vertexCount; ++v) {
        adjacency.offsets[static_cast<std::size_t>(v) + 1] += adjacency.offsets[v];
    }

    adjacency.cells.resize(adjacency.offsets.back());
    std::vector<uint32_t> cursor = adjacency.offsets;
    for (uint32_t c = 0; c < cells.size(); ++c) {
        for (uint32_t v : cells[c]) {
            adjacency.cells[cursor[v]++] = c;
        }
    }
    return adjacency;
}

// 寮哄埗姣忎釜 label 鍦?face-adjacency 鎰忎箟涓嬪崟杩為€氥€?
//
// 瀵规瘡涓?label锛?
// 1. BFS 鎵惧嚭鎵€鏈夎繛閫氬垎閲忋€?
// 2. 淇濈暀鏈€澶у垎閲忋€?
// 3. 灏嗗叾瀹?detached 鍒嗛噺骞跺叆鎺ヨЕ闈㈡渶澶氱殑鐩搁偦 label銆?
//
// 娉ㄦ剰锛氳姝ラ浼樺厛淇濊瘉杩為€氭€э紝浼氱壓鐗蹭弗鏍肩殑鍧楀ぇ灏忓潎琛°€?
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

// AABB tree 鐨勯€掑綊鑺傜偣鍒囧垎銆?
//
// cellIds[begin, end) 琛ㄧず褰撳墠鑺傜偣鍖呭惈鐨?cell銆?
// leafCount 琛ㄧず璇ヨ妭鐐规渶缁堥渶瑕佸垏鎴愬灏戜釜鍙跺瓙鍧椼€?
// 鍒囧垎绛栫暐涓烘渶闀胯酱 + 鎸夌洰鏍囧彾瀛愭暟閲忔瘮渚嬭繘琛?nth_element 涓綅鏁板垏鍒嗐€?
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

// 瀵?cell 浣撳績闆嗗悎鎵ц AABB tree 鍒嗗壊锛岃緭鍑哄垵濮?labels銆?
// 杩欓噷杩樻病鏈夎€冭檻鎷撴墤杩為€氭€э紝杩為€氭€х敱鍚庣画 enforceConnectedLabels() 淇銆?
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

double distanceSquaredToClosestCenter(const Vec3& point,
                                      const std::vector<Vec3>& centers) {
    double best = std::numeric_limits<double>::max();
    for (const Vec3& center : centers) {
        best = std::min(best, static_cast<double>((point - center).squaredNorm()));
    }
    return best;
}

std::vector<Vec3> initializePartitionCenters(const std::vector<Vec3>& centroids,
                                             uint32_t clusterCount) {
    const uint32_t k = std::max<uint32_t>(
        1,
        std::min<uint32_t>(clusterCount, static_cast<uint32_t>(centroids.size())));

    std::vector<Vec3> centers;
    centers.reserve(k);
    centers.push_back(centroids[0]);

    while (centers.size() < k) {
        uint32_t bestCell = 0;
        double bestDistance = -1.0;
        for (uint32_t c = 0; c < centroids.size(); ++c) {
            const double distance = distanceSquaredToClosestCenter(centroids[c], centers);
            if (distance > bestDistance) {
                bestDistance = distance;
                bestCell = c;
            }
        }
        centers.push_back(centroids[bestCell]);
    }
    return centers;
}

std::vector<uint32_t> kmeansPartitionCentroids(const std::vector<Vec3>& centroids,
                                               uint32_t clusterCount,
                                               uint32_t iterations) {
    if (centroids.empty()) {
        return {};
    }

    const uint32_t k = std::max<uint32_t>(
        1,
        std::min<uint32_t>(clusterCount, static_cast<uint32_t>(centroids.size())));
    std::vector<Vec3> centers = initializePartitionCenters(centroids, k);
    std::vector<uint32_t> labels(centroids.size(), 0);

    for (uint32_t iter = 0; iter < std::max<uint32_t>(1, iterations); ++iter) {
        bool changed = false;
        for (uint32_t c = 0; c < centroids.size(); ++c) {
            uint32_t bestLabel = 0;
            double bestDistance = std::numeric_limits<double>::max();
            for (uint32_t label = 0; label < k; ++label) {
                const double distance = (centroids[c] - centers[label]).squaredNorm();
                if (distance < bestDistance) {
                    bestDistance = distance;
                    bestLabel = label;
                }
            }
            if (labels[c] != bestLabel) {
                labels[c] = bestLabel;
                changed = true;
            }
        }

        std::vector<Vec3> sums(k, Vec3::Zero());
        std::vector<uint32_t> counts(k, 0);
        for (uint32_t c = 0; c < centroids.size(); ++c) {
            sums[labels[c]] += centroids[c];
            ++counts[labels[c]];
        }

        for (uint32_t label = 0; label < k; ++label) {
            if (counts[label] > 0) {
                centers[label] = sums[label] / static_cast<double>(counts[label]);
            } else {
                uint32_t replacement = 0;
                double bestDistance = -1.0;
                for (uint32_t c = 0; c < centroids.size(); ++c) {
                    const double distance = distanceSquaredToClosestCenter(centroids[c], centers);
                    if (distance > bestDistance) {
                        bestDistance = distance;
                        replacement = c;
                    }
                }
                centers[label] = centroids[replacement];
            }
        }

        if (!changed) {
            break;
        }
    }

    return labels;
}

struct GraphCandidate {
    double priority = 0.0;
    uint32_t label = 0;
    uint32_t cell = 0;

    bool operator<(const GraphCandidate& other) const {
        if (priority != other.priority) {
            return priority > other.priority;
        }
        if (label != other.label) {
            return label > other.label;
        }
        return cell > other.cell;
    }
};

std::vector<uint32_t> graphPartitionLabels(const std::vector<Vec3>& centroids,
                                           const std::vector<std::vector<uint32_t>>& adjacency,
                                           uint32_t clusterCount) {
    if (centroids.empty()) {
        return {};
    }

    const uint32_t k = std::max<uint32_t>(
        1,
        std::min<uint32_t>(clusterCount, static_cast<uint32_t>(centroids.size())));
    if (k == 1) {
        return std::vector<uint32_t>(centroids.size(), 0);
    }

    const std::vector<Vec3> centers = initializePartitionCenters(centroids, k);
    std::vector<uint32_t> seedCells(k, 0);
    std::vector<uint8_t> usedSeed(centroids.size(), 0);
    for (uint32_t label = 0; label < k; ++label) {
        uint32_t bestCell = 0;
        double bestDistance = std::numeric_limits<double>::max();
        for (uint32_t c = 0; c < centroids.size(); ++c) {
            if (usedSeed[c]) {
                continue;
            }
            const double distance = (centroids[c] - centers[label]).squaredNorm();
            if (distance < bestDistance) {
                bestDistance = distance;
                bestCell = c;
            }
        }
        seedCells[label] = bestCell;
        usedSeed[bestCell] = 1;
    }

    const uint32_t maxClusterSize = static_cast<uint32_t>(
        (static_cast<uint64_t>(centroids.size()) + k - 1) / k);
    const uint32_t unassigned = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> labels(centroids.size(), unassigned);
    std::vector<uint32_t> counts(k, 0);
    std::priority_queue<GraphCandidate> queue;

    for (uint32_t label = 0; label < k; ++label) {
        const uint32_t seed = seedCells[label];
        labels[seed] = label;
        counts[label] = 1;
        for (uint32_t nb : adjacency[seed]) {
            queue.push(GraphCandidate{(centroids[nb] - centers[label]).squaredNorm(), label, nb});
        }
    }

    while (!queue.empty()) {
        const GraphCandidate candidate = queue.top();
        queue.pop();
        if (labels[candidate.cell] != unassigned || counts[candidate.label] >= maxClusterSize) {
            continue;
        }

        labels[candidate.cell] = candidate.label;
        ++counts[candidate.label];
        for (uint32_t nb : adjacency[candidate.cell]) {
            if (labels[nb] == unassigned) {
                queue.push(GraphCandidate{
                    (centroids[nb] - centers[candidate.label]).squaredNorm(),
                    candidate.label,
                    nb});
            }
        }
    }

    for (uint32_t c = 0; c < centroids.size(); ++c) {
        if (labels[c] != unassigned) {
            continue;
        }

        uint32_t bestLabel = 0;
        double bestDistance = std::numeric_limits<double>::max();
        for (uint32_t label = 0; label < k; ++label) {
            if (counts[label] >= maxClusterSize && c + 1 < centroids.size()) {
                continue;
            }
            const double distance = (centroids[c] - centers[label]).squaredNorm();
            if (distance < bestDistance) {
                bestDistance = distance;
                bestLabel = label;
            }
        }
        labels[c] = bestLabel;
        ++counts[bestLabel];
    }

    return labels;
}

std::vector<uint32_t> partitionLabels(const std::vector<Vec3>& centroids,
                                      const std::vector<MeshBlock::Hex>& cells,
                                      const std::vector<std::vector<uint32_t>>& adjacency,
                                      uint32_t clusterCount,
                                      const ClusteringParams& params) {
    switch (params.method) {
    case ClusteringMethod::Aabb:
        return aabbTreePartitionCentroids(centroids, clusterCount);
    case ClusteringMethod::KMeans:
        return kmeansPartitionCentroids(centroids, clusterCount, params.kmeansIterations);
    case ClusteringMethod::Graph:
        if (adjacency.empty() && !cells.empty()) {
            return graphPartitionLabels(centroids, buildCellFaceAdjacency(cells), clusterCount);
        }
        return graphPartitionLabels(centroids, adjacency, clusterCount);
    }
    return aabbTreePartitionCentroids(centroids, clusterCount);
}

RawMeshBlock buildRawBlockForCluster(
    uint32_t cluster,
    const std::vector<std::vector<uint32_t>>& coreCells,
    const std::vector<uint32_t>& labels,
    const VertexCellAdjacency& vertexCells,
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const std::vector<Vec3>& centroids,
    std::vector<uint32_t>& vertexLocal,
    std::vector<uint32_t>& touchedLocalVerts,
    std::vector<uint32_t>& cellStamp) {
    const uint32_t invalidIndex = std::numeric_limits<uint32_t>::max();

    std::vector<uint32_t> coreVerts;
    coreVerts.reserve(coreCells[cluster].size() * 4);
    std::vector<uint32_t> ribbonCells;
    ribbonCells.reserve(coreCells[cluster].size());

    for (uint32_t c : coreCells[cluster]) {
        for (uint32_t v : cells[c]) {
            if (vertexLocal[v] == invalidIndex) {
                vertexLocal[v] = 0;
                coreVerts.push_back(v);
            }
        }
    }

    const uint32_t cellToken = cluster + 1;
    for (uint32_t v : coreVerts) {
        const uint32_t begin = vertexCells.offsets[v];
        const uint32_t end = vertexCells.offsets[static_cast<std::size_t>(v) + 1];
        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t adjacentCell = vertexCells.cells[i];
            if (labels[adjacentCell] != cluster && cellStamp[adjacentCell] != cellToken) {
                cellStamp[adjacentCell] = cellToken;
                ribbonCells.push_back(adjacentCell);
            }
        }
    }

    for (uint32_t v : coreVerts) {
        vertexLocal[v] = invalidIndex;
    }

    const std::size_t orderedCellCount = coreCells[cluster].size() + ribbonCells.size();
    std::vector<Vec3> localVerts;
    std::vector<Vec3> localCellCentroids;
    std::vector<uint32_t> globalVertIds;
    std::vector<MeshBlock::Hex> localCells;
    std::vector<uint32_t> globalCellIds;
    localVerts.reserve(std::min<std::size_t>(verts.size(), orderedCellCount * 4));
    globalVertIds.reserve(std::min<std::size_t>(verts.size(), orderedCellCount * 4));
    localCells.reserve(orderedCellCount);
    localCellCentroids.reserve(orderedCellCount);
    globalCellIds.reserve(orderedCellCount);
    touchedLocalVerts.clear();
    touchedLocalVerts.reserve(std::min<std::size_t>(verts.size(), orderedCellCount * 4));

    auto localVertex = [&](uint32_t globalId) -> uint32_t {
        uint32_t localId = vertexLocal[globalId];
        if (localId != invalidIndex) {
            return localId;
        }
        localId = static_cast<uint32_t>(localVerts.size());
        vertexLocal[globalId] = localId;
        touchedLocalVerts.push_back(globalId);
        localVerts.push_back(verts[globalId]);
        globalVertIds.push_back(globalId);
        return localId;
    };

    auto appendCell = [&](uint32_t globalCell) {
        MeshBlock::Hex localHex{};
        for (uint32_t i = 0; i < 8; ++i) {
            localHex[i] = localVertex(cells[globalCell][i]);
        }
        localCells.push_back(localHex);
        localCellCentroids.push_back(centroids[globalCell]);
        globalCellIds.push_back(globalCell);
    };

    for (uint32_t c : coreCells[cluster]) {
        appendCell(c);
    }
    for (uint32_t c : ribbonCells) {
        appendCell(c);
    }

    for (uint32_t v : touchedLocalVerts) {
        vertexLocal[v] = invalidIndex;
    }

    RawMeshBlock raw;
    raw.blockId = cluster;
    raw.coreCellCount = static_cast<uint32_t>(coreCells[cluster].size());
    raw.verts = std::move(localVerts);
    raw.cells = std::move(localCells);
    raw.cellCentroids = std::move(localCellCentroids);
    raw.globalVertIds = std::move(globalVertIds);
    raw.globalCellIds = std::move(globalCellIds);
    return raw;
}

} // namespace

// 瀵瑰鍒嗗壊鎺ュ彛锛欰ABB 绌洪棿鍒囧垎 + 鍏变韩闈㈠崟杩為€氫慨澶嶃€?
uint32_t effectiveClusterCount(std::size_t cellCount, const ClusteringParams& params) {
    return effectiveClusterCountImpl(cellCount, params);
}

std::vector<uint32_t> aabbTreePartitionHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    if (cells.empty()) {
        return {};
    }

    const uint32_t clusterCount = effectiveClusterCount(cells.size(), params);
    if (clusterCount == 1) {
        return std::vector<uint32_t>(cells.size(), 0);
    }
    const std::vector<Vec3> centroids = computeCellCentroids(verts, cells);
    const std::vector<std::vector<uint32_t>> adjacency = buildCellFaceAdjacency(cells);
    std::vector<uint32_t> labels =
        partitionLabels(centroids, cells, adjacency, clusterCount, params);
    labels = enforceConnectedLabels(std::move(labels), adjacency, clusterCount);
    labels = refineBoundaryLabels(std::move(labels), adjacency, clusterCount, params);
    return enforceConnectedLabels(std::move(labels), adjacency, clusterCount);
}

// 鏍规嵁鍒嗗壊 labels 鏋勫缓姣忎釜 MeshBlock銆?
//
// 姣忎釜 block 鐨?cell 椤哄簭涓猴細
// 1. 褰撳墠 label 瀵瑰簲鐨?core cells銆?
// 2. core 椤剁偣 1-ring incident 鍒扮殑闈?core cells锛屼綔涓?ribbon銆?
std::vector<RawMeshBlock> buildClusteredRawMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    if (verts.empty() || cells.empty()) {
        return {};
    }

    const uint32_t activeClusterCount = effectiveClusterCount(cells.size(), params);
    const bool trace = clusteringTraceEnabled();
    const auto totalBegin = std::chrono::steady_clock::now();

    if (activeClusterCount == 1) {
        const auto blockBegin = std::chrono::steady_clock::now();
        std::vector<RawMeshBlock> blocks;
        blocks.push_back(buildSingleRawMeshBlock(verts, cells));
        if (trace) {
            std::cerr << "clustering detail\n";
            std::cerr << "  mode:            single-block fast path\n";
            std::cerr << "  raw block:       " << elapsedMs(blockBegin, std::chrono::steady_clock::now()) << " ms\n";
            std::cerr << "  total:           " << elapsedMs(totalBegin, std::chrono::steady_clock::now()) << " ms\n";
        }
        return blocks;
    }

    const auto centroidsBegin = std::chrono::steady_clock::now();
    const std::vector<Vec3> centroids = computeCellCentroids(verts, cells);
    const auto centroidsEnd = std::chrono::steady_clock::now();

    const auto adjacencyBegin = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> adjacency;
    if (params.method == ClusteringMethod::Graph ||
        params.enforceConnected ||
        params.enableBoundaryRefinement) {
        adjacency = buildCellFaceAdjacency(cells);
    }
    const auto adjacencyEnd = std::chrono::steady_clock::now();

    const auto partitionBegin = std::chrono::steady_clock::now();
    std::vector<uint32_t> labels =
        partitionLabels(centroids, cells, adjacency, activeClusterCount, params);
    const auto partitionEnd = std::chrono::steady_clock::now();

    const auto connected1Begin = std::chrono::steady_clock::now();
    if (params.enforceConnected) {
        labels = enforceConnectedLabels(std::move(labels), adjacency, activeClusterCount);
    }
    const auto connected1End = std::chrono::steady_clock::now();

    const auto refineBegin = std::chrono::steady_clock::now();
    labels = refineBoundaryLabels(std::move(labels), adjacency, activeClusterCount, params);
    const auto refineEnd = std::chrono::steady_clock::now();

    const auto connected2Begin = std::chrono::steady_clock::now();
    if (params.enforceConnected) {
        labels = enforceConnectedLabels(std::move(labels), adjacency, activeClusterCount);
    }
    const auto connected2End = std::chrono::steady_clock::now();

    uint32_t clusterCount = 0;
    for (uint32_t label : labels) {
        clusterCount = std::max(clusterCount, label + 1);
    }

    const auto coreBegin = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> coreCells(clusterCount);
    for (uint32_t c = 0; c < labels.size(); ++c) {
        coreCells[labels[c]].push_back(c);
    }
    const auto coreEnd = std::chrono::steady_clock::now();

    const auto vertexCellsBegin = std::chrono::steady_clock::now();
    const VertexCellAdjacency vertexCells =
        buildVertexCells(static_cast<uint32_t>(verts.size()), cells);
    const auto vertexCellsEnd = std::chrono::steady_clock::now();

    std::vector<RawMeshBlock> blockSlots(clusterCount);
    std::vector<uint8_t> blockPresent(clusterCount, 0);

    const auto blockBuildBegin = std::chrono::steady_clock::now();
    const uint32_t rawBlockThreads = chooseRawBlockThreadCount(clusterCount, verts.size(), cells.size());
    const std::vector<WorkRange> ranges = makeWorkRanges(clusterCount, rawBlockThreads);
    const uint32_t invalidIndex = std::numeric_limits<uint32_t>::max();

    auto buildRange = [&](const WorkRange& range) {
        std::vector<uint32_t> vertexLocal(verts.size(), invalidIndex);
        std::vector<uint32_t> touchedLocalVerts;
        std::vector<uint32_t> cellStamp(cells.size(), 0);

        for (uint32_t cluster = range.begin; cluster < range.end; ++cluster) {
            if (coreCells[cluster].empty()) {
                continue;
            }

            blockSlots[cluster] = buildRawBlockForCluster(
                cluster,
                coreCells,
                labels,
                vertexCells,
                verts,
                cells,
                centroids,
                vertexLocal,
                touchedLocalVerts,
                cellStamp);
            blockPresent[cluster] = 1;
        }
    };

    if (ranges.size() <= 1) {
        buildRange(ranges.empty() ? WorkRange{0, clusterCount} : ranges[0]);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(ranges.size() - 1);
        for (std::size_t i = 1; i < ranges.size(); ++i) {
            workers.emplace_back([&, i]() {
                buildRange(ranges[i]);
            });
        }
        buildRange(ranges[0]);
        for (std::thread& worker : workers) {
            worker.join();
        }
    }
    const auto blockBuildEnd = std::chrono::steady_clock::now();

    std::vector<RawMeshBlock> blocks;
    blocks.reserve(clusterCount);
    for (uint32_t cluster = 0; cluster < clusterCount; ++cluster) {
        if (blockPresent[cluster]) {
            blocks.push_back(std::move(blockSlots[cluster]));
        }
    }

    if (trace) {
        std::cerr << "clustering detail\n";
        std::cerr << "  centroids:       " << elapsedMs(centroidsBegin, centroidsEnd) << " ms\n";
        std::cerr << "  partition:       " << elapsedMs(partitionBegin, partitionEnd) << " ms\n";
        std::cerr << "  face adjacency:  " << elapsedMs(adjacencyBegin, adjacencyEnd) << " ms\n";
        std::cerr << "  connected pass1: " << elapsedMs(connected1Begin, connected1End) << " ms\n";
        std::cerr << "  refinement:      " << elapsedMs(refineBegin, refineEnd) << " ms\n";
        std::cerr << "  connected pass2: " << elapsedMs(connected2Begin, connected2End) << " ms\n";
        std::cerr << "  core lists:      " << elapsedMs(coreBegin, coreEnd) << " ms\n";
        std::cerr << "  vertex cells:    " << elapsedMs(vertexCellsBegin, vertexCellsEnd) << " ms\n";
        std::cerr << "  raw block threads: " << rawBlockThreads << '\n';
        std::cerr << "  raw blocks:      " << elapsedMs(blockBuildBegin, blockBuildEnd) << " ms\n";
        std::cerr << "  total:           " << elapsedMs(totalBegin, std::chrono::steady_clock::now()) << " ms\n";
    }

    return blocks;
}

std::vector<MeshBlock> buildClusteredMeshBlocks(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    return buildClusteredMeshBlocksWithTiming(verts, cells, params).blocks;
}

ClusteredMeshBlockBuildResult buildClusteredMeshBlocksWithTiming(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    ClusteredMeshBlockBuildResult result;
    if (verts.empty() || cells.empty()) {
        return result;
    }

    const uint32_t activeClusterCount = effectiveClusterCount(cells.size(), params);
    const bool trace = clusteringTraceEnabled();
    const auto totalBegin = std::chrono::steady_clock::now();

    if (activeClusterCount == 1) {
        const auto meshBlockBegin = std::chrono::steady_clock::now();
        result.blocks.push_back(buildMeshBlockFromRaw(buildSingleRawMeshBlock(verts, cells), true));
        const auto meshBlockEnd = std::chrono::steady_clock::now();
        result.timing.buildMeshBlocksMs = elapsedMs(meshBlockBegin, meshBlockEnd);
        result.timing.buildBlockStructuresMs = result.timing.buildMeshBlocksMs;
        result.timing.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
        if (trace) {
            std::cerr << "clustering detail\n";
            std::cerr << "  mode:            single-block meshblock path\n";
            std::cerr << "  mesh blocks:     " << result.timing.buildMeshBlocksMs << " ms\n";
            std::cerr << "  total:           " << result.timing.totalMs << " ms\n";
        }
        return result;
    }

    const auto centroidsBegin = std::chrono::steady_clock::now();
    const std::vector<Vec3> centroids = computeCellCentroids(verts, cells);
    const auto centroidsEnd = std::chrono::steady_clock::now();
    result.timing.computeCellCentroidsMs = elapsedMs(centroidsBegin, centroidsEnd);

    const auto adjacencyBegin = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> adjacency;
    if (params.method == ClusteringMethod::Graph ||
        params.enforceConnected ||
        params.enableBoundaryRefinement) {
        adjacency = buildCellFaceAdjacency(cells);
    }
    const auto adjacencyEnd = std::chrono::steady_clock::now();

    const auto partitionBegin = std::chrono::steady_clock::now();
    std::vector<uint32_t> labels =
        partitionLabels(centroids, cells, adjacency, activeClusterCount, params);
    const auto partitionEnd = std::chrono::steady_clock::now();
    result.timing.aabbClusteringMs = elapsedMs(partitionBegin, partitionEnd);

    const auto connected1Begin = std::chrono::steady_clock::now();
    if (params.enforceConnected) {
        labels = enforceConnectedLabels(std::move(labels), adjacency, activeClusterCount);
    }
    const auto connected1End = std::chrono::steady_clock::now();

    const auto refineBegin = std::chrono::steady_clock::now();
    labels = refineBoundaryLabels(std::move(labels), adjacency, activeClusterCount, params);
    const auto refineEnd = std::chrono::steady_clock::now();

    const auto connected2Begin = std::chrono::steady_clock::now();
    if (params.enforceConnected) {
        labels = enforceConnectedLabels(std::move(labels), adjacency, activeClusterCount);
    }
    const auto connected2End = std::chrono::steady_clock::now();

    uint32_t clusterCount = 0;
    for (uint32_t label : labels) {
        clusterCount = std::max(clusterCount, label + 1);
    }

    const auto coreBegin = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> coreCells(clusterCount);
    for (uint32_t c = 0; c < labels.size(); ++c) {
        coreCells[labels[c]].push_back(c);
    }
    const auto coreEnd = std::chrono::steady_clock::now();

    const auto vertexCellsBegin = std::chrono::steady_clock::now();
    const VertexCellAdjacency vertexCells =
        buildVertexCells(static_cast<uint32_t>(verts.size()), cells);
    const auto vertexCellsEnd = std::chrono::steady_clock::now();

    std::vector<MeshBlock> blockSlots(clusterCount);
    std::vector<uint8_t> blockPresent(clusterCount, 0);

    const auto meshBlockBegin = std::chrono::steady_clock::now();
    const uint32_t buildThreads = chooseRawBlockThreadCount(clusterCount, verts.size(), cells.size());
    const std::vector<WorkRange> ranges = makeWorkRanges(clusterCount, buildThreads);
    const uint32_t invalidIndex = std::numeric_limits<uint32_t>::max();

    auto buildRange = [&](const WorkRange& range) {
        std::vector<uint32_t> vertexLocal(verts.size(), invalidIndex);
        std::vector<uint32_t> touchedLocalVerts;
        std::vector<uint32_t> cellStamp(cells.size(), 0);

        for (uint32_t cluster = range.begin; cluster < range.end; ++cluster) {
            if (coreCells[cluster].empty()) {
                continue;
            }

            RawMeshBlock raw = buildRawBlockForCluster(
                cluster,
                coreCells,
                labels,
                vertexCells,
                verts,
                cells,
                centroids,
                vertexLocal,
                touchedLocalVerts,
                cellStamp);
            blockSlots[cluster] = buildMeshBlockFromRaw(std::move(raw), true);
            blockPresent[cluster] = 1;
        }
    };

    if (ranges.size() <= 1) {
        buildRange(ranges.empty() ? WorkRange{0, clusterCount} : ranges[0]);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(ranges.size() - 1);
        for (std::size_t i = 1; i < ranges.size(); ++i) {
            workers.emplace_back([&, i]() {
                buildRange(ranges[i]);
            });
        }
        buildRange(ranges[0]);
        for (std::thread& worker : workers) {
            worker.join();
        }
    }
    const auto meshBlockEnd = std::chrono::steady_clock::now();

    result.blocks.reserve(clusterCount);
    for (uint32_t cluster = 0; cluster < clusterCount; ++cluster) {
        if (blockPresent[cluster]) {
            result.blocks.push_back(std::move(blockSlots[cluster]));
        }
    }
    result.timing.buildMeshBlocksMs = elapsedMs(meshBlockBegin, meshBlockEnd);
    result.timing.buildBlockStructuresMs = elapsedMs(coreBegin, meshBlockEnd);
    result.timing.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());

    if (trace) {
        std::cerr << "clustering detail\n";
        std::cerr << "  centroids:       " << elapsedMs(centroidsBegin, centroidsEnd) << " ms\n";
        std::cerr << "  partition:       " << elapsedMs(partitionBegin, partitionEnd) << " ms\n";
        std::cerr << "  face adjacency:  " << elapsedMs(adjacencyBegin, adjacencyEnd) << " ms\n";
        std::cerr << "  connected pass1: " << elapsedMs(connected1Begin, connected1End) << " ms\n";
        std::cerr << "  refinement:      " << elapsedMs(refineBegin, refineEnd) << " ms\n";
        std::cerr << "  connected pass2: " << elapsedMs(connected2Begin, connected2End) << " ms\n";
        std::cerr << "  core lists:      " << elapsedMs(coreBegin, coreEnd) << " ms\n";
        std::cerr << "  vertex cells:    " << elapsedMs(vertexCellsBegin, vertexCellsEnd) << " ms\n";
        std::cerr << "  mesh block threads: " << buildThreads << '\n';
        std::cerr << "  mesh blocks:     " << result.timing.buildMeshBlocksMs << " ms\n";
        std::cerr << "  total:           " << result.timing.totalMs << " ms\n";
    }

    return result;
}

ClusteredMeshBlockBuildTiming buildClusteredMeshBlocksStreaming(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params,
    const std::function<void(MeshBlock&&)>& onBlockReady) {
    ClusteredMeshBlockBuildTiming timing;
    if (verts.empty() || cells.empty()) {
        return timing;
    }

    const uint32_t activeClusterCount = effectiveClusterCount(cells.size(), params);
    const bool trace = clusteringTraceEnabled();
    const auto totalBegin = std::chrono::steady_clock::now();

    if (activeClusterCount == 1) {
        const auto meshBlockBegin = std::chrono::steady_clock::now();
        onBlockReady(buildMeshBlockFromRaw(buildSingleRawMeshBlock(verts, cells), true));
        const auto meshBlockEnd = std::chrono::steady_clock::now();
        timing.buildMeshBlocksMs = elapsedMs(meshBlockBegin, meshBlockEnd);
        timing.buildBlockStructuresMs = timing.buildMeshBlocksMs;
        timing.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());
        if (trace) {
            std::cerr << "clustering detail\n";
            std::cerr << "  mode:            single-block streaming meshblock path\n";
            std::cerr << "  mesh blocks:     " << timing.buildMeshBlocksMs << " ms\n";
            std::cerr << "  total:           " << timing.totalMs << " ms\n";
        }
        return timing;
    }

    const auto centroidsBegin = std::chrono::steady_clock::now();
    const std::vector<Vec3> centroids = computeCellCentroids(verts, cells);
    const auto centroidsEnd = std::chrono::steady_clock::now();
    timing.computeCellCentroidsMs = elapsedMs(centroidsBegin, centroidsEnd);

    const auto adjacencyBegin = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> adjacency;
    if (params.method == ClusteringMethod::Graph ||
        params.enforceConnected ||
        params.enableBoundaryRefinement) {
        adjacency = buildCellFaceAdjacency(cells);
    }
    const auto adjacencyEnd = std::chrono::steady_clock::now();

    const auto partitionBegin = std::chrono::steady_clock::now();
    std::vector<uint32_t> labels =
        partitionLabels(centroids, cells, adjacency, activeClusterCount, params);
    const auto partitionEnd = std::chrono::steady_clock::now();
    timing.aabbClusteringMs = elapsedMs(partitionBegin, partitionEnd);

    const auto connected1Begin = std::chrono::steady_clock::now();
    if (params.enforceConnected) {
        labels = enforceConnectedLabels(std::move(labels), adjacency, activeClusterCount);
    }
    const auto connected1End = std::chrono::steady_clock::now();

    const auto refineBegin = std::chrono::steady_clock::now();
    labels = refineBoundaryLabels(std::move(labels), adjacency, activeClusterCount, params);
    const auto refineEnd = std::chrono::steady_clock::now();

    const auto connected2Begin = std::chrono::steady_clock::now();
    if (params.enforceConnected) {
        labels = enforceConnectedLabels(std::move(labels), adjacency, activeClusterCount);
    }
    const auto connected2End = std::chrono::steady_clock::now();

    uint32_t clusterCount = 0;
    for (uint32_t label : labels) {
        clusterCount = std::max(clusterCount, label + 1);
    }

    const auto coreBegin = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> coreCells(clusterCount);
    for (uint32_t c = 0; c < labels.size(); ++c) {
        coreCells[labels[c]].push_back(c);
    }
    const auto coreEnd = std::chrono::steady_clock::now();

    const auto vertexCellsBegin = std::chrono::steady_clock::now();
    const VertexCellAdjacency vertexCells =
        buildVertexCells(static_cast<uint32_t>(verts.size()), cells);
    const auto vertexCellsEnd = std::chrono::steady_clock::now();

    const auto meshBlockBegin = std::chrono::steady_clock::now();
    const uint32_t buildThreads = chooseRawBlockThreadCount(clusterCount, verts.size(), cells.size());
    const std::vector<WorkRange> ranges = makeWorkRanges(clusterCount, buildThreads);
    const uint32_t invalidIndex = std::numeric_limits<uint32_t>::max();

    auto buildRange = [&](const WorkRange& range) {
        std::vector<uint32_t> vertexLocal(verts.size(), invalidIndex);
        std::vector<uint32_t> touchedLocalVerts;
        std::vector<uint32_t> cellStamp(cells.size(), 0);

        for (uint32_t cluster = range.begin; cluster < range.end; ++cluster) {
            if (coreCells[cluster].empty()) {
                continue;
            }

            RawMeshBlock raw = buildRawBlockForCluster(
                cluster,
                coreCells,
                labels,
                vertexCells,
                verts,
                cells,
                centroids,
                vertexLocal,
                touchedLocalVerts,
                cellStamp);
            onBlockReady(buildMeshBlockFromRaw(std::move(raw), true));
        }
    };

    if (ranges.size() <= 1) {
        buildRange(ranges.empty() ? WorkRange{0, clusterCount} : ranges[0]);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(ranges.size() - 1);
        for (std::size_t i = 1; i < ranges.size(); ++i) {
            workers.emplace_back([&, i]() {
                buildRange(ranges[i]);
            });
        }
        buildRange(ranges[0]);
        for (std::thread& worker : workers) {
            worker.join();
        }
    }
    const auto meshBlockEnd = std::chrono::steady_clock::now();

    timing.buildMeshBlocksMs = elapsedMs(meshBlockBegin, meshBlockEnd);
    timing.buildBlockStructuresMs = elapsedMs(coreBegin, meshBlockEnd);
    timing.totalMs = elapsedMs(totalBegin, std::chrono::steady_clock::now());

    if (trace) {
        std::cerr << "clustering detail\n";
        std::cerr << "  centroids:       " << elapsedMs(centroidsBegin, centroidsEnd) << " ms\n";
        std::cerr << "  partition:       " << elapsedMs(partitionBegin, partitionEnd) << " ms\n";
        std::cerr << "  face adjacency:  " << elapsedMs(adjacencyBegin, adjacencyEnd) << " ms\n";
        std::cerr << "  connected pass1: " << elapsedMs(connected1Begin, connected1End) << " ms\n";
        std::cerr << "  refinement:      " << elapsedMs(refineBegin, refineEnd) << " ms\n";
        std::cerr << "  connected pass2: " << elapsedMs(connected2Begin, connected2End) << " ms\n";
        std::cerr << "  core lists:      " << elapsedMs(coreBegin, coreEnd) << " ms\n";
        std::cerr << "  vertex cells:    " << elapsedMs(vertexCellsBegin, vertexCellsEnd) << " ms\n";
        std::cerr << "  mesh block threads: " << buildThreads << '\n';
        std::cerr << "  mesh blocks:     " << timing.buildMeshBlocksMs << " ms\n";
        std::cerr << "  total:           " << timing.totalMs << " ms\n";
    }

    return timing;
}

} // namespace meshblock
