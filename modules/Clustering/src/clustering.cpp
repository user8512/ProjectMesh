#include "clustering.h"

#ifdef PROJECTMESH_ENABLE_CUDA
#include "MeshBlockCuda.cuh"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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

struct FallbackSeed {
    uint32_t cell = std::numeric_limits<uint32_t>::max();
    uint32_t label = 0;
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

double envDoubleOrDefault(const char* name, double fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }

    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    return end == value ? fallback : parsed;
}

uint32_t countChangedLabels(const std::vector<uint32_t>& before,
                            const std::vector<uint32_t>& after) {
    const std::size_t count = std::min(before.size(), after.size());
    uint32_t changed = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (before[i] != after[i]) {
            ++changed;
        }
    }
    return changed;
}

double labelCountCoefficientOfVariation(const std::vector<uint32_t>& labels,
                                        uint32_t clusterCount) {
    if (labels.empty() || clusterCount == 0) {
        return 0.0;
    }

    std::vector<double> counts(clusterCount, 0.0);
    for (uint32_t label : labels) {
        if (label < clusterCount) {
            counts[label] += 1.0;
        }
    }

    const double mean = static_cast<double>(labels.size()) / static_cast<double>(clusterCount);
    if (mean <= 0.0) {
        return 0.0;
    }

    double variance = 0.0;
    for (double count : counts) {
        const double delta = count - mean;
        variance += delta * delta;
    }
    variance /= static_cast<double>(clusterCount);
    return std::sqrt(variance) / mean;
}

BlockPartitionMethod effectivePartitionMethod(const ClusteringParams& params) {
    const char* value = std::getenv("PROJECTMESH_PARTITION_METHOD");
    if (value == nullptr || value[0] == '\0') {
        return params.partitionMethod;
    }

    const std::string method(value);
    if (method == "aabb" || method == "AABB" || method == "0") {
        return BlockPartitionMethod::Aabb;
    }
    if (method == "kmeans-basic" || method == "basic-kmeans" ||
        method == "basic" || method == "2") {
        return BlockPartitionMethod::BasicKMeans;
    }
    if (method == "topology-repair" || method == "repair" ||
        method == "kmeans-repair" || method == "3") {
        return BlockPartitionMethod::TopologyRepair;
    }
    if (method == "kmeans" || method == "KMEANS" ||
        method == "topology" || method == "topology-aware" || method == "1") {
        return BlockPartitionMethod::TopologyAwareKMeans;
    }
    return params.partitionMethod;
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

// 鏋勫缓鍏变韩闈㈤偦鎺ュ浘銆備袱涓?cell 鎷ユ湁鐩稿悓 FaceKey 鏃惰涓哄畠浠?face-adjacent銆?
// 杩欎釜閭绘帴鍥剧敤浜庡崟杩為€氫慨澶嶅拰 ribbon 鏋勫缓涓殑杈呭姪鍏崇郴銆?
std::vector<std::vector<uint32_t>> buildCellFaceAdjacency(
    const std::vector<MeshBlock::Hex>& cells) {
    VertexCellAdjacency vertexCells;
    uint32_t vertexCount = 0;
    for (const MeshBlock::Hex& cell : cells) {
        for (uint32_t v : cell) {
            vertexCount = std::max(vertexCount, v + 1);
        }
    }

    vertexCells.offsets.assign(static_cast<std::size_t>(vertexCount) + 1, 0);
    for (const MeshBlock::Hex& cell : cells) {
        for (uint32_t v : cell) {
            ++vertexCells.offsets[static_cast<std::size_t>(v) + 1];
        }
    }
    for (uint32_t v = 0; v < vertexCount; ++v) {
        vertexCells.offsets[static_cast<std::size_t>(v) + 1] += vertexCells.offsets[v];
    }
    vertexCells.cells.resize(vertexCells.offsets.back());
    std::vector<uint32_t> cursor = vertexCells.offsets;
    for (uint32_t c = 0; c < cells.size(); ++c) {
        for (uint32_t v : cells[c]) {
            vertexCells.cells[cursor[v]++] = c;
        }
    }

    auto containsFace = [&](uint32_t cell, const std::array<uint32_t, 4>& faceVerts) {
        uint32_t matched = 0;
        for (uint32_t fv : faceVerts) {
            for (uint32_t cv : cells[cell]) {
                if (cv == fv) {
                    ++matched;
                    break;
                }
            }
        }
        return matched == 4;
    };

    const uint32_t workerCount = std::min<uint32_t>(
        std::max(1u, std::thread::hardware_concurrency()),
        static_cast<uint32_t>((cells.size() + 32767) / 32768));
    const std::vector<WorkRange> ranges = makeWorkRanges(static_cast<uint32_t>(cells.size()), workerCount);
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> workerPairs(ranges.size());

    auto buildPairs = [&](std::size_t rangeIndex) {
        const WorkRange& range = ranges[rangeIndex];
        std::vector<std::pair<uint32_t, uint32_t>>& pairs = workerPairs[rangeIndex];
        pairs.reserve(static_cast<std::size_t>(range.end - range.begin) * 3);

        for (uint32_t c = range.begin; c < range.end; ++c) {
            for (uint32_t f = 0; f < 6; ++f) {
                std::array<uint32_t, 4> faceVerts{};
                for (uint32_t i = 0; i < 4; ++i) {
                    faceVerts[i] = cells[c][HEX_FACES[f][i]];
                }

                uint32_t pivot = faceVerts[0];
                uint32_t pivotDegree = vertexCells.offsets[pivot + 1] - vertexCells.offsets[pivot];
                for (uint32_t i = 1; i < 4; ++i) {
                    const uint32_t v = faceVerts[i];
                    const uint32_t degree = vertexCells.offsets[v + 1] - vertexCells.offsets[v];
                    if (degree < pivotDegree) {
                        pivot = v;
                        pivotDegree = degree;
                    }
                }

                for (uint32_t offset = vertexCells.offsets[pivot];
                     offset < vertexCells.offsets[pivot + 1];
                     ++offset) {
                    const uint32_t candidate = vertexCells.cells[offset];
                    if (candidate <= c) {
                        continue;
                    }
                    if (containsFace(candidate, faceVerts)) {
                        pairs.push_back({c, candidate});
                        break;
                    }
                }
            }
        }
    };

    if (ranges.size() <= 1) {
        if (!ranges.empty()) {
            buildPairs(0);
        }
    } else {
        std::vector<std::thread> workers;
        workers.reserve(ranges.size() - 1);
        for (std::size_t i = 1; i < ranges.size(); ++i) {
            workers.emplace_back([&, i]() {
                buildPairs(i);
            });
        }
        buildPairs(0);
        for (std::thread& worker : workers) {
            worker.join();
        }
    }

    std::vector<uint32_t> degrees(cells.size(), 0);
    for (const auto& pairs : workerPairs) {
        for (const auto& pair : pairs) {
            ++degrees[pair.first];
            ++degrees[pair.second];
        }
    }

    std::vector<std::vector<uint32_t>> adjacency(cells.size());
    for (uint32_t c = 0; c < adjacency.size(); ++c) {
        adjacency[c].reserve(degrees[c]);
    }
    for (const auto& pairs : workerPairs) {
        for (const auto& pair : pairs) {
            adjacency[pair.first].push_back(pair.second);
            adjacency[pair.second].push_back(pair.first);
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
std::vector<uint32_t> refineTopologyRepairLabels(
    std::vector<uint32_t> labels,
    const std::vector<std::vector<uint32_t>>& adjacency,
    uint32_t clusterCount,
    const ClusteringParams& params,
    uint32_t* changedOut = nullptr) {
    if (labels.empty() || clusterCount <= 1) {
        if (changedOut != nullptr) {
            *changedOut = 0;
        }
        return labels;
    }

    const uint32_t iterations = std::max<uint32_t>(
        1,
        envUnsignedOrDefault(
            "PROJECTMESH_TOPOLOGY_REPAIR_ITERATIONS",
            std::max<uint32_t>(3, params.boundaryRefinementIterations)));
    const uint32_t maxMovesPerIteration =
        envUnsignedOrDefault("PROJECTMESH_TOPOLOGY_REPAIR_MAX_MOVES", 0);
    const double balanceTolerance = std::max(
        0.05,
        envDoubleOrDefault(
            "PROJECTMESH_TOPOLOGY_REPAIR_BALANCE_TOLERANCE",
            params.boundaryRefinementBalanceTolerance));
    const double cutWeight =
        envDoubleOrDefault("PROJECTMESH_TOPOLOGY_REPAIR_CUT_WEIGHT", 4.0);
    const double balanceWeight =
        envDoubleOrDefault("PROJECTMESH_TOPOLOGY_REPAIR_BALANCE_WEIGHT", 3.0);
    const double minScore =
        envDoubleOrDefault("PROJECTMESH_TOPOLOGY_REPAIR_MIN_SCORE", 1.0);
    const double targetSize =
        static_cast<double>(labels.size()) / static_cast<double>(clusterCount);
    const double minCount = std::max(1.0, targetSize * (1.0 - balanceTolerance));
    const double maxCount = targetSize * (1.0 + balanceTolerance);

    std::vector<uint32_t> counts(clusterCount, 0);
    uint32_t totalChanged = 0;

    for (uint32_t iter = 0; iter < iterations; ++iter) {
        std::fill(counts.begin(), counts.end(), 0);
        for (uint32_t label : labels) {
            if (label < clusterCount) {
                ++counts[label];
            }
        }

        uint32_t changedThisIter = 0;
        for (uint32_t cell = 0; cell < labels.size(); ++cell) {
            const uint32_t from = labels[cell];
            if (from >= clusterCount ||
                counts[from] <= 1 ||
                static_cast<double>(counts[from] - 1) < minCount) {
                continue;
            }

            uint32_t currentContact = 0;
            std::array<uint32_t, 6> candidateLabels{};
            std::array<uint32_t, 6> candidateContacts{};
            uint32_t candidateCount = 0;

            for (uint32_t nb : adjacency[cell]) {
                const uint32_t nbLabel = labels[nb];
                if (nbLabel >= clusterCount) {
                    continue;
                }
                if (nbLabel == from) {
                    ++currentContact;
                    continue;
                }

                bool found = false;
                for (uint32_t i = 0; i < candidateCount; ++i) {
                    if (candidateLabels[i] == nbLabel) {
                        ++candidateContacts[i];
                        found = true;
                        break;
                    }
                }
                if (!found && candidateCount < candidateLabels.size()) {
                    candidateLabels[candidateCount] = nbLabel;
                    candidateContacts[candidateCount] = 1;
                    ++candidateCount;
                }
            }

            if (candidateCount == 0) {
                continue;
            }

            uint32_t bestTo = from;
            double bestScore = 0.0;
            for (uint32_t i = 0; i < candidateCount; ++i) {
                const uint32_t to = candidateLabels[i];
                if (static_cast<double>(counts[to] + 1) > maxCount) {
                    continue;
                }

                const int cutGain =
                    static_cast<int>(candidateContacts[i]) - static_cast<int>(currentContact);
                const double beforeBalance =
                    std::abs(static_cast<double>(counts[from]) - targetSize) +
                    std::abs(static_cast<double>(counts[to]) - targetSize);
                const double afterBalance =
                    std::abs(static_cast<double>(counts[from] - 1) - targetSize) +
                    std::abs(static_cast<double>(counts[to] + 1) - targetSize);
                const double balanceGain = beforeBalance - afterBalance;
                if (cutGain < 0 || (cutGain == 0 && balanceGain <= 0.0)) {
                    continue;
                }

                const double score =
                    cutWeight * static_cast<double>(cutGain) +
                    balanceWeight * balanceGain;
                if (score > bestScore) {
                    bestScore = score;
                    bestTo = to;
                }
            }

            if (bestTo == from || bestScore < minScore) {
                continue;
            }

            labels[cell] = bestTo;
            --counts[from];
            ++counts[bestTo];
            ++changedThisIter;
            ++totalChanged;
            if (maxMovesPerIteration > 0 && changedThisIter >= maxMovesPerIteration) {
                break;
            }
        }

        if (changedThisIter == 0) {
            break;
        }
    }

    if (changedOut != nullptr) {
        *changedOut = totalChanged;
    }
    return labels;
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

double centroidBoundsDiagonalSquared(const std::vector<Vec3>& centroids) {
    if (centroids.empty()) {
        return 1.0;
    }

    Vec3 minCorner = centroids[0];
    Vec3 maxCorner = centroids[0];
    for (const Vec3& c : centroids) {
        minCorner = minCorner.cwiseMin(c);
        maxCorner = maxCorner.cwiseMax(c);
    }

    return std::max<double>((maxCorner - minCorner).squaredNorm(), 1.0e-12);
}

std::vector<uint32_t> makeKMeansSampleIds(std::size_t cellCount, const ClusteringParams& params) {
    const uint32_t requested = envUnsignedOrDefault(
        "PROJECTMESH_KMEANS_SAMPLE_CELLS",
        params.kmeansSampleCells);
    const uint32_t sampleCount = std::max<uint32_t>(
        1,
        std::min<uint32_t>(
            static_cast<uint32_t>(std::min<std::size_t>(
                cellCount,
                static_cast<std::size_t>(std::numeric_limits<uint32_t>::max()))),
            requested == 0 ? static_cast<uint32_t>(std::min<std::size_t>(
                cellCount,
                static_cast<std::size_t>(std::numeric_limits<uint32_t>::max()))) : requested));

    std::vector<uint32_t> sampleIds;
    sampleIds.reserve(sampleCount);
    for (uint32_t i = 0; i < sampleCount; ++i) {
        const uint64_t id = (static_cast<uint64_t>(i) * cellCount) / sampleCount;
        sampleIds.push_back(static_cast<uint32_t>(id));
    }
    return sampleIds;
}

std::vector<Vec3> initializeKMeansCenters(const std::vector<Vec3>& centroids,
                                          const std::vector<uint32_t>& sampleIds,
                                          uint32_t clusterCount) {
    std::vector<Vec3> centers;
    centers.reserve(clusterCount);
    if (centroids.empty() || sampleIds.empty() || clusterCount == 0) {
        return centers;
    }

    Vec3 mean = Vec3::Zero();
    for (uint32_t id : sampleIds) {
        mean += centroids[id];
    }
    mean /= static_cast<float>(sampleIds.size());

    uint32_t first = sampleIds[0];
    double bestDistance = std::numeric_limits<double>::max();
    for (uint32_t id : sampleIds) {
        const double d = (centroids[id] - mean).squaredNorm();
        if (d < bestDistance) {
            bestDistance = d;
            first = id;
        }
    }
    centers.push_back(centroids[first]);

    std::vector<double> nearest(sampleIds.size(), std::numeric_limits<double>::max());
    while (centers.size() < clusterCount) {
        uint32_t bestSample = sampleIds[0];
        double farthest = -1.0;
        const Vec3& latestCenter = centers.back();
        for (std::size_t i = 0; i < sampleIds.size(); ++i) {
            const double d = (centroids[sampleIds[i]] - latestCenter).squaredNorm();
            nearest[i] = std::min(nearest[i], d);
            if (nearest[i] > farthest) {
                farthest = nearest[i];
                bestSample = sampleIds[i];
            }
        }
        centers.push_back(centroids[bestSample]);
    }

    return centers;
}

std::vector<uint32_t> chooseKMeansSeedCells(const std::vector<Vec3>& centroids,
                                            const std::vector<Vec3>& centers,
                                            const std::vector<uint32_t>& sampleIds) {
    std::vector<uint32_t> seeds(centers.size(), 0);
    std::vector<uint8_t> used(centroids.size(), 0);
    for (uint32_t k = 0; k < centers.size(); ++k) {
        uint32_t bestCell = sampleIds.empty() ? 0 : sampleIds[0];
        double bestDistance = std::numeric_limits<double>::max();
        for (uint32_t cell : sampleIds) {
            if (used[cell]) {
                continue;
            }
            const double d = (centroids[cell] - centers[k]).squaredNorm();
            if (d < bestDistance) {
                bestDistance = d;
                bestCell = cell;
            }
        }

        if (bestDistance == std::numeric_limits<double>::max()) {
            for (uint32_t cell = 0; cell < centroids.size(); ++cell) {
                if (!used[cell]) {
                    bestCell = cell;
                    break;
                }
            }
        }
        seeds[k] = bestCell;
        used[bestCell] = 1;
    }
    return seeds;
}

std::vector<Vec3> runKMeansCenters(const std::vector<Vec3>& centroids,
                                   uint32_t clusterCount,
                                   const ClusteringParams& params,
                                   std::vector<uint32_t>* sampleIdsOut = nullptr) {
    const uint32_t k = std::max<uint32_t>(
        1,
        std::min<uint32_t>(clusterCount, static_cast<uint32_t>(centroids.size())));
    const std::vector<uint32_t> sampleIds = makeKMeansSampleIds(centroids.size(), params);
    if (sampleIdsOut != nullptr) {
        *sampleIdsOut = sampleIds;
    }
    std::vector<Vec3> centers = initializeKMeansCenters(centroids, sampleIds, k);
    if (centers.empty()) {
        return centers;
    }

    const uint32_t iterations = envUnsignedOrDefault(
        "PROJECTMESH_KMEANS_ITERATIONS",
        params.kmeansIterations);
    const double convergenceRelativeEpsilon = std::max(
        0.0,
        envDoubleOrDefault(
            "PROJECTMESH_KMEANS_CONVERGENCE_EPSILON",
            params.kmeansConvergenceRelativeEpsilon));
    const double convergenceDistance2 =
        centroidBoundsDiagonalSquared(centroids) *
        convergenceRelativeEpsilon *
        convergenceRelativeEpsilon;
    std::vector<uint32_t> counts(k, 0);
    std::vector<Vec3> sums(k, Vec3::Zero());
    std::vector<Vec3> previousCenters(k, Vec3::Zero());
    uint32_t executedIterations = 0;
    for (uint32_t iter = 0; iter < iterations; ++iter) {
        ++executedIterations;
        previousCenters = centers;
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(sums.begin(), sums.end(), Vec3::Zero());

        for (uint32_t cell : sampleIds) {
            uint32_t best = 0;
            double bestDistance = std::numeric_limits<double>::max();
            for (uint32_t center = 0; center < centers.size(); ++center) {
                const double d = (centroids[cell] - centers[center]).squaredNorm();
                if (d < bestDistance) {
                    bestDistance = d;
                    best = center;
                }
            }
            ++counts[best];
            sums[best] += centroids[cell];
        }

        for (uint32_t center = 0; center < centers.size(); ++center) {
            if (counts[center] > 0) {
                centers[center] = sums[center] / static_cast<float>(counts[center]);
            }
        }

        if (convergenceRelativeEpsilon > 0.0) {
            double maxMove2 = 0.0;
            for (uint32_t center = 0; center < centers.size(); ++center) {
                maxMove2 = std::max<double>(
                    maxMove2,
                    (centers[center] - previousCenters[center]).squaredNorm());
            }
            if (maxMove2 <= convergenceDistance2) {
                break;
            }
        }
    }

    if (clusteringTraceEnabled()) {
        std::cerr << "  kmeans iterations: " << executedIterations << '\n';
    }

    return centers;
}

std::vector<uint32_t> kmeansSeedCells(const std::vector<Vec3>& centroids,
                                      uint32_t clusterCount,
                                      const ClusteringParams& params) {
    std::vector<uint32_t> sampleIds;
    const std::vector<Vec3> centers = runKMeansCenters(
        centroids,
        clusterCount,
        params,
        &sampleIds);
    if (centers.empty()) {
        return {};
    }
    return chooseKMeansSeedCells(centroids, centers, sampleIds);
}

std::vector<uint32_t> basicKMeansPartitionCentroids(const std::vector<Vec3>& centroids,
                                                    uint32_t clusterCount,
                                                    const ClusteringParams& params) {
    if (centroids.empty()) {
        return {};
    }

    const uint32_t k = std::max<uint32_t>(
        1,
        std::min<uint32_t>(clusterCount, static_cast<uint32_t>(centroids.size())));
    if (k == 1) {
        return std::vector<uint32_t>(centroids.size(), 0);
    }

    const std::vector<Vec3> centers = runKMeansCenters(centroids, k, params);
    if (centers.empty()) {
        return aabbTreePartitionCentroids(centroids, k);
    }

    std::vector<uint32_t> labels(centroids.size(), 0);
    std::vector<uint32_t> counts(k, 0);
    for (uint32_t cell = 0; cell < centroids.size(); ++cell) {
        uint32_t best = 0;
        double bestDistance = std::numeric_limits<double>::max();
        for (uint32_t center = 0; center < centers.size(); ++center) {
            const double d = (centroids[cell] - centers[center]).squaredNorm();
            if (d < bestDistance) {
                bestDistance = d;
                best = center;
            }
        }
        labels[cell] = best;
        ++counts[best];
    }

    for (uint32_t label = 0; label < k; ++label) {
        if (counts[label] != 0) {
            continue;
        }

        uint32_t largest = 0;
        for (uint32_t candidate = 1; candidate < k; ++candidate) {
            if (counts[candidate] > counts[largest]) {
                largest = candidate;
            }
        }
        uint32_t farthestCell = 0;
        double farthestDistance = -1.0;
        for (uint32_t cell = 0; cell < centroids.size(); ++cell) {
            if (labels[cell] != largest || counts[largest] <= 1) {
                continue;
            }
            const double d = (centroids[cell] - centers[largest]).squaredNorm();
            if (d > farthestDistance) {
                farthestDistance = d;
                farthestCell = cell;
            }
        }
        labels[farthestCell] = label;
        --counts[largest];
        ++counts[label];
    }

    return labels;
}

FallbackSeed chooseFallbackFrontierSeed(const std::vector<uint32_t>& labels,
                                        const std::vector<uint32_t>& counts,
                                        const std::vector<Vec3>& centroids,
                                        const std::vector<Vec3>& blockCentroids) {
    FallbackSeed best;
    double bestScore = std::numeric_limits<double>::max();

    for (uint32_t cell = 0; cell < labels.size(); ++cell) {
        if (labels[cell] != std::numeric_limits<uint32_t>::max()) {
            continue;
        }
        for (uint32_t label = 0; label < counts.size(); ++label) {
            const double score =
                static_cast<double>(counts[label]) +
                (centroids[cell] - blockCentroids[label]).squaredNorm();
            if (score < bestScore) {
                bestScore = score;
                best.cell = cell;
                best.label = label;
            }
        }
    }

    return best;
}

std::vector<uint32_t> topologyAwareKMeansPartitionCentroids(
    const std::vector<Vec3>& centroids,
    const std::vector<std::vector<uint32_t>>& adjacency,
    uint32_t clusterCount,
    const ClusteringParams& params) {
    if (centroids.empty()) {
        return {};
    }

    const uint32_t k = std::max<uint32_t>(
        1,
        std::min<uint32_t>(clusterCount, static_cast<uint32_t>(centroids.size())));
    if (k == 1) {
        return std::vector<uint32_t>(centroids.size(), 0);
    }

    const uint32_t invalid = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> labels(centroids.size(), invalid);
    std::vector<uint32_t> counts(k, 0);
    std::vector<Vec3> sums(k, Vec3::Zero());
    std::vector<Vec3> blockCentroids(k, Vec3::Zero());
    std::vector<uint32_t> seeds = kmeansSeedCells(centroids, k, params);
    if (seeds.size() != k) {
        return aabbTreePartitionCentroids(centroids, k);
    }

    for (uint32_t label = 0; label < k; ++label) {
        const uint32_t cell = seeds[label];
        labels[cell] = label;
        counts[label] = 1;
        sums[label] = centroids[cell];
        blockCentroids[label] = centroids[cell];
    }

    std::vector<uint8_t> inFrontier(centroids.size(), 0);
    std::vector<uint32_t> frontier;
    frontier.reserve(std::min<std::size_t>(centroids.size(), static_cast<std::size_t>(k) * 16));
    auto addUnlabeledNeighbors = [&](uint32_t cell) {
        for (uint32_t nb : adjacency[cell]) {
            if (labels[nb] == invalid && !inFrontier[nb]) {
                inFrontier[nb] = 1;
                frontier.push_back(nb);
            }
        }
    };
    for (uint32_t seed : seeds) {
        addUnlabeledNeighbors(seed);
    }

    const double targetSize = static_cast<double>(centroids.size()) / static_cast<double>(k);
    const double invDiag2 = 1.0 / centroidBoundsDiagonalSquared(centroids);
    const double epsilon = 1.0e-6;
    const double seedWeight = envDoubleOrDefault(
        "PROJECTMESH_PARTITION_WEIGHT_SEED",
        params.partitionSeedWeight);
    const double boundaryWeight = envDoubleOrDefault(
        "PROJECTMESH_PARTITION_WEIGHT_BOUNDARY",
        params.partitionBoundaryWeight);
    const double tipWeight = envDoubleOrDefault(
        "PROJECTMESH_PARTITION_WEIGHT_TIP",
        params.partitionTipWeight);
    const double centroidWeight = envDoubleOrDefault(
        "PROJECTMESH_PARTITION_WEIGHT_CENTROID",
        params.partitionCentroidWeight);
    const double sizeWeight = envDoubleOrDefault(
        "PROJECTMESH_PARTITION_WEIGHT_SIZE",
        params.partitionSizeWeight);
    uint32_t assigned = k;
    std::vector<uint32_t> nextFrontier;
    std::vector<std::pair<uint32_t, uint32_t>> assignments;
    std::vector<uint32_t> assignmentLabels;
    std::vector<uint8_t> deferredFrontier;
    const uint32_t topologyWorkerCount = std::max<uint32_t>(
        1,
        envUnsignedOrDefault(
            "PROJECTMESH_TOPOLOGY_GROW_THREADS",
            std::thread::hardware_concurrency()));
    const uint32_t parallelFrontierThreshold =
        envUnsignedOrDefault("PROJECTMESH_TOPOLOGY_GROW_PARALLEL_FRONTIER", 32768);
    if (clusteringTraceEnabled()) {
        std::cerr << "  topology weights: seed=" << seedWeight
                  << " boundary=" << boundaryWeight
                  << " tip=" << tipWeight
                  << " centroid=" << centroidWeight
                  << " size=" << sizeWeight << '\n';
    }

    while (assigned < centroids.size()) {
        if (frontier.empty()) {
            const FallbackSeed fallback = chooseFallbackFrontierSeed(labels, counts, centroids, blockCentroids);
            if (fallback.cell == invalid) {
                break;
            }
            const uint32_t cell = fallback.cell;
            const uint32_t label = fallback.label;
            labels[cell] = label;
            ++counts[label];
            sums[label] += centroids[cell];
            blockCentroids[label] = sums[label] / static_cast<float>(counts[label]);
            ++assigned;
            addUnlabeledNeighbors(cell);
            continue;
        }

        nextFrontier.clear();
        assignments.clear();
        assignments.reserve(frontier.size());
        assignmentLabels.assign(frontier.size(), invalid);
        deferredFrontier.assign(frontier.size(), 0);

        for (uint32_t cell : frontier) {
            inFrontier[cell] = 0;
        }

        auto computeFrontierRange = [&](const WorkRange& range) {
            for (uint32_t i = range.begin; i < range.end; ++i) {
                const uint32_t cell = frontier[i];
                if (labels[cell] != invalid) {
                    continue;
                }

                std::array<uint32_t, 6> candidateLabels{};
                std::array<uint32_t, 6> candidateContacts{};
                uint32_t candidateCount = 0;
                for (uint32_t nb : adjacency[cell]) {
                    const uint32_t nbLabel = labels[nb];
                    if (nbLabel >= k) {
                        continue;
                    }
                    bool found = false;
                    for (uint32_t candidate = 0; candidate < candidateCount; ++candidate) {
                        if (candidateLabels[candidate] == nbLabel) {
                            ++candidateContacts[candidate];
                            found = true;
                            break;
                        }
                    }
                    if (!found && candidateCount < candidateLabels.size()) {
                        candidateLabels[candidateCount] = nbLabel;
                        candidateContacts[candidateCount] = 1;
                        ++candidateCount;
                    }
                }

                if (candidateCount == 0) {
                    deferredFrontier[i] = 1;
                    continue;
                }

                uint32_t bestLabel = candidateLabels[0];
                double bestEnergy = std::numeric_limits<double>::max();
                const double degree = static_cast<double>(adjacency[cell].size());
                for (uint32_t candidate = 0; candidate < candidateCount; ++candidate) {
                    const uint32_t label = candidateLabels[candidate];
                    const uint32_t contact = candidateContacts[candidate];

                    const double seedDistance =
                        (centroids[cell] - centroids[seeds[label]]).squaredNorm() * invDiag2;
                    const double boundary = degree - 2.0 * static_cast<double>(contact);
                    const double tip = 1.0 / (static_cast<double>(contact * contact) + epsilon);
                    const double centroidDistance =
                        (centroids[cell] - blockCentroids[label]).squaredNorm() * invDiag2;
                    const double overload =
                        std::max(0.0, static_cast<double>(counts[label]) / targetSize - 1.0);
                    const double sizePenalty = overload * overload;
                    const double energy =
                        seedWeight * seedDistance +
                        boundaryWeight * boundary +
                        tipWeight * tip +
                        centroidWeight * centroidDistance +
                        sizeWeight * sizePenalty;

                    if (energy < bestEnergy ||
                        (energy == bestEnergy && counts[label] < counts[bestLabel])) {
                        bestEnergy = energy;
                        bestLabel = label;
                    }
                }
                assignmentLabels[i] = bestLabel;
            }
        };

        const uint32_t frontierCount = static_cast<uint32_t>(frontier.size());
        const bool useParallel =
            frontierCount >= parallelFrontierThreshold && topologyWorkerCount > 1;
        const std::vector<WorkRange> ranges = makeWorkRanges(
            frontierCount,
            useParallel ? topologyWorkerCount : 1);
        if (ranges.size() <= 1) {
            if (!ranges.empty()) {
                computeFrontierRange(ranges[0]);
            }
        } else {
            std::vector<std::thread> workers;
            workers.reserve(ranges.size() - 1);
            for (std::size_t i = 1; i < ranges.size(); ++i) {
                workers.emplace_back([&, i]() {
                    computeFrontierRange(ranges[i]);
                });
            }
            computeFrontierRange(ranges[0]);
            for (std::thread& worker : workers) {
                worker.join();
            }
        }

        for (uint32_t i = 0; i < frontierCount; ++i) {
            const uint32_t cell = frontier[i];
            if (deferredFrontier[i]) {
                if (labels[cell] == invalid && !inFrontier[cell]) {
                    inFrontier[cell] = 1;
                    nextFrontier.push_back(cell);
                }
            } else if (assignmentLabels[i] != invalid) {
                assignments.push_back({cell, assignmentLabels[i]});
            }
        }

        if (assignments.empty()) {
            frontier.swap(nextFrontier);
            continue;
        }

        for (const auto& assignment : assignments) {
            const uint32_t cell = assignment.first;
            const uint32_t label = assignment.second;
            if (labels[cell] != invalid) {
                continue;
            }
            labels[cell] = label;
            ++counts[label];
            sums[label] += centroids[cell];
            ++assigned;
        }
        for (uint32_t label = 0; label < k; ++label) {
            if (counts[label] > 0) {
                blockCentroids[label] = sums[label] / static_cast<float>(counts[label]);
            }
        }
        for (const auto& assignment : assignments) {
            addUnlabeledNeighbors(assignment.first);
        }
        for (uint32_t cell : nextFrontier) {
            if (labels[cell] == invalid && !inFrontier[cell]) {
                inFrontier[cell] = 1;
                frontier.push_back(cell);
            }
        }
    }

    for (uint32_t cell = 0; cell < labels.size(); ++cell) {
        if (labels[cell] == invalid) {
            uint32_t bestLabel = 0;
            for (uint32_t label = 1; label < k; ++label) {
                if (counts[label] < counts[bestLabel]) {
                    bestLabel = label;
                }
            }
            labels[cell] = bestLabel;
            ++counts[bestLabel];
        }
    }

    return labels;
}

std::vector<uint32_t> partitionCentroids(const std::vector<Vec3>& centroids,
                                         const std::vector<MeshBlock::Hex>& cells,
                                         uint32_t clusterCount,
    const ClusteringParams& params,
    std::vector<std::vector<uint32_t>>& adjacency) {
    const BlockPartitionMethod method = effectivePartitionMethod(params);
    if (method == BlockPartitionMethod::Aabb) {
        return aabbTreePartitionCentroids(centroids, clusterCount);
    }
    if (method == BlockPartitionMethod::BasicKMeans) {
        return basicKMeansPartitionCentroids(centroids, clusterCount, params);
    }
    if (method == BlockPartitionMethod::TopologyRepair) {
        const auto kmeansBegin = std::chrono::steady_clock::now();
        std::vector<uint32_t> labels =
            basicKMeansPartitionCentroids(centroids, clusterCount, params);
        const std::vector<uint32_t> kmeansLabels = labels;
        const auto kmeansEnd = std::chrono::steady_clock::now();

        const auto adjacencyBegin = std::chrono::steady_clock::now();
        if (adjacency.empty()) {
            adjacency = buildCellFaceAdjacency(cells);
        }
        const auto adjacencyEnd = std::chrono::steady_clock::now();

        const auto connectedBegin = std::chrono::steady_clock::now();
        labels = enforceConnectedLabels(std::move(labels), adjacency, clusterCount);
        const uint32_t connectedChanged = countChangedLabels(kmeansLabels, labels);
        const double repairedCv = labelCountCoefficientOfVariation(labels, clusterCount);
        const auto connectedEnd = std::chrono::steady_clock::now();

        const auto refineBegin = std::chrono::steady_clock::now();
        const std::vector<uint32_t> connectedLabels = labels;
        uint32_t repairRefinementMoves = 0;
        labels = refineTopologyRepairLabels(
            std::move(labels),
            adjacency,
            clusterCount,
            params,
            &repairRefinementMoves);
        const uint32_t refinementChanged = countChangedLabels(connectedLabels, labels);
        const auto refineEnd = std::chrono::steady_clock::now();

        const auto connected2Begin = std::chrono::steady_clock::now();
        const std::vector<uint32_t> refinedLabels = labels;
        labels = enforceConnectedLabels(std::move(labels), adjacency, clusterCount);
        const uint32_t connected2Changed = countChangedLabels(refinedLabels, labels);
        const auto connected2End = std::chrono::steady_clock::now();

        if (clusteringTraceEnabled()) {
            std::cerr << "  topology repair kmeans:    " << elapsedMs(kmeansBegin, kmeansEnd) << " ms\n";
            std::cerr << "  topology repair adjacency: " << elapsedMs(adjacencyBegin, adjacencyEnd) << " ms\n";
            std::cerr << "  topology repair connected: " << elapsedMs(connectedBegin, connectedEnd) << " ms\n";
            std::cerr << "  topology repair refinement: " << elapsedMs(refineBegin, refineEnd) << " ms\n";
            std::cerr << "  topology repair connected2: " << elapsedMs(connected2Begin, connected2End) << " ms\n";
            std::cerr << "  topology repair connected changed: " << connectedChanged << '\n';
            std::cerr << "  topology repair refinement moves: " << repairRefinementMoves << '\n';
            std::cerr << "  topology repair refinement changed: " << refinementChanged << '\n';
            std::cerr << "  topology repair connected2 changed: " << connected2Changed << '\n';
            std::cerr << "  topology repair total changed: " << countChangedLabels(kmeansLabels, labels) << '\n';
            std::cerr << "  topology repair cv: " << repairedCv << '\n';
        }
        return labels;
    }

    const auto adjacencyBegin = std::chrono::steady_clock::now();
    if (adjacency.empty()) {
        adjacency = buildCellFaceAdjacency(cells);
    }
    const auto adjacencyEnd = std::chrono::steady_clock::now();
    const auto growBegin = std::chrono::steady_clock::now();
    std::vector<uint32_t> labels =
        topologyAwareKMeansPartitionCentroids(centroids, adjacency, clusterCount, params);
    const auto growEnd = std::chrono::steady_clock::now();

    if (clusteringTraceEnabled()) {
        std::cerr << "  topology adjacency: " << elapsedMs(adjacencyBegin, adjacencyEnd) << " ms\n";
        std::cerr << "  topology grow:      " << elapsedMs(growBegin, growEnd) << " ms\n";
    }
    return labels;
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
std::vector<uint32_t> topologyAwarePartitionHexes(
    const std::vector<Vec3>& verts,
    const std::vector<MeshBlock::Hex>& cells,
    const ClusteringParams& params) {
    if (cells.empty()) return {};
    const uint32_t count = effectiveClusterCountImpl(cells.size(), params);
    if (count == 1) return std::vector<uint32_t>(cells.size(), 0);
    const auto centroids = computeCellCentroids(verts, cells);
    const auto adjacency = buildCellFaceAdjacency(cells);
    return topologyAwareKMeansPartitionCentroids(centroids, adjacency, count, params);
}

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
    std::vector<uint32_t> labels = aabbTreePartitionCentroids(centroids, clusterCount);
    const std::vector<std::vector<uint32_t>> adjacency = buildCellFaceAdjacency(cells);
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

    const auto partitionBegin = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> adjacency;
    std::vector<uint32_t> labels = partitionCentroids(
        centroids,
        cells,
        activeClusterCount,
        params,
        adjacency);
    const auto partitionEnd = std::chrono::steady_clock::now();

    const auto adjacencyBegin = std::chrono::steady_clock::now();
    if (adjacency.empty() && (params.enforceConnected || params.enableBoundaryRefinement)) {
        adjacency = buildCellFaceAdjacency(cells);
    }
    const auto adjacencyEnd = std::chrono::steady_clock::now();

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

    const auto partitionBegin = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> adjacency;
    std::vector<uint32_t> labels = partitionCentroids(
        centroids,
        cells,
        activeClusterCount,
        params,
        adjacency);
    const auto partitionEnd = std::chrono::steady_clock::now();
    result.timing.aabbClusteringMs = elapsedMs(partitionBegin, partitionEnd);

    const auto adjacencyBegin = std::chrono::steady_clock::now();
    if (adjacency.empty() && (params.enforceConnected || params.enableBoundaryRefinement)) {
        adjacency = buildCellFaceAdjacency(cells);
    }
    const auto adjacencyEnd = std::chrono::steady_clock::now();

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

    const auto partitionBegin = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> adjacency;
    std::vector<uint32_t> labels = partitionCentroids(
        centroids,
        cells,
        activeClusterCount,
        params,
        adjacency);
    const auto partitionEnd = std::chrono::steady_clock::now();
    timing.aabbClusteringMs = elapsedMs(partitionBegin, partitionEnd);

    const auto adjacencyBegin = std::chrono::steady_clock::now();
    if (adjacency.empty() && (params.enforceConnected || params.enableBoundaryRefinement)) {
        adjacency = buildCellFaceAdjacency(cells);
    }
    const auto adjacencyEnd = std::chrono::steady_clock::now();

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
