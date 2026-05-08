# ProjectMeshTCSR

一个面向六面体体网格的轻量 C++ 原型项目，用于从 `.mesh` 文件读取网格，构建 TCSR/TCSC 拓扑关系，并按体单元聚类生成带 ribbon 的 `MeshBlock` 分块结果。

当前实现重点是替代较重的通用网格库依赖，直接维护后续 GPU/并行处理需要的连续数组结构。

## 功能概览

- 读取 MEDIT 风格 `.mesh` 文件中的 `Vertices` 和 `Hexahedra`。
- 构建六面体体网格的 TCSR top-down 关系：
  - `edge -> vertex`
  - `face -> edge`
  - `cell -> face`
- 构建对应 TCSC bottom-up 关系：
  - `vertex -> edge`
  - `edge -> face`
  - `face -> cell`
- 记录边界标记：
  - `vertOnSurf`
  - `edgeOnSurf`
  - `faceOnSurf`
- 基于 hex 体心做 K-Means seed 初始化，并在 cell 共享面邻接图上执行带拓扑约束的区域生长聚类。
- 为每个 cluster 构建独立 `MeshBlock`：
  - core cells：当前块拥有的体单元。
  - ribbon cells：core cells 的所有顶点 incident 到的额外体单元。
- 输出每个分块的 `.mesh` 和 cell 标签文件。
- 使用 PyVista 可视化：
  - 单独查看每个 block 的 core/ribbon。
  - 查看整个网格的分块结果，不显示 ribbon。

## 目录结构

```text
include/
  MeshBlock.h       # 单个块的数据结构：TCSR/TCSC、IO、标签输出
  Mesh.h            # 整体 Mesh 容器，维护多个 MeshBlock
  clustering.h      # K-Means 和分块参数

src/
  MeshBlock.cpp
  Mesh.cpp
  clustering.cpp

test/
  visualize_blocks.py  # PyVista 可视化脚本

input/
  bunny_hex.mesh       # 示例输入

output/
  output.mesh          # 示例输出
  blocks/              # 分块输出

test.cpp               # C++ 测试入口
CMakeLists.txt
```

## 依赖

### C++

- CMake >= 3.16
- C++17 编译器
- Eigen

当前 CMake 使用项目内路径：

```text
external/eigen-5.0.0
```

### Python 可视化

当前测试环境：

```text
D:\Coding\anaconda3\python.exe
Python 3.9.0
PyVista 0.46.3
```

需要 Python 包：

```powershell
pip install pyvista numpy
```

如果使用 Anaconda，建议在对应环境里安装。

## 构建

在项目根目录执行：

```powershell
cmake -S . -B build
cmake --build build --config Release
```

根据生成器不同，可执行文件位置可能不同。当前 MinGW/CMake Makefiles 下通常是：

```powershell
.\build\meshblock_test.exe
```

Visual Studio 多配置生成器下通常是：

```powershell
.\build\Release\meshblock_test.exe
```

## 运行测试

读取示例网格，构建 TCSR/TCSC，进行分块，并输出结果：

```powershell
.\build\meshblock_test.exe input\bunny_hex.mesh output\output.mesh output\blocks
```

输出示例：

```text
Mesh summary
  source vertices: 88607
  source cells:    81637
  blocks:          4
  total core cells:   81637
  total ribbon cells: 7871
  total block cells:  89508

block 0: core=27941, ribbon=2265, validation=PASS
block 1: core=20659, ribbon=2576, validation=PASS
block 2: core=13375, ribbon=757,  validation=PASS
block 3: core=19662, ribbon=2273, validation=PASS
validation: PASS
```

## 输出说明

### 全局输出

```text
output/output.mesh
```

这是从读入网格写出的全局 `.mesh`，用于验证基础 IO。

### 分块输出

```text
output/blocks/block_000.mesh
output/blocks/block_000_labels.txt
output/blocks/block_001.mesh
output/blocks/block_001_labels.txt
...
```

每个 `block_XXX.mesh` 包含：

- 当前 block 的 core cells。
- 当前 block 的 ribbon cells。

每个 `block_XXX_labels.txt` 格式：

```text
# local_cell_id global_cell_id label
# label: 1=core, 0=ribbon
0 1 1
1 3 1
...
```

其中：

- `local_cell_id`：该 cell 在当前 MeshBlock 内部的局部编号。
- `global_cell_id`：该 cell 在原始全局网格中的编号。
- `label = 1`：core cell。
- `label = 0`：ribbon cell。

## 可视化

### 交互查看

逐个弹出每个 block 的交互窗口，随后弹出全局分块视图：

```powershell
python test\visualize_blocks.py --blocks-dir output\blocks
```

在单个 block 视图中：

- 蓝色：core cell
- 橙色：ribbon cell

在全局视图中：

- 不显示 ribbon。
- 不同 block 使用不同颜色。
- 右侧 scalar bar 显示颜色与 block id 的对应关系。

默认不显示线框，避免大模型线框过密导致画面变黑。

如需显示线框：

```powershell
python test\visualize_blocks.py --blocks-dir output\blocks --show-edges
```

只查看某个 block：

```powershell
python test\visualize_blocks.py --blocks-dir output\blocks --block 0
```

只查看某个 block，且不弹出全局分块窗口：

```powershell
python test\visualize_blocks.py --blocks-dir output\blocks --block 0 --no-global
```

### 保存截图

保存所有 block 和全局分块图：

```powershell
python test\visualize_blocks.py --blocks-dir output\blocks --save output\partition_views
```

输出：

```text
output/partition_views/block_000.png
output/partition_views/block_001.png
...
output/partition_views/global_partition.png
```

保存单个 block：

```powershell
python test\visualize_blocks.py --blocks-dir output\blocks --block 0 --save output\block_000.png
```

## 关键数据结构

### MeshBlock

`MeshBlock` 是当前核心结构。它维护一个局部块内的几何、拓扑和映射关系。

主要字段：

```cpp
std::vector<Vec3> vertsPos;
std::vector<Hex>  cellVerts;

std::vector<EdgeVerts> edgeVerts;
std::vector<int32_t>   faceEdges;
std::vector<int32_t>   cellFaces;

std::vector<int32_t> vertEdges;
std::vector<int32_t> edgeFaces;
std::vector<int32_t> faceCells;

std::vector<uint32_t> globalVertIds;
std::vector<uint32_t> globalCellIds;

uint32_t coreCellCount;
```

约定：

- cell 按 core 在前、ribbon 在后排列。
- `localCellId < coreCellCount` 表示 core cell。
- `localCellId >= coreCellCount` 表示 ribbon cell。

### Mesh

`Mesh` 负责维护：

- 一个全局 `sourceBlock`。
- 多个分块后的 `MeshBlock`。

主要接口：

```cpp
void loadMeshFile(const std::string& meshFileName,
                  const ClusteringParams& params = {});

void saveBlocks(const std::string& outputDirectory,
                const std::string& prefix = "block") const;
```

## 分块参数

分块参数位于：

```text
include/clustering.h
```

当前默认值：

```cpp
inline constexpr uint32_t CLUSTERING_DEFAULT_CLUSTER_COUNT = 4;
inline constexpr uint32_t CLUSTERING_DEFAULT_MAX_ITERATIONS = 25;

// ClusteringParams 默认权重：
alpha  = 1.0; // seed distance
beta   = 6.0; // boundary consistency
gamma  = 4.0; // tip penalty
eta    = 1.3; // dynamic centroid distance
lambda = 6.0; // size balance
mu     = 0.0; // bounding-box growth
```

后续可以直接修改默认值，或在代码中构造 `ClusteringParams`：

```cpp
meshblock::ClusteringParams params;
params.clusterCount = 8;
params.maxIterations = 30;
params.lambda = 10.0;
```

## 当前假设与限制

- 当前只处理六面体网格。
- `.mesh` 文件只解析：
  - `Vertices`
  - `Hexahedra`
  - `End`
- 默认输入 hex 顶点顺序与当前内部约定一致。
- 当前分块算法使用 K-Means 选择 seed，再进行拓扑约束区域生长；由于 cell 只从已有块的邻接 frontier 加入，正常连通网格上每个 cluster 会保持共享面意义下的连通性。
- ribbon 规则是：core cells 的所有顶点 incident 到的体单元都会加入当前 block。
- 可视化中 PyVista 对体网格显示的是可见表面，不是完整体渲染。

## 后续建议

- 增加更严格的 hex orientation/Jacobian 检查。
- 支持更稳健的未知 `.mesh` section 跳过逻辑。
- 增加连通性约束或基于图的分块算法。
- 增加 block owning 信息到 vertex/edge/face 级别。
- 后续 CUDA 版本可直接使用 `MeshBlock` 的连续数组上传 GPU。
