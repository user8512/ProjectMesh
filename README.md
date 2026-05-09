# ProjectMeshTCSR

这是一个面向六面体体网格的轻量 C++ 原型项目，用于从 `.mesh` 文件读取网格，构建 TCSR/TCSC 拓扑关系，并按 AABB tree 空间分割生成带 ribbon 的 `MeshBlock`。

当前版本已经移除了早期的 K-Means/区域生长聚类逻辑，只保留当前使用的 **AABB tree 分割 + 单连通修复**。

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
- 记录表面标记：
  - `vertOnSurf`
  - `edgeOnSurf`
  - `faceOnSurf`
- 使用 hex 体心构建 AABB tree 分割：
  - 每个节点计算体心 AABB。
  - 沿最长轴切分。
  - 按目标叶子数量做中位数划分。
- 对分割 label 做共享面意义下的单连通修复：
  - 每个 label 保留最大连通分量。
  - detached 小分量并入接触最多的相邻 label。
- 为每个分块构建独立 `MeshBlock`：
  - core cells：当前块拥有的体单元。
  - ribbon cells：core cells 的所有顶点 incident 到的额外体单元。
- 输出每个分块的 `.mesh` 和 core/ribbon 标签文件。
- 提供 PyVista 可视化脚本查看 block 和全局分块结果。

## 目录结构

```text
include/
  MeshBlock.h       # 单个块的数据结构：几何、TCSR/TCSC、IO、统计信息
  Mesh.h            # 完整 Mesh 容器，维护 sourceBlock 和分块 MeshBlock
  clustering.h      # AABB tree 分块参数与接口

src/
  MeshBlock.cpp     # .mesh IO 与 TCSR/TCSC 构建实现
  Mesh.cpp          # Mesh 容器与分块输出
  clustering.cpp    # AABB 分割、单连通修复、labels -> MeshBlock

test/
  visualize_blocks.py  # PyVista 可视化脚本
  run_mesh_test.py     # 命令行测试辅助脚本

input/
  bunny_hex.mesh
  uu.mesh

output/
  output.mesh
  blocks/

test.cpp
CMakeLists.txt
```

## 依赖

### C++

- CMake >= 3.16
- C++17 编译器
- Eigen

当前 CMake 使用项目内 Eigen：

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

需要安装：

```powershell
pip install pyvista numpy
```

## 构建

在项目根目录执行：

```powershell
cmake -S . -B build
cmake --build build --config Release
```

MinGW/CMake Makefiles 下通常运行：

```powershell
.\build\meshblock_test.exe
```

Visual Studio 多配置生成器下通常运行：

```powershell
.\build\Release\meshblock_test.exe
```

## 运行测试

命令格式：

```powershell
.\build\meshblock_test.exe <input.mesh> <output.mesh> <output_blocks_dir> <cluster_count> [enable_refine]
```

示例：

```powershell
.\build\meshblock_test.exe input\uu.mesh output\output.mesh output\blocks 8
```

其中 `enable_refine` 是可选参数：

- `1`：开启边界 refinement。
- `0`：关闭边界 refinement。
- 不传：使用 `ClusteringParams` 默认值，当前默认开启。

程序会分阶段计时：

```text
Timing
  read mesh:        ...
  clustering:       ...
  build TCSR/TCSC:  ...
```

其中：

- `read mesh`：只读取点坐标和 hex 体单元。
- `clustering`：执行 AABB tree 分割和单连通修复。
- `build TCSR/TCSC`：构建完整 source block 和所有分块 MeshBlock 的拓扑结构。

## 输出说明

### 全局输出

```text
output/output.mesh
```

这是读入网格重新写出的完整 `.mesh`，用于验证基础 IO。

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

字段含义：

- `local_cell_id`：cell 在当前 `MeshBlock` 内部的局部编号。
- `global_cell_id`：cell 在原始全局网格中的编号。
- `label = 1`：core cell。
- `label = 0`：ribbon cell。

## 可视化

交互查看所有 block，并在最后查看全局分块：

```powershell
python test\visualize_blocks.py --blocks-dir output\blocks
```

单个 block 视图中：

- 蓝色：core cell。
- 橙色：ribbon cell。

全局视图中：

- 不显示 ribbon。
- 不同 block 使用不同颜色。
- 右侧 scalar bar 显示颜色与 block id 的对应关系。

默认不显示线框，避免大模型线框过密导致画面变黑。需要显示线框时：

```powershell
python test\visualize_blocks.py --blocks-dir output\blocks --show-edges
```

只查看某个 block：

```powershell
python test\visualize_blocks.py --blocks-dir output\blocks --block 0
```

只查看某个 block 且不弹出全局窗口：

```powershell
python test\visualize_blocks.py --blocks-dir output\blocks --block 0 --no-global
```

保存截图：

```powershell
python test\visualize_blocks.py --blocks-dir output\blocks --save output\partition_views
```

## 核心数据结构

### MeshBlock

`MeshBlock` 是当前核心结构，维护一个局部块中的几何、拓扑和全局映射。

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

- `localCellId < coreCellCount` 表示 core cell。
- `localCellId >= coreCellCount` 表示 ribbon cell。
- `faceEdges/cellFaces/vertEdges/edgeFaces/faceCells` 中的 `int32_t` 使用正负号编码方向。

### Mesh

`Mesh` 负责维护：

- 一个完整网格 `sourceBlock`。
- 多个分块后的 `MeshBlock`。

主要接口：

```cpp
void loadMeshFile(const std::string& meshFileName,
                  const ClusteringParams& params = {});

void saveBlocks(const std::string& outputDirectory,
                const std::string& prefix = "block") const;
```

### ClusteringParams

当前分块参数位于：

```text
include/clustering.h
```

当前只保留块数量：

```cpp
struct ClusteringParams {
    uint32_t clusterCount = 4;
    bool enableBoundaryRefinement = true;
    uint32_t boundaryRefinementIterations = 2;
    double boundaryRefinementBalanceTolerance = 0.45;
};
```

`enableBoundaryRefinement` 控制 AABB 初始分割之后是否执行边界平滑。该步骤会尝试移动共享面边界上的少量 cell，以降低局部切边和 ribbon 冗余，同时保持 donor block 连通。它会增加一定聚类时间，必要时可以关闭。

## 当前假设与限制

- 只处理六面体网格。
- `.mesh` reader 只解析：
  - `Vertices`
  - `Hexahedra`
  - `End`
- 默认输入 hex 顶点顺序与当前内部约定一致。
- AABB tree 是空间分割，不直接优化拓扑边界长度。
- 单连通修复优先保证每个 block 的 core cells 共享面连通，因此可能破坏严格大小均衡。
- ribbon 规则是：core cells 的所有顶点 incident 到的体单元都会加入当前 block。
- PyVista 对体网格显示的是可见表面，不是完整体渲染。

## 后续建议

- 增加更严格的 hex orientation/Jacobian 检查。
- 将 face adjacency 从 `unordered_map` 改为排序数组以提升大模型稳定性和内存效率。
- 对单连通修复后过大/过小的块增加保守的二次平衡。
- 增加 vertex/edge/face 级 owning 信息，便于后续 GPU 分块计算。
- 后续 CUDA 版本可以直接使用 `MeshBlock` 的连续数组上传 GPU。
