# ProjectMesh

ProjectMesh 是一个面向六面体体网格的 C++/CUDA 原型项目。当前主流程是：

1. 读取 MEDIT `.mesh` 文件中的 `Vertices` 和 `Hexahedra`。
2. 以完整网格的“点坐标 + 六面体顶点索引”作为主表示。
3. 执行 Catmull-Clark 体细分时，按需要临时构建 `MeshBlock` 的 TCSR/TCSC 拓扑。
4. 小/中等网格走单 block fast path；超大网格走 AABB 聚类分块并在 block 上流水化细分。
5. 合并得到新的“点坐标 + 六面体顶点索引”网格，可输出为 `.mesh`。

## 当前能力

- 支持 MEDIT 风格 `.mesh` 文件读写。
- 支持六面体体网格的 Catmull-Clark 体细分。
- 支持纯 CPU 路径，便于没有 CUDA 环境的用户使用。
- 支持 CUDA 路径，加速体心计算、局部 TCSR/TCSC 构建和 MeshBlock 上的 CC 细分核。
- 支持自动执行策略：
  - `cells <= 2,000,000`：默认不分块，直接走 single-block fast path，跳过跨 block 的 global id 合并。
  - `cells > 2,000,000`：默认按每块约 `200,000` 个体单元分块，避免单个超大 TCSR/TCSC 构建失控。
- 支持显式指定分块数，用于消融实验或应用侧控制。

## 目录结构

```text
include/
  configure.h                    # 默认参数和 CUDA 开关说明
  Mesh.h                         # 全局 Mesh 容器，主表示为点 + hex
  MeshBlock.h                    # 局部块、TCSR/TCSC 拓扑和 .mesh 输出
  MeshBlockSubdivision.h         # CPU/GPU CC 体细分接口
  clustering.h                   # AABB 聚类和 RawMeshBlock 接口
  *Cuda.cuh                      # CUDA 声明，仅在 PROJECTMESH_ENABLE_CUDA=ON 时使用

src/
  Mesh.cpp                       # 顶层读写、自动策略、分块细分和合并
  MeshBlock.cpp                  # MeshBlock/TCSR/TCSC 构建
  MeshBlockSubdivision.cpp       # CPU CC 体细分和 GPU fallback 包装
  clustering.cpp                 # AABB 聚类、ribbon 构建、单 block raw block 快速构建
  *Cuda.cu                       # CUDA 加速实现

test.cpp                         # 命令行测试程序
test/run_full_pipeline.py        # 构建、运行、记录输出的测试脚本
input/                           # 示例网格
output/                          # 测试输出
```

## 构建

CPU 版本：

```powershell
cmake -S . -B build_cpu -DPROJECTMESH_ENABLE_CUDA=OFF
cmake --build build_cpu --config Release
```

CUDA 版本：

```powershell
cmake -S . -B build_cuda -G "Visual Studio 16 2019" -A x64 -T cuda="D:\CUDA" `
  -DPROJECTMESH_ENABLE_CUDA=ON `
  -DCUDAToolkit_ROOT="D:\CUDA" `
  -DCMAKE_CUDA_ARCHITECTURES=86

cmake --build build_cuda --config Release
```

如果使用其他 CUDA 安装路径或 GPU 架构，请相应修改 `CUDAToolkit_ROOT`、`-T cuda=...` 和 `CMAKE_CUDA_ARCHITECTURES`。

## 命令行测试

推荐使用脚本：

```powershell
python test\run_full_pipeline.py input\rockerarm_subdiv_2.mesh --no-subdiv-output
```

脚本默认行为：

- 默认构建/运行 CUDA 版本。
- 默认执行 CC 体细分并输出计时。
- 默认不写细分后网格，除非传入 `--write-subdiv`。
- 默认使用 `clusters=auto`、`target-cells-per-block=200000`、`single-block-max-cells=2000000`。

常用参数：

```powershell
python test\run_full_pipeline.py input\cow.mesh --device cpu
python test\run_full_pipeline.py input\rockerarm_subdiv_2.mesh -k 1 --no-subdiv-output
python test\run_full_pipeline.py input\rockerarm_subdiv_2.mesh --single-block-max-cells 0 --no-subdiv-output
python test\run_full_pipeline.py input\cow.mesh --write-subdiv
```

输出位置：

```text
output/<input_stem>/source.mesh
output/<input_stem>/after_subdiv.mesh
output/<input_stem>/timing_detail.txt
output/<input_stem>/summary.json
```

终端只打印核心信息：

- 输入网格点数和体单元数。
- 细分后网格点数和体单元数。
- `read mesh`、`clustering`、`subdivide mesh` 三段总时间。

详细计时在 `timing_detail.txt` 中，包括 block 构建、GPU upload/download、点计算、child topology、global ids、merge 等。

## C++ 应用侧用法

最短路径：

```cpp
#include "Mesh.h"

int main() {
    meshblock::Mesh mesh("input/cow.mesh");
    meshblock::Mesh subdivided = mesh.catmullClarkSubdivideGpu();
    subdivided.saveMeshFile("output/cow_after_subdiv.mesh");
}
```

没有 CUDA 环境时：

```cpp
meshblock::Mesh subdivided = mesh.catmullClarkSubdivideCpu();
```

如果需要自定义策略：

```cpp
meshblock::ClusteringParams params;
params.clusterCount = 0;                    // auto
params.targetCellsPerCluster = 200000;      // 大网格分块目标大小
params.singleBlockFastPathMaxCells = 2000000;

meshblock::Mesh mesh("input/rockerarm_subdiv_2.mesh", params);
meshblock::Mesh subdivided = mesh.catmullClarkSubdivideGpu();
```

显式指定 `clusterCount > 0` 时会尊重该块数，不再由 `singleBlockFastPathMaxCells` 自动决定。

## 核心数据结构

### Mesh

`Mesh` 是全局容器，只维护：

```cpp
std::vector<Vec3> verts;
std::vector<MeshBlock::Hex> hexes;
```

这使它适合传给前端做体网格展示、编辑和输出。`Mesh` 不长期保存 `MeshBlock`。

### RawMeshBlock

`RawMeshBlock` 是计算阶段的中间量，保存一个局部块的：

- 局部点坐标。
- 局部六面体顶点索引。
- 局部体心。
- 局部到全局点/体单元 id 映射。
- `coreCellCount`，用于区分 core 和 ribbon cell。

### MeshBlock

`MeshBlock` 在算法真正需要局部拓扑时构建，内部保存：

- TCSR top-down：`edge -> vertex`、`face -> edge`、`cell -> face`。
- TCSC bottom-up：`vertex -> edge`、`edge -> face`、`face -> cell`。
- 表面标记：`vertOnSurf`、`edgeOnSurf`、`faceOnSurf`。
- `globalVertIds`、`globalCellIds`，用于多 block 合并。

## CUDA 使用位置

启用 `PROJECTMESH_ENABLE_CUDA=ON` 后，当前 CUDA 路径包括：

- 大网格体心计算。
- 超过阈值的 MeshBlock TCSR/TCSC 连接关系构建。
- MeshBlock 上的 CC 体细分点计算和 child hex 拓扑生成。

未启用 CUDA 时，这些步骤全部回退到 CPU 实现。

## 运行时调参

可用环境变量：

- `PROJECTMESH_SINGLE_BLOCK_MAX_CELLS`：覆盖 auto 模式的单 block 阈值。
- `PROJECTMESH_DISABLE_SINGLE_BLOCK_FAST_PATH=1`：禁用单 block fast path，用于消融实验。
- `PROJECTMESH_SUBDIV_PIPELINE_DEPTH`：覆盖 GPU 多 block 流水线深度；默认小规模 8，大规模 4。
- `PROJECTMESH_TRACE_CLUSTERING=1`：打印聚类阶段细分计时。

## 当前限制

- 只支持六面体体单元。
- `.mesh` reader 只解析 `Vertices`、`Hexahedra`、`End` 以及基础头字段。
- 当前输出仍为文本 `.mesh`，超大细分结果写盘会很慢；交互应用中建议优先直接使用内存中的点 + hex。
- 多 block 合并仍有较重的 global edge/face/cell id 映射成本，这是后续优化重点。

## 推荐后续优化

- 将多 block 的 global edge/face slot id 生成进一步并行化或 GPU 化。
- 对超大网格增加二进制缓存，避免重复文本解析和写出。
- 根据目标机器显存和 CPU 内存，把 `singleBlockFastPathMaxCells` 做成应用侧配置。
