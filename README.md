# ProjectMesh

ProjectMesh 是一个面向六面体体网格的 C++/CUDA 原型项目。当前代码的主表示是完整网格的“点坐标 + 六面体顶点索引”；`MeshBlock`、TCSR/TCSC 和分块结构只在细分等计算阶段临时构建。

当前主流程：

1. 读取 MEDIT `.mesh` 文件中的 `Vertices` 和 `Hexahedra`。
2. 在 `Mesh` 中保存全局 `verts + hexes`。
3. 执行 Catmull-Clark 体细分时，根据当前级别的 cell 数自动决定单块或多块。
4. 单块 fast path 直接在一个 `MeshBlock` 上细分，跳过 global id 合并。
5. 多块路径先做 AABB centroid 分块，给每个 core block 添加 1-ring vertex ribbon，再逐块构建 TCSR/TCSC、细分和合并。
6. 输出新的全局 `verts + hexes`，可选写回 `.mesh`。

## 当前能力

- 支持 MEDIT 风格 `.mesh` 读写。
- 支持六面体体网格 Catmull-Clark 体细分。
- 支持 CPU 路径；未启用 CUDA 时，GPU API 会自动回退到 CPU 实现。
- 支持 CUDA 路径，加速体心计算、局部 TCSR/TCSC 构建、单个 `MeshBlock` 上的细分点计算和 child hex 生成。
- 支持 OpenGL/ImGui Mesh Workbench：导入 `.mesh`、导出当前网格、对当前网格执行一次细分，并在 GUI 中刷新显示。
- 支持轻量 Workbench 文档状态层：维护当前网格、文件路径、细分级别和一次操作前快照，用于 Import、Subdiv 以及后续编辑操作的单步回退。
- 支持自动执行策略：
  - `clusterCount > 0`：显式使用指定块数。
  - `clusterCount == 0` 且 `cells <= singleBlockFastPathMaxCells`：单块 fast path，默认阈值 `2,000,000`。
  - `clusterCount == 0` 且超过阈值：按 `targetCellsPerCluster` 自动分块，默认每块约 `200,000` 个 core cells。
- 支持多级细分。每一级都会对该级输入网格重新应用上述策略，所以早期级别可能单块，后期级别可能触发 clustering 和多块细分。

## 目录结构

```text
modules/
  Core/include/
    configure.h                  # 默认参数
    Mesh.h                       # 全局 Mesh 容器，主表示为点 + hex
    MeshBlock.h                  # 局部块、TCSR/TCSC 拓扑和 .mesh 输出
  Core/src/
    Mesh.cpp                     # 顶层读写、自动策略、多块细分和合并
    MeshBlock.cpp                # MeshBlock/TCSR/TCSC 构建
  Clustering/include/
    clustering.h                 # AABB 聚类和 RawMeshBlock 接口
  Clustering/src/
    clustering.cpp               # AABB 分块、ribbon 构建、RawMeshBlock 构建
  CCSubdiv/include/
    MeshBlockSubdivision.h       # CPU/GPU CC 体细分接口
    *Cuda.cuh                    # CUDA 声明
  CCSubdiv/src/
    MeshBlockSubdivision.cpp     # CPU CC 体细分和 GPU fallback 包装
    *Cuda.cu                     # CUDA 加速实现
  Workbench/include/
    MeshDocument.h               # 当前 Mesh 文档状态和单步 undo
  Workbench/src/
    MeshDocument.cpp             # MeshDocument 状态替换和回退实现
  Viewer/include/
    ViewerRender.h               # viewer render mesh and clipping API
  Viewer/src/
    ViewerApp.cpp                # executable entrypoint, window, ImGui, camera, and draw loop
    ViewerRender.cpp             # render extraction, CPU/GPU clipping, OpenGL buffers

test.cpp                         # 命令行测试程序
test/run_full_pipeline.py        # 单次细分测试脚本
test/run_multilevel_subdivision.py # 多级连续细分测试脚本
input/                           # 示例网格
output/                          # 测试输出
```

## 外部依赖

`external/` 中的第三方库按无版本号目录保存，当前对应版本如下：

- `external/eigen`：Eigen 5.0.0。
- `external/glfw`：GLFW 3.4。
- `external/glad`：GLAD 1，OpenGL 4.5 Core Profile loader。
- `external/imgui`：Dear ImGui v1.91.9b。
- `external/glm`：GLM 1.0。

## 构建

CPU 版本：

```powershell
cmake -S . -B build_cpu -DPROJECTMESH_ENABLE_CUDA=OFF
cmake --build build_cpu --config Release
```

默认会构建 OpenGL viewer；如只需要命令行测试程序，可以关闭：

```powershell
cmake -S . -B build_cpu -DPROJECTMESH_ENABLE_CUDA=OFF -DPROJECTMESH_BUILD_VIEWER=OFF
```

CUDA 版本：

```powershell
cmake -S . -B build_cuda -DPROJECTMESH_ENABLE_CUDA=ON -DCUDAToolkit_ROOT=D:/CUDA -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build_cuda --config Release
```

Visual Studio + CUDA toolkit 环境下也可以显式指定 toolset：

```powershell
cmake -S . -B build_cuda -G "Visual Studio 16 2019" -A x64 -T cuda="D:\CUDA" `
  -DPROJECTMESH_ENABLE_CUDA=ON `
  -DCUDAToolkit_ROOT="D:\CUDA" `
  -DCMAKE_CUDA_ARCHITECTURES=86
```

## OpenGL Viewer / Mesh Workbench

Viewer code is split into `ViewerApp` for the window/UI/draw loop and
`ViewerRender` for render extraction, CPU clipping fallback, OpenGL buffers,
and the GPU compute clipping path.

`meshblock_viewer` 是当前的基础 Mesh 操作应用。程序通过 `meshblock::workbench::MeshDocument` 维护一个“当前网格” `meshblock::Mesh` 作为 source of truth，同时记录当前文件路径、细分级别和最近一次可回退操作前的快照；OpenGL 顶点缓冲、可见 cell 缓存和剖切结果都只是从当前网格派生出来的渲染缓存。导入新网格、细分完成或执行 Undo 后，当前网格会被替换，GUI 展示也会同步重建。

运行示例：

```powershell
python test\run_viewer.py cow.mesh
```

`run_viewer.py` 默认使用 CUDA 构建目录 `build_cuda`，并以 `--device gpu` 配置 viewer。需要纯 CPU 构建时显式传入 `--device cpu`，此时使用 `build_cpu`：

```powershell
python test\run_viewer.py cow.mesh --device cpu
```

常用参数：

- `--device gpu|cpu`：选择 CUDA 或 CPU 构建；默认 `gpu`。
- `--build-dir`：覆盖构建目录；未指定时 GPU 使用 `build_cuda`，CPU 使用 `build_cpu`。
- `--skip-build`：跳过 CMake configure/build，直接运行已有 viewer。
- `--extract-only`：不创建窗口，只加载 mesh 并验证渲染边界面提取，适合命令行 smoke test；该模式不会测试 GUI 按钮。

`--extract-only` 示例：

```powershell
python test\run_viewer.py cow.mesh --extract-only
```

当前 viewer 支持：

- `Import`：弹出 Windows 文件选择窗口，读取 `.mesh` 并覆盖为当前网格。
- `Export`：弹出 Windows 保存窗口，把当前网格写出为 `.mesh`；未输入扩展名时自动补 `.mesh`。
- `Subdiv`：对当前网格执行一次 `Mesh::catmullClarkSubdivideGpu()`。小网格走单块 fast path，大网格按当前策略自动分块；CUDA 未启用时 GPU API 自动回退到 CPU。细分成功后结果覆盖为当前网格，保留当前观察角度并重建渲染缓存。
- `Undo`：执行一次单步回退，恢复最近一次 Import 或 Subdiv 前的 `MeshDocument` 状态；回退后会重建 viewer 渲染缓存。该机制后续可复用于 Laplacian/Taubin smoothing、质量修复等编辑操作。
- 外表面 shaded rendering。
- 边界线框 overlay。
- 鼠标左键旋转网格，中键平移视图，右键缩放，滚轮缩放。
- ImGui 面板显示顶点数、hex 数、可见 cell/face 数，并可切换 surface/wireframe、调整线宽和颜色。
- 视角剖面：`View clip` 根据当前视角方向启用裁剪，`Clip position` 沿视线方向推进平面，只保留完全在平面前方的 hex，并显示被裁开的内部暴露面。

View clipping keeps the cut-open internal faces visible. The hot clipping path uses OpenGL compute shaders for cell visibility, face counting, and render-buffer emission; a CPU fallback remains in `ViewerRender`.

Large-mesh display notes:

- GUI `Subdiv` now uses `Mesh::catmullClarkSubdivideGpuWithBoundary()`. Core subdivision returns both the new `Mesh` and the subdivided boundary quad faces, so normal post-subdivision display no longer scans every hex face to rediscover the outer surface.
- `buildRenderSourceFromBoundaryFaces()` builds the normal surface render cache directly from those boundary faces and copies/remaps only boundary vertices. This makes normal display after large GUI subdivision proportional to visible boundary size instead of total cell count.
- GUI subdivision timing is written to `output/subdiv_log/gui_subdiv_<timestamp>.log`. The log includes subdivision timing plus `Viewer post-subdiv` timing for surface-source build, render-mesh emission, OpenGL upload, and total viewer-cache rebuild.
- Full exact clipping data is still built lazily on the first `View clip` activation. This preserves cut-open internal faces but can still be slow for 10M+ cell meshes because the current clipping cache is global.
- Boundary-subdivision display smoke test:

```powershell
build_cuda\Release\meshblock_viewer.exe input\cow.mesh --subdiv-extract-smoke
```

为降低大网格细分时的峰值内存，viewer 在执行 `Subdiv` 前会尽量释放可重建的渲染缓存、OpenGL buffer、可见 cell scratch 和 GPU clipping cache。当前细分仍在 UI 线程同步执行，执行期间窗口会短暂阻塞；后续可优化为后台 worker、进度显示和取消机制。

GPU clipping smoke test:

```powershell
build_cuda\Release\meshblock_viewer.exe input\cow.mesh --clip-compute-smoke
```

## 测试脚本

### 单次细分

推荐入口：

```powershell
python test\run_full_pipeline.py input\cow.mesh --device gpu --no-subdiv-output
```

常用参数：

```powershell
python test\run_full_pipeline.py input\cow.mesh --device cpu
python test\run_full_pipeline.py input\rockerarm_subdiv_2.mesh -k 1 --no-subdiv-output
python test\run_full_pipeline.py input\rockerarm_subdiv_2.mesh --single-block-max-cells 0 --no-subdiv-output
python test\run_full_pipeline.py input\cow.mesh --write-subdiv
python test\run_full_pipeline.py input\cow_subdiv_4.mesh --profile-memory --no-subdiv-output
python test\run_full_pipeline.py input\cow_subdiv_4.mesh --write-blocks --no-profile-subdiv
```

默认行为：

- 默认 `--device gpu`，会配置并构建 CUDA 版本。
- 默认执行一次 CC 细分 profiling。
- 默认不写 `source.mesh`，除非传入 `--write-source`。
- 默认不写分块结果，除非传入 `--write-blocks`。
- 默认不写细分后网格；传入 `--write-subdiv` 才写 `after_subdiv.mesh`。
- `--no-subdiv-output` 只影响写盘，不影响细分计算。
- `--no-profile-subdiv` 会跳过细分，只做读取和基础流程。
- `--profile-memory` 会在 Python 测试脚本外层采样 `meshblock_test.exe` 的 CPU 内存和 NVIDIA GPU 显存峰值；默认关闭。

输出位置：

```text
output/<input_stem>/pipeline.log
output/<input_stem>/timing_detail.txt
output/<input_stem>/summary.json
output/<input_stem>/source.mesh        # 仅 --write-source
output/<input_stem>/blocks/block_001.mesh # 仅 --write-blocks
output/<input_stem>/after_subdiv.mesh  # 仅 --write-subdiv 且未 --no-subdiv-output
```

`--write-blocks` 会在 `pipeline.log` 同级创建 `blocks/`，把当前输入网格按同一套 `ClusteringParams` 划分后的局部块写成 `.mesh`，文件名为 `block_001.mesh`、`block_002.mesh` 等，并同时输出 `block_001_labels.txt` 这类 core/ribbon 标签文件。该选项默认关闭；不传时不会构建或写出这些检查用 blocks。

### 分块可视化

先用 pipeline 脚本写出 blocks：

```powershell
python test\run_full_pipeline.py input\cow_subdiv_4.mesh --write-blocks --no-profile-subdiv
```

再可视化：

```powershell
python test\visualize_blocks.py cow_subdiv_4
```

`visualize_blocks.py` 的位置参数可以是 output case 名称，也可以是路径：

```powershell
python test\visualize_blocks.py output\cow_subdiv_4
python test\visualize_blocks.py output\cow_subdiv_4\blocks
```

默认只展示分块后的整个网格。常用参数：

```powershell
python test\visualize_blocks.py cow_subdiv_4 --show-blocks
python test\visualize_blocks.py cow_subdiv_4 --block 1 --show-blocks
python test\visualize_blocks.py cow_subdiv_4 --show-edges
python test\visualize_blocks.py cow_subdiv_4 --save output\cow_subdiv_4\vis
python test\visualize_blocks.py cow_subdiv_4 --save output\cow_subdiv_4\vis --show-blocks
python test\visualize_blocks.py cow_subdiv_4 --no-global --show-blocks
```

说明：

- 默认行为：直接展示 global partition。
- `--show-blocks`：先逐个展示/保存 `block_001`、`block_002` 等局部块，再展示/保存 global partition。
- `--block N`：只选择一个 block；配合 `--show-blocks` 时只展示该 block。
- `--save <dir>`：不打开窗口，保存截图；默认只保存 `global_partition.png`，传 `--show-blocks` 时还会保存每个 block 的截图。
- `--no-global`：不展示/保存整体分块视图。
- `--show-edges`：显示 hex cell 边线，大模型上会更慢。

### 多级连续细分

```powershell
python test\run_multilevel_subdivision.py input\cow.mesh --subdivision-levels 5
python test\run_multilevel_subdivision.py input\cow.mesh --subdivision-levels 5 --profile-memory
```

该脚本会在同一个 C++ 进程里连续调用多级细分。每一级结束后得到的新 `Mesh` 会作为下一级输入，并重新执行自动分块策略。例如 cow 初始为 3,424 cells，连续 5 级时第 5 级的输入为 14,024,704 cells，因此默认会触发约 71 个 block 的 clustering + 多块细分。

输出位置默认是：

```text
output/<input_stem>_levels_<N>/
```

## 终端计时含义

脚本终端只打印摘要，完整原始输出在 `timing_detail.txt`。

### 单次脚本摘要

典型输出：

```text
Timing
  read mesh: 51185.1 ms
  clustering: 17346.2 ms
  subdivide mesh: 40254.4 ms
  user compute wall: 92105.677 ms
```

含义和包含关系：

- `read mesh`：C++ 测试程序中 minimal `.mesh` reader 读取输入文件的时间。
- `subdivide mesh`：C++ 中从进入 `Mesh::catmullClarkSubdivideCpu/Gpu()` 到返回结果 `Mesh` 的时间。
- `clustering`：仅当单次细分实际处理多个 block 时打印；它是 `subdivide mesh` 的子阶段，来自 `MeshSubdivisionTiming::buildBlocksMs`，主要包括 `buildClusteredRawMeshBlocks()` 的 AABB 分块、ribbon/raw block 构建等。
- `user compute wall`：Python 对整个 `meshblock_test.exe` 子进程掐表得到的 wall time，再减去可选写盘阶段。默认不写 source/subdivided mesh 时，它基本包含 `read mesh + subdivide mesh + 少量进程/输出/路径处理开销`。

因此这些字段不能直接相加。通常：

```text
user compute wall ~= read mesh + subdivide mesh + small overhead
subdivide mesh    包含 clustering
```

如果启用了 `--write-source` 或 `--write-subdiv`，脚本会从 `user compute wall` 中扣除 C++ 输出的 `write source mesh` / `write subdivided mesh` 时间，让这个字段更接近读取和计算本身。

### 细分明细

`timing_detail.txt` 中的 `subdivide detail` 来自 C++ 的 `MeshSubdivisionTiming`：

```text
subdivide detail
  processed blocks:        71
  pipeline depth:          4
  build compute blocks:    20781.2 ms
  block total:             42494.6 ms
  block host prepare:      4398.65 ms
  block GPU upload:        3284.54 ms
  block point compute:     1063.99 ms
  block child topology:    321.974 ms
  block GPU download:      3323.93 ms
  block build TCSR/TCSC:   18515.8 ms
  block global ids:        18489.9 ms
  merge/dedup:             4162.25 ms
  final raw assembly:      0.0001 ms
  total measured:          46423.5 ms
```

字段说明：

- `processed blocks`：实际处理的非空 raw blocks 数。
- `pipeline depth`：多块细分时并发/流水队列深度。GPU 默认最多 4 或 8，受 block 数和 `PROJECTMESH_SUBDIV_PIPELINE_DEPTH` 限制。
- `build compute blocks`：进入细分后构建 `RawMeshBlock` 的时间。多块时包含 clustering、ribbon 和 raw block 组装；单块时是单个 raw block 构建。
- `block total`：所有 block 内部处理时间的累计值。多块并发时它是各块累计时间，不等同于 wall time。
- `block host prepare`：CUDA raw subdivision 中主机侧输入打包准备时间。
- `block GPU upload`：上传 block 数据到 GPU 的时间。
- `block point compute`：计算 vertex/edge/face/cell points 的时间。
- `block child topology`：生成 child hex 拓扑的时间。
- `block GPU download`：下载细分结果的时间。
- `block build TCSR/TCSC`：每个 raw block 转成 `MeshBlock` 并构建局部 TCSR/TCSC 的累计时间。
- `block global ids`：为局部细分结果生成全局 vertex/cell id 的累计时间；多块合并依赖它。
- `merge/dedup`：把各 block 的 core child cells 和顶点写入全局结果数组的 wall time 累计。
- `final raw assembly`：构造最终 `Mesh` 容器的时间。
- `total measured`：本级 `Mesh::catmullClarkSubdivide*()` 内部测得的总时间。

### 多级脚本摘要

多级脚本摘要中的：

```text
Timing1
  user compute wall: 115.297 ms
```

这里的 `user compute wall` 名称有历史原因，实际解析自 C++ 输出的：

```text
subdivision level 1: 115.297 ms
```

也就是该级的 `MeshSubdivisionTiming::totalMs`，不是 Python 对该级单独掐表的 wall time。每一级的详细分解仍在 `timing_detail.txt` 的对应 `subdivision level N` 后面。

### 内存和显存监控

`run_full_pipeline.py` 和 `run_multilevel_subdivision.py` 都支持可选外层采样：

```powershell
python test\run_full_pipeline.py input\cow_subdiv_4.mesh --profile-memory --no-subdiv-output
python test\run_multilevel_subdivision.py input\cow.mesh --subdivision-levels 5 --profile-memory
```

默认采样间隔是 0.5 秒，可用 `--memory-sample-interval` 调整：

```powershell
python test\run_full_pipeline.py input\cow_subdiv_4.mesh --profile-memory --memory-sample-interval 0.2
```

该功能只在 Python 测试脚本中监控 `meshblock_test` 子进程，不会在 `Mesh`、`MeshBlock`、clustering 或 subdivision 核心函数中插入计时代码或内存查询，因此不会影响项目作为库集成时的用户体验。

终端会额外打印：

```text
Memory
  peak CPU working set: 4980.2 MB
  peak CPU private: 4712.8 MB
  peak GPU memory: 2034 MiB (per-process)
  samples: 186
```

字段说明：

- `peak CPU working set`：采样到的进程工作集峰值，Windows 下来自 `GetProcessMemoryInfo`，Linux 下来自 `/proc/<pid>/status`。
- `peak CPU private`：采样到的进程私有内存指标，平台含义略有差异，主要用于同机同脚本对比。
- `peak GPU memory`：优先通过 `nvidia-smi --query-compute-apps=pid,used_memory` 按进程采样 NVIDIA 显存峰值；如果驱动不暴露 per-process compute memory，则退化为整卡 `memory.used` 相对测试启动前 baseline 的峰值增量，并在括号中标为 `total-device-delta`。
- `peak GPU total delta`：当 per-process 查询可用时，额外给出整卡显存相对 baseline 的峰值增量，便于对照。
- `samples`：采样次数。

这些峰值是外部采样结果，可能漏掉持续时间短于采样间隔的尖峰。`total-device-delta` 还会受到桌面、其他 CUDA 进程或驱动缓存波动影响。它适合比较 single-block fast path 和自动分块路径的内存/显存压力，不适合作为逐 kernel 精确显存分析。

同样的数据会写入 `summary.json` 的 `memory` 字段。

## C++ 用法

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

自定义分块策略：

```cpp
meshblock::ClusteringParams params;
params.clusterCount = 0;
params.targetCellsPerCluster = 200000;
params.singleBlockFastPathMaxCells = 2000000;

meshblock::Mesh mesh("input/rockerarm_subdiv_2.mesh", params);
meshblock::Mesh subdivided = mesh.catmullClarkSubdivideGpu();
```

多级细分：

```cpp
std::vector<meshblock::MeshSubdivisionTiming> timings;
meshblock::Mesh result = mesh.catmullClarkSubdivideGpu(5, &timings);
```

## 核心数据结构

### Mesh

`Mesh` 是全局容器，只长期维护：

```cpp
std::vector<Vec3> verts;
std::vector<MeshBlock::Hex> hexes;
```

`Mesh` 不长期保存 `MeshBlock`。每次细分时才按当前参数构建 raw blocks 和临时 `MeshBlock`。

### RawMeshBlock

`RawMeshBlock` 是计算阶段中间量，保存一个局部块的：

- 局部点坐标。
- 局部六面体顶点索引。
- 局部体心。
- 局部到全局点/体单元 id 映射。
- `coreCellCount`，用于区分 core 和 ribbon cells。

### MeshBlock

`MeshBlock` 在算法需要局部拓扑时构建，内部保存：

- TCSR top-down：`edge -> vertex`、`face -> edge`、`cell -> face`。
- TCSC bottom-up：`vertex -> edge`、`edge -> face`、`face -> cell`。
- 表面标记：`vertOnSurf`、`edgeOnSurf`、`faceOnSurf`。
- `globalVertIds`、`globalCellIds`，用于多块细分后的全局合并。

### MeshDocument

`MeshDocument` 位于 `modules/Workbench`，是面向交互式编辑和后端编辑服务的轻量文档状态层，不包含 OpenGL/ImGui 逻辑。它当前保存：

- 当前 `Mesh`。
- 当前文件路径。
- 当前细分级别。
- 最近一次可回退操作前的 `MeshDocumentState`。
- 回退操作标签，例如 `Import` 或 `Subdiv`。

`replaceCurrent()` 用于在 Import、Subdiv 或未来 smoothing/quality-edit 等操作成功后提交新状态，并用旧状态覆盖单步 undo 快照。`undo()` 只回退一次，回退成功后清空 undo 快照，因此不会连续回退。Viewer 只负责在文档状态变化后重建渲染缓存。

## CUDA 使用位置

启用 `PROJECTMESH_ENABLE_CUDA=ON` 后，CUDA 路径包括：

- 大网格体心计算。
- `MeshBlock` TCSR/TCSC 连接关系构建。
- `MeshBlock` 上的 Catmull-Clark 点计算和 child hex 拓扑生成。

未启用 CUDA 时，相关 GPU API 回退到 CPU 实现。

## 运行时调参

可用环境变量：

- `PROJECTMESH_SINGLE_BLOCK_MAX_CELLS`：覆盖 auto 模式的单 block 阈值。
- `PROJECTMESH_DISABLE_SINGLE_BLOCK_FAST_PATH=1`：禁用单 block fast path。
- `PROJECTMESH_SUBDIV_PIPELINE_DEPTH`：覆盖多 block 细分流水线深度。
- `PROJECTMESH_TRACE_CLUSTERING=1`：向 stderr 打印 clustering 阶段细分计时。

## 当前限制

- 只支持六面体体单元。
- `.mesh` reader 只解析 `Vertices`、`Hexahedra`、`End` 和基础头字段。
- 输出仍为文本 `.mesh`，超大细分结果写盘会很慢；性能测试默认不写输出网格。
- 多块路径中 global edge/face/cell id 生成和 raw block 构建成本较高，是后续优化重点。

## 后续优化方向

- 优先优化 large-mesh exact clipping：用 block/chunk-level clipping cache 取代当前首次 `View clip` 时构建全局 face-incidence 和全局 GPU clipper 的路径。
- 在 clipping 优化完成后，评估加入 Laplacian/Taubin smoothing 或 volume-aware smoothing，用于细分后边界/体网格平滑。
- 在 clipping 优化完成后，加入 hex quality metrics，例如 scaled Jacobian、aspect ratio、skewness、inversion detection，并在 Viewer 中支持质量着色和剖面检查。
- 在 clipping 优化完成后，研究 feature-preserving subdivision，支持 sharp edge / crease / boundary feature 标记，避免细分和平滑抹掉关键几何特征。
- 在 clipping 优化完成后，改进 block-aware subdivision scheduling，根据 CPU 内存、GPU 显存、block 大小和 pipeline depth 自动调度，降低峰值内存并提升吞吐。
- 进一步并行化或 GPU 化多块 global id 生成。
- 降低多级细分中大网格 raw block 构建和文本读取成本。
- 增加二进制缓存或内存复用，避免重复文本解析和大规模重组。
- 根据目标机器显存和 CPU 内存，把自动分块阈值做成应用侧配置。
