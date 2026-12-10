# ProjectMesh

`CPU` 分支是保留原有 CPU 计算路径的备份分支。

ProjectMesh 是一个面向六面体体网格的 C++/CUDA 原型项目。当前代码的主表示是完整网格的“点坐标 + 六面体顶点索引”；`MeshBlock`、TCSR/TCSC 和分块结构只在细分等计算阶段临时构建。

当前点坐标统一使用 `Vec3 = Eigen::Vector3f`，即每个顶点为 `3 * float`，用于降低大规模网格的主机/GPU 内存占用。

当前主流程：

1. 读取 MEDIT `.mesh` 文件中的 `Vertices` 和 `Hexahedra`。
2. 在 `Mesh` 中保存全局 `verts + hexes`。
3. 执行 Catmull-Clark 体细分时，根据当前级别的 cell 数自动决定单块或多块。
4. 单块基线直接从全局 `verts + hexes` 构建一个计算用 `MeshBlock` 并细分，跳过聚类、raw block 包装、ribbon 和全局 id 合并。
5. 多块路径先做 AABB 中心分块，给每个核心块添加一圈顶点邻域带，再逐块构建 TCSR/TCSC、细分和合并。
6. 输出新的全局 `verts + hexes`，可选写回 `.mesh`。

## 当前能力

- 支持 MEDIT 风格 `.mesh` 读写。
- 支持六面体体网格 Catmull-Clark 体细分。
- 支持 CPU 路径；未启用 CUDA 时，GPU API 会自动回退到 CPU 实现。
- 支持 CUDA 路径，加速体心计算、局部 TCSR/TCSC 构建、单个 `MeshBlock` 上的细分点计算和子 hex 生成。
- 支持 OpenGL/ImGui Mesh 工作台：导入 `.mesh`、导出当前网格、对当前网格执行 CC 体细分、Laplacian 平滑和 CAE 质量优化，并在 GUI 中刷新显示。
- 支持轻量工作台文档状态层：维护当前网格、文件路径、细分级别和一次操作前快照，用于 Import、CC_Subdiv、Laplacian、CAE_Optimize 等编辑操作的单步回退。
- 支持 Viewer 中的 hex 质量分析：Scaled Jacobian、Aspect Ratio 和 Skewness。常规质量计算中，CUDA 仅加速 Scaled Jacobian，其余两项使用 CPU。使用 OpenGL compute 剖切路径时，三项指标都可以由 OpenGL compute shader 计算，与是否启用 CUDA 无关。结果可用于表面着色、剖切着色和阈值过滤。
- 支持单次 Laplacian 体网格几何均匀化平滑，CPU/CUDA 构建均可调用同一顶层 API；GUI 默认执行 1 次迭代。
- 支持面向 CAE 的保守质量优化操作：以 Scaled Jacobian 为接受准则，对候选 Laplacian 位移做局部质量检查和回退，避免接受会降低局部最差质量或导致负 Jacobian 的移动。
- 支持自动执行策略：
  - `clusterCount > 0`：显式使用指定块数。
  - `clusterCount == 0` 且 `cells <= singleBlockFastPathMaxCells`：单块快速路径，默认阈值 `2,000,000`。
  - `clusterCount == 0` 且超过阈值：按 `targetCellsPerCluster` 自动分块，默认每块约 `200,000` 个核心 cells。
- 支持多级细分。每一级都会对该级输入网格重新应用上述策略，所以早期级别可能单块，后期级别可能触发聚类和多块细分。

## 当前聚类实现

所有调用 `buildClusteredRawMeshBlocks()` 的路径，包括细分、`Mesh::saveBlocks()` 和测试程序写 blocks，都已经使用当前的改进式聚类实现；旧的逐块 `vector<vector>` 顶点邻接、`sort + unique` 去重和每块 `unordered_map` 顶点重映射路径不再保留。

当前多块 raw block 构建流程：

1. 计算 hex 体心，并用 AABB 递归切分给 cell 打 cluster label。
2. 只在显式开启 `enforceConnected` 或 boundary refinement 时构建 face adjacency；默认中小网格分块不会支付这部分成本。
3. 用 CSR 形式构建 `vertex -> incident cells` 邻接，减少大量小 vector 分配。
4. 每个 cluster 用 stamp 数组收集 core vertices 和 ribbon cells，避免 `sort + unique`。
5. 用 dense local remap 数组把全局顶点 id 映射为局部顶点 id，避免逐块哈希表。
6. per-cluster block 组装并行执行；通用计算路径会在 worker 中把局部 raw arrays 直接构建成带 TCSR/TCSC 的 `MeshBlock`，供 subdivision、smoothing 等计算直接消费。线程数会受 block 数、硬件线程数和 scratch 内存预算限制。

多块细分中，ribbon cells 只作为邻域参与局部点计算。最终合并时只写回 core child cells 实际引用到的细分顶点；ribbon-only 细分顶点不会写回全局结果，避免分块边界附近由非 owner block 覆盖正确顶点位置。

CUDA 构建下，`MeshBlock` connectivity 按 TCSR 论文思路分成两个阶段：先生成 top-down TCSR（`edgeVerts`、`faceEdges`、`cellFaces`），再通过 GPU 上的 count + prefix-sum + scatter 转置步骤构建 bottom-up TCSC（`vertEdges`、`edgeFaces`、`faceCells`）和 surface flags。构建完成后会保留一份 CUDA-only 的 device-resident connectivity cache；CC 细分优先直接消费这份 GPU 侧 TCSR/TCSC，避免 “GPU 构建 TCSC -> 拷回 CPU -> 细分时再上传 GPU” 的往返。用于多块合并的全局 id remap 仍保留轻量 host-side top-down TCSR 和 `faceOnSurf`；普通 CPU 路径、调试输出和 block 可视化仍可构建完整 host-side `MeshBlock` 字段。

`PROJECTMESH_TRACE_CLUSTERING=1` 会打印 `centroids`、`partition`、`vertex cells`、`raw block threads`、`raw blocks` 等分阶段计时。可以用 `--cluster-only` 只构建 raw blocks，不写 blocks、不跑细分，用于比较不同 block 数和 target size。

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
    MeshBlockSubdivision.cpp     # CPU CC 体细分和 GPU 回退包装
    *Cuda.cu                     # CUDA 加速实现
  Workbench/include/
    MeshDocument.h               # 当前 Mesh 文档状态和单步回退
  Workbench/src/
    MeshDocument.cpp             # MeshDocument 状态替换和回退实现
  Quality/include/
    MeshQuality.h                 # hex 质量指标接口
    MeshQualityCuda.cuh           # CUDA 质量计算声明
  Quality/src/
    MeshQuality.cpp               # CPU quality 和 GPU fallback 包装
    MeshQualityCuda.cu            # CUDA quality 指标计算
  Viewer/include/
    ViewerRender.h               # 查看器渲染网格和剖切 API
  Viewer/src/
    ViewerApp.cpp                # 可执行入口、窗口、ImGui、相机和绘制循环
    ViewerRender.cpp             # 渲染提取、CPU/GPU 剖切和 OpenGL 缓冲

test.cpp                         # meshblock_test 的命令行入口，供批量测试和性能脚本调用
test/run_full_pipeline.py        # 单次细分测试脚本
test/run_laplacian_smoothing_compare.py # Laplacian 平滑分块/不分块计时对比
test/run_cae_quality_compare.py   # CAE 优化前后质量对比脚本
test/run_quality_compare.py       # 单独质量指标计算对比脚本
test/run_multilevel_subdivision.py # 多级连续细分测试脚本
test/run_subdivision_reviewer_breakdown.py # 单块和多块细分的组件耗时对比
test/mesh_stats.py                # 统计顶点、唯一边、唯一面和六面体单元
input/                           # 示例网格
output/                          # 测试输出
```

## 外部依赖

`external/` 中的第三方库按无版本号目录保存，当前对应版本如下：

- `external/eigen`：Eigen 5.0.0。
- `external/glfw`：GLFW 3.4。
- `external/glad`：GLAD 1，OpenGL 4.5 核心配置加载器。
- `external/imgui`：Dear ImGui v1.91.9b。
- `external/glm`：GLM 1.0.3。

## 构建

CPU 版本：

```powershell
cmake -S . -B build_cpu -DPROJECTMESH_ENABLE_CUDA=OFF
cmake --build build_cpu --config Release
```

默认会构建 OpenGL 查看器；如只需要命令行测试程序，可以关闭：

```powershell
cmake -S . -B build_cpu -DPROJECTMESH_ENABLE_CUDA=OFF -DPROJECTMESH_BUILD_VIEWER=OFF
```

默认 CUDA 构建使用 `build`。以下命令适用于 Visual Studio 2019 和安装在 `D:\CUDA` 的 CUDA Toolkit。

```powershell
cmake -S . -B build -G "Visual Studio 16 2019" -A x64 -T cuda="D:\CUDA" `
  -DPROJECTMESH_ENABLE_CUDA=ON `
  -DCUDAToolkit_ROOT="D:\CUDA" `
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release
```

## OpenGL 查看器 / Mesh 工作台

查看器代码拆分为两部分：`ViewerApp` 负责窗口、UI 和绘制循环，`ViewerRender`
负责渲染提取、CPU 剖切回退、OpenGL 缓冲以及 GPU 计算剖切路径。

`meshblock_viewer` 是当前的基础 Mesh 操作应用。程序通过 `meshblock::workbench::MeshDocument` 维护一个“当前网格” `meshblock::Mesh` 作为唯一数据源，同时记录当前文件路径、细分级别和最近一次可回退操作前的快照；OpenGL 顶点缓冲、可见 cell 缓存和剖切结果都只是从当前网格派生出来的渲染缓存。导入新网格、细分完成或执行 Undo 后，当前网格会被替换，GUI 展示也会同步重建。

运行示例：

```powershell
python test\run_viewer.py cow.mesh
```

也可以不传 mesh，直接打开空工作台，再在 GUI 中使用 `Import` 导入：

```powershell
python test\run_viewer.py
```

`run_viewer.py` 默认使用 CUDA 构建目录 `build`，并以 `--device gpu` 配置查看器。需要纯 CPU 构建时显式传入 `--device cpu`，此时使用 `build_cpu`：

```powershell
python test\run_viewer.py cow.mesh --device cpu
```

常用参数：

- 位置参数 `mesh` 可选；省略时打开空 GUI，`--extract-only` 和 smoke 模式仍需要传入 mesh。
- `--device gpu|cpu`：选择 CUDA 或 CPU 构建；默认 `gpu`。
- `--build-dir`：覆盖构建目录；未指定时 GPU 使用 `build`，CPU 使用 `build_cpu`。
- `--skip-build`：跳过 CMake 配置和构建，直接运行已有查看器。
- `--extract-only`：不创建窗口，只加载 mesh 并验证渲染边界面提取，适合命令行冒烟测试；该模式不会测试 GUI 按钮。

`--extract-only` 示例：

```powershell
python test\run_viewer.py cow.mesh --extract-only
```

当前查看器支持：

- `Import`：弹出 Windows 文件选择窗口，读取 `.mesh` 并覆盖为当前网格。
- `Export`：弹出 Windows 保存窗口，把当前网格写出为 `.mesh`；未输入扩展名时自动补 `.mesh`。
- `CC_Subdiv`：在后台 worker 中对当前网格执行一次 `Mesh::catmullClarkSubdivideGpuWithBoundary()`，UI 线程保持响应。GUI 默认使用 `Cluster blocks = 32` 的显式分块数；CUDA 未启用时 GPU API 自动回退到 CPU。细分过程中状态栏显示 `Subdividing...`，并暂时禁用会修改文档或剖切缓存的操作；细分成功后结果覆盖为当前网格，保留当前观察角度并在 UI 线程重建渲染缓存。
- `Laplacian`：在后台 worker 中对当前体网格执行 1 次 Laplacian 平滑，默认 `lambda = 0.5`。该操作保持 cell 拓扑不变，只更新顶点坐标；GUI 使用当前 `Cluster blocks` 分块参数，并把结果覆盖为当前网格。
- `CAE_Optimize`：在后台 worker 中执行 1 次保守质量优化。它以 Laplacian 位移作为候选移动，使用 incident hex 的最小 Scaled Jacobian 做接受准则；若候选移动没有改善局部最差 Scaled Jacobian 或会造成非正质量，则拒绝或回退步长。该操作保持 cell 拓扑不变。
- `Cluster blocks`：GUI 中的块数输入框，默认 `32`。导入网格和点击 `CC_Subdiv`、`Laplacian`、`CAE_Optimize` 前都会把该值写入当前 `Mesh` 的 `ClusteringParams`；设为 `1` 可测试单块 direct baseline，设为更大值可测试多块流水线。
- `Smooth surface`：控制 Laplacian/CAE 是否移动外表面顶点。关闭时固定表面，只优化内部顶点；开启时表面也参与移动。
- `Undo`：执行一次单步回退，恢复最近一次 Import、CC_Subdiv、Laplacian 或 CAE_Optimize 前的 `MeshDocument` 状态；回退后会重建查看器渲染缓存。
- 外表面着色渲染。
- 边界线框叠加显示。
- 鼠标左键旋转网格，中键平移视图，右键缩放，滚轮缩放。
- ImGui 面板显示顶点数、hex 数、可见 cell/face 数，并可切换表面/线框显示、调整线宽和颜色。
- 视角剖面：`View clip` 根据当前视角方向启用裁剪，`Clip position` 沿视线方向推进平面，只保留完全在平面前方的 hex，并显示被裁开的内部暴露面。
- 质量分析：勾选 `Quality` 后可在右侧下拉框选择 `Scaled Jacobian`、`Aspect Ratio` 或 `Skewness`。只勾选 `Quality` 而未选择指标时不会计算。当前网格未改变时会缓存计算结果；Import、CC_Subdiv、Laplacian、CAE_Optimize、Undo 后清空质量缓存。选择指标后可勾选 `Quality threshold` 并输入阈值，Viewer 会只显示比阈值更差的 cell：Scaled Jacobian 使用 `raw < threshold`，Aspect Ratio 和 Skewness 使用 `raw > threshold`。

视角剖切会保留被切开的内部暴露面。对于低于大网格剖切阈值的网格，热路径使用 OpenGL 计算着色器计算 cell 可见性、可见面数量以及渲染缓冲输出；`ViewerRender` 中仍保留 CPU 回退路径。

Quality 指标说明：

- Scaled Jacobian 对每个 hex 独立计算 8 个角点的归一化 Jacobian，并取最小值作为该 cell 的质量值。取值通常在 `[-1, 1]`：`1` 接近规则正交单元，`0` 表示退化，负值表示局部翻转或反向。
- Aspect Ratio 使用单元边长比例衡量拉伸，越接近 `1` 越好；Skewness 衡量角度/形状偏斜，越接近 `0` 越好。
- 常规显示路径中，CUDA 构建使用 CUDA kernel 计算每个单元的 Scaled Jacobian。CPU 构建使用 CPU 实现。Aspect Ratio、Skewness 和质量汇总统计均在 CPU 计算。
- Viewer 使用 Parula-like 色带显示质量显示值：好质量接近蓝色，差质量接近黄色；负 Scaled Jacobian 用紫色标记。Aspect Ratio 和 Skewness 会先转换为“越大越好”的显示分数，但阈值过滤始终使用 raw metric。
- 低于大网格剖切阈值且启用 OpenGL compute 剖切时，Viewer 可以在 OpenGL 中计算质量并复用 SSBO 中的显示值。先算好的质量值也可以上传到 SSBO，用于剖切面着色。启用 `Quality threshold` 时，Viewer 使用 CPU 面提取路径显示符合阈值条件的单元。
- Scaled Jacobian 完成后，若当前未开启 `View clip` 且网格低于大网格剖切阈值，Viewer 会在后台预热完整剖切缓存：后台线程只构建 CPU 侧 `FullClipping RenderSource`，主线程在完成后创建 OpenGL `GpuClipper`。预热期间会暂时禁用会替换 mesh 或修改相关缓存的操作；状态栏会显示 `Clip cache ready`。

`Clip position` 可用滑块交互调整。需要精确放置时，可以编辑 `Clip value`，然后点击 `Apply`；单独编辑数值输入框不会更新剖切平面，因此大网格不会在每输入一位数字时重新计算剖切。

大网格显示说明：

- GUI `CC_Subdiv` 现在使用 `Mesh::catmullClarkSubdivideGpuWithBoundary()`。核心细分会同时返回新的 `Mesh` 和细分后的边界四边形面，因此细分后的普通显示不再需要扫描所有 hex face 来重新发现外表面。
- `buildRenderSourceFromBoundaryFaces()` 直接根据这些边界面构建普通表面渲染缓存，并且只复制/重映射边界顶点。这让大网格 GUI 细分后的普通显示成本与可见边界规模相关，而不是与总体 cell 数相关。
- GUI 细分计时会写入启动目录下的 `output/subdiv_log/gui_subdiv_<timestamp>.log`。日志包含细分计时，以及 `Viewer post-subdiv` 中表面源构建、渲染网格生成、OpenGL 上传和查看器缓存重建总耗时；写日志本身保留，但不再向终端打印日志路径。
- 对于低于 `PROJECTMESH_VIEWER_LARGE_CLIP_CELLS`（默认 `20,000,000` cells）的网格，首次启用 `View clip` 时仍会构建完整精确剖切数据，之后由 OpenGL 计算剖切路径复用。若此前已完成 Scaled Jacobian，Viewer 会尝试后台预热该剖切缓存，以降低用户点击 `View clip` 时的等待。
- 对于达到或超过该阈值的网格，查看器使用大网格按需剖切路径。该路径复用表面渲染源，避免构建一个全局 face-incidence 缓存和 GPU clipper SSBO，使得超大网格上的 `View clip` 变得可行。该路径保留精确的切开内部面，但每次更新剖切仍会在 CPU 上扫描网格，因此交互速度可能慢于 GPU 计算路径。
- 边界细分显示冒烟测试：

```powershell
build\Release\meshblock_viewer.exe input\cow.mesh --subdiv-extract-smoke
```

为降低大网格细分时的峰值内存，查看器在执行 `CC_Subdiv` 前会释放可重建的 CPU 侧表面/剖切缓存、可见 cell 临时缓存和 GPU 剖切缓存。当前会保留已上传的 GPU 表面网格缓冲，让细分期间仍显示原始未剖切表面；如果点击 `CC_Subdiv` 时 `View clip` 正在开启，查看器会先恢复到未剖切表面预览，再启动后台细分，并在细分期间禁用剖切交互。细分计算在后台 worker 中运行；OpenGL/ImGui 资源创建、销毁和上传仍保留在 UI 线程。后续可继续加入百分比进度和取消机制。

GPU 剖切冒烟测试：

```powershell
build\Release\meshblock_viewer.exe input\cow.mesh --clip-compute-smoke
```

## 测试脚本

批量测试和性能分析脚本调用由根目录 `test.cpp` 构建的 `meshblock_test`。默认 GPU 版使用 `build`，显式传入 `--device cpu` 使用 `build_cpu`。查看器脚本单独构建 `meshblock_viewer`。

### 单次细分

推荐入口：

```powershell
python test\run_full_pipeline.py input\cow.mesh --device gpu --no-subdiv-output
```

常用参数：

```powershell
python test\run_full_pipeline.py input\cow.mesh --device cpu
python test\run_full_pipeline.py input\cow.mesh -k 1 --no-subdiv-output
python test\run_full_pipeline.py input\cow.mesh --clusters 4 --no-subdiv-output
python test\run_full_pipeline.py input\cow.mesh --write-subdiv
python test\run_full_pipeline.py input\cow_subdiv_4.mesh --profile-memory --no-subdiv-output
python test\run_full_pipeline.py input\cow_subdiv_4.mesh --write-blocks --no-profile-subdiv
```

默认行为：

- 默认 `--device gpu`，会配置并构建 CUDA 版本。
- 默认执行一次 CC 细分性能分析。
- 默认不写 `source.mesh`，除非传入 `--write-source`。
- 默认不写分块结果，除非传入 `--write-blocks`。
- 默认不写细分后网格；传入 `--write-subdiv` 才写 `after_subdiv.mesh`。
- `--no-subdiv-output` 只影响写盘，不影响细分计算。
- `--no-profile-subdiv` 会跳过细分，只做读取和基础流程。
- `--cluster-only` 会只构建 clustered raw blocks 并打印 core/ribbon/local vertex 统计；它不写 blocks，也不执行细分，适合测试不同 `--clusters` / `--target-cells-per-block` 下的纯聚类成本。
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

`--write-blocks` 会在 `pipeline.log` 同级创建 `blocks/`，把当前输入网格按同一套 `ClusteringParams` 划分后的局部块写成 `.mesh`，文件名为 `block_001.mesh`、`block_002.mesh` 等，并同时输出 `block_001_labels.txt` 这类核心/邻域带标签文件。该选项默认关闭；不传时不会构建或写出这些检查用块。

纯聚类计时示例：

```powershell
python test\run_full_pipeline.py input\original\bunny.mesh --cluster-only --clusters 8
python test\run_full_pipeline.py input\original\bunny.mesh --cluster-only --clusters 32
python test\run_full_pipeline.py input\cow_subdiv_4.mesh --cluster-only --clusters auto --single-block-max-cells 0 --target-cells-per-block 200000
```

### 网格统计与细分耗时分解

```powershell
python test\mesh_stats.py cow.mesh
cmake --build build --config Release --target meshblock_test
python test\run_subdivision_reviewer_breakdown.py cow.mesh --blocked-clusters 4 --skip-build
```

`mesh_stats.py` 直接读取 MEDIT 网格，统计顶点、唯一边、唯一面和六面体单元。先按上面的构建说明配置 `build`，再单独构建 `meshblock_test`。如果 Python 捕获 MSBuild 输出时遇到编码错误，使用示例中的 `--skip-build` 直接运行已编译的程序。

细分耗时脚本对比单块基线与多块路径，默认采样内存和显存，将 CSV、JSON 和文本报告写到 `output/reviewer_subdivision_breakdown/<mesh_stem>/`。输入较小时，可用 `--blocked-clusters` 显式触发多块对比。

### Laplacian 平滑计时

`run_laplacian_smoothing_compare.py` 用同一个输入网格分别跑单块和多块 Laplacian 平滑，适合与 CC 细分计时做横向对比。默认迭代次数为 `1`，默认不写平滑后网格。

```powershell
python test\run_laplacian_smoothing_compare.py bunny_subdiv_2.mesh --device gpu --blocked-clusters 32
python test\run_laplacian_smoothing_compare.py bunny_subdiv_2.mesh --device gpu --smooth-iterations 1 --smooth-lambda 0.5
```

常用参数：

- `--blocked-clusters N`：多块路径的块数，默认 `32`。
- `--blocked-single-block-max-cells 0`：强制多块 case 不走自动单块快速路径。
- `--smooth-iterations N`：Laplacian 迭代次数，默认 `1`。
- `--smooth-lambda X`：平滑步长，默认 `0.5`。
- `--smooth-move-boundary`：移动表面顶点；默认固定表面。
- `--write-smooth`：写出 `after_smooth.mesh`。
- `--profile-memory`：采样 CPU/GPU 峰值内存。

也可以直接通过 `run_full_pipeline.py` 调用：

```powershell
python test\run_full_pipeline.py input\bunny_subdiv_2.mesh --profile-smooth --smooth-device gpu --smooth-iterations 1 --no-smooth-output
```

### CAE 优化质量对比

`run_cae_quality_compare.py` 会在 CAE_Optimize 前后分别计算 Scaled Jacobian、Aspect Ratio 和 Skewness，并输出 min/mean/max、inverted/degenerate 以及前后差值。

```powershell
python test\run_cae_quality_compare.py bunny_subdiv_2.mesh --device gpu --clusters 32
python test\run_cae_quality_compare.py bunny_subdiv_2.mesh --device gpu --clusters 32 --cae-move-boundary
```

常用参数：

- `--cae-iterations N`：优化迭代次数，默认 `1`。
- `--cae-lambda X`：候选 Laplacian 位移步长，默认 `0.5`。
- `--cae-move-boundary`：允许移动表面顶点；默认固定表面。
- `--write-cae`：写出 `after_cae_optimize.mesh`。
- `--quality-device cpu|gpu`：直接调用 `meshblock_test` 时可指定质量统计后端；脚本的 `--device` 会同时决定构建目录和默认质量后端。

直接调用 `meshblock_test` 的等价入口：

```powershell
build\Release\meshblock_test.exe input\bunny_subdiv_2.mesh output\source.mesh output\blocks 32 --cae-quality-compare --profile-cae-optimize --quality-device gpu --no-cae-output
```

### 质量指标单独对比

`run_quality_compare.py` 用于只计算质量指标，不执行优化，适合检查 CPU/GPU quality kernel 的一致性和统计输出。

```powershell
python test\run_quality_compare.py bunny_subdiv_2.mesh --device gpu
```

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

- 默认行为：直接展示全局分区。
- `--show-blocks`：先逐个展示/保存 `block_001`、`block_002` 等局部块，再展示/保存全局分区。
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
  build global ids: 4777.0 ms
  compute cell centroids: 812.4 ms
  AABB clustering:        96.7 ms
  build block structures: 17346.2 ms
  subdivide mesh: 40254.4 ms
  user compute wall: 92105.677 ms
```

含义和包含关系：

- `read mesh`：C++ 测试程序中 minimal `.mesh` reader 读取输入文件的时间。
- `build global ids`：从全局 `verts + hexes` 构建 edge/face/cell 全局 id 的预处理时间；它在进入细分计时前打印，不计入 `subdivide mesh`，用于正确性和基线对照。
- `subdivide mesh`：C++ 中从进入 `Mesh::catmullClarkSubdivideCpu/Gpu()` 到返回结果 `Mesh` 的时间。
- `compute cell centroids`：仅当单次细分实际处理多个 block 时打印；表示 AABB 分块前逐 cell 计算 centroid 的单线程时间。
- `AABB clustering`：仅当单次细分实际处理多个 block 时打印；表示基于 centroid 生成 AABB partition / cluster label 的单线程时间。
- `build block structures`：仅当单次细分实际处理多个 block 时打印；从 core cell lists 构建、CSR vertex-cell 邻接到所有 ready-to-compute `MeshBlock` 构建完成的 wall time。当前每个 `MeshBlock` ready 时已完成局部 TCSR/TCSC 构建，并会立即进入 GPU streaming 细分队列。
- `cluster only`：仅在 `--cluster-only` 模式下打印，表示从进入 `buildClusteredRawMeshBlocks()` 到得到全部 raw blocks 的 wall time；这个模式不会写 blocks 或执行细分。
- `user compute wall`：Python 对整个 `meshblock_test.exe` 子进程掐表得到的 wall time，再减去可选写盘阶段。默认不写 source/subdivided mesh 时，它基本包含 `read mesh + subdivide mesh + 少量进程/输出/路径处理开销`。

因此这些字段不能直接相加。通常：

```text
user compute wall ~= read mesh + build global ids + subdivide mesh + small overhead
subdivide mesh    包含 compute cell centroids / AABB clustering / build block structures
```

如果启用了 `--write-source` 或 `--write-subdiv`，脚本会从 `user compute wall` 中扣除 C++ 输出的 `write source mesh` / `write subdivided mesh` 时间，让这个字段更接近读取和计算本身。

### 细分明细

`timing_detail.txt` 中的 `subdivide detail` 来自 C++ 的 `MeshSubdivisionTiming`：

```text
subdivide detail
  processed blocks:        71
  pipeline depth:          4
  compute cell centroids:  812.4 ms
  AABB clustering:         96.7 ms
  build block structures:  20781.2 ms
  block total:             42494.6 ms
  block point compute:     1063.99 ms
  block child topology:    321.974 ms
  block GPU download:      3323.93 ms
  block build TCSR/TCSC:   18515.8 ms
  block local/global remap: 18489.9 ms
  merge/dedup:             4162.25 ms
  final raw assembly:      0.0001 ms
  after block build:       25642.3 ms
  total measured:          46423.5 ms
```

字段说明：

- `processed blocks`：实际处理的非空 raw blocks 数。
- `pipeline depth`：多块 CUDA 流式路径中是提交的 block 任务总数。有界任务队列路径中是队列深度。
- `compute cell centroids`：AABB 聚类前计算 cell centroid 的 wall time，可走 CUDA 或 CPU。
- `AABB clustering`：基于 centroid 生成 AABB partition / cluster label 的单线程时间。
- `build block structures`：从 core cell lists、CSR vertex-cell 邻接到所有 `MeshBlock` 构建完成的 wall time；多块时包含并行 raw block 组装和每块 TCSR/TCSC 构建。
- `block total`：从开始流式提交 block 到全部 block 结果就绪的 wall time，不再是各 block 累计时间；多块 GPU 路径中它会与 `build block structures` 重叠。
- `block point compute`：所有 block 的 vertex/edge/face/cell point 计算阶段的 wall 口径时间，按最早 point 阶段开始到最晚 point 阶段结束统计，不再做各 block 累加。
- `block child topology`：生成 child hex 拓扑的时间。
- `block GPU download`：下载细分结果的时间。
- `block build TCSR/TCSC`：所有 `MeshBlock` 构建到 TCSR/TCSC ready 的 wall time；GPU streaming 路径中，每个 block ready 后会立即提交给 GPU，细分直接消费 device-resident TCSR/TCSC。
- `block local/global remap`：并行 block 任务中局部细分 id 映射到全局 id 的 wall 口径时间；当前按最慢 block 的 remap 阶段统计，不再做各 block 累加。
- `merge/dedup`：把各 block 的 core child cells 和顶点写入全局结果数组的 wall time 累计。
- `final raw assembly`：构造最终 `Mesh` 容器的时间。
- `after block build`：从 `build block structures` 结束到本级细分完成的 wall time；由于 streaming 已在 block 构建期间提交部分 GPU 任务，该字段不等于所有 GPU 任务的累计时间。
- `total measured`：本级 `Mesh::catmullClarkSubdivide*()` 内部测得的总时间。

命令行明细还记录了 core lists、顶点到单元邻接、raw block 组装，以及连通性构建中的输入上传、局部实体生成、top-down 数据回传和 TCSC 构建。字段后缀 `[wall]`、`[span]`、`[sum]`、`[max]` 分别表示阶段实际耗时、跨任务起止时间跨度、各块耗时之和和单块最大耗时。多块流水线各阶段可能重叠，不能通过相加推算总耗时。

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
- `peak GPU memory`：优先通过 `nvidia-smi --query-compute-apps=pid,used_memory` 按进程采样 NVIDIA 显存峰值；如果驱动不暴露按进程统计的计算显存，则退化为整卡 `memory.used` 相对测试启动前基线的峰值增量，并在括号中标为 `total-device-delta`。
- `peak GPU total delta`：当按进程查询可用时，额外给出整卡显存相对基线的峰值增量，便于对照。
- `samples`：采样次数。

这些峰值是外部采样结果，可能漏掉持续时间短于采样间隔的尖峰。`total-device-delta` 还会受到桌面、其他 CUDA 进程或驱动缓存波动影响。它适合比较单块快速路径和自动分块路径的内存/显存压力，不适合作为逐 kernel 精确显存分析。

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

meshblock::Mesh mesh("input/cow.mesh", params);
meshblock::Mesh subdivided = mesh.catmullClarkSubdivideGpu();
```

多级细分：

```cpp
std::vector<meshblock::MeshSubdivisionTiming> timings;
meshblock::Mesh result = mesh.catmullClarkSubdivideGpu(5, &timings);
```

Laplacian 平滑：

```cpp
meshblock::MeshSmoothingTiming smoothTiming;
meshblock::Mesh smoothed = mesh.laplacianSmoothGpu(
    1,        // iterations
    0.5f,     // lambda
    true,     // preserveBoundary
    &smoothTiming);
```

CAE 质量优化：

```cpp
meshblock::MeshSmoothingTiming optimizeTiming;
meshblock::Mesh optimized = mesh.caeOptimizeCpu(
    1,        // iterations
    0.5f,     // lambda
    true,     // preserveBoundary
    &optimizeTiming);
```

质量指标：

```cpp
#include "MeshQuality.h"

auto scaledJacobian = meshblock::quality::computeScaledJacobianGpu(
    mesh.positions(),
    mesh.cells());
auto aspectRatio = meshblock::quality::computeAspectRatioGpu(
    mesh.positions(),
    mesh.cells());
auto skewness = meshblock::quality::computeSkewnessGpu(
    mesh.positions(),
    mesh.cells());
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
- 回退操作标签，例如 `Import`、`CC_Subdiv`、`Laplacian` 或 `CAE_Optimize`。

`replaceCurrent()` 用于在 Import、CC_Subdiv、Laplacian、CAE_Optimize 等操作成功后提交新状态，并用旧状态覆盖单步 undo 快照。`undo()` 只回退一次，回退成功后清空 undo 快照，因此不会连续回退。Viewer 只负责在文档状态变化后重建渲染缓存。

## CUDA 使用位置

启用 `PROJECTMESH_ENABLE_CUDA=ON` 后，CUDA 路径包括：

- 大网格体心计算。
- `MeshBlock` TCSR/TCSC 连接关系构建。
- `MeshBlock` 上的 Catmull-Clark 点计算和 child hex 拓扑生成。
- Laplacian 平滑的 per-vertex 邻域平均计算。
- Scaled Jacobian 的 per-cell 计算。

未启用 CUDA 时，相关 GPU API 回退到 CPU 实现。

## 运行时调参

可用环境变量：

- `PROJECTMESH_SINGLE_BLOCK_MAX_CELLS`：覆盖 auto 模式的单 block 阈值。
- `PROJECTMESH_DISABLE_SINGLE_BLOCK_FAST_PATH=1`：禁用单块快速路径。
- `PROJECTMESH_SUBDIV_PIPELINE_DEPTH`：覆盖使用有界队列的流水线深度。当前多块 CUDA 流式细分仍逐块提交任务，不受此变量限制。
- `PROJECTMESH_TRACE_CLUSTERING=1`：向 stderr 打印 clustering 阶段细分计时。
- `PROJECTMESH_CLUSTER_BUILD_THREADS`：覆盖 raw block 并行组装的最大线程数；实际线程数还会受 block 数和 scratch 内存预算限制。
- `PROJECTMESH_CLUSTER_SCRATCH_MB`：限制 raw block 并行组装阶段线程本地 stamp/remap scratch 的总预算，默认 `512` MB。
- `PROJECTMESH_VIEWER_LARGE_CLIP_CELLS`：覆盖查看器大网格按需剖切阈值，默认 `20,000,000` cells。

## 当前限制

- 只支持六面体体单元。
- `.mesh` reader 只解析 `Vertices`、`Hexahedra`、`End` 和基础头字段。
- 输出仍为文本 `.mesh`，超大细分结果写盘会很慢；性能测试默认不写输出网格。
- 多块路径中 global edge/face/cell id 生成已作为预处理单独计时；block 构建已经改为 CSR vertex-cell 邻接、stamp 去重、dense local remap 和 per-cluster 并行 `MeshBlock`/TCSR/TCSC 构建。后续仍可继续优化该预处理和局部/全局 remap 的内存访问。

## 后续优化方向

- 下一步暂定继续提升细分计算速度、减少总 wall time。重点关注 global ids 预处理、单块 direct baseline、AABB 分块数量选择、block TCSR/TCSC 构建、局部/全局 remap、GPU point compute、GPU download/merge，以及 CPU/GPU streaming overlap。
- 继续改进 CAE 质量优化目标函数，在 Scaled Jacobian 之外加入更完整的 Aspect Ratio、Skewness、体积保持和边界特征约束。
- 评估加入 Taubin 平滑、体积感知平滑或 Winslow/optimization-based smoothing，用于降低普通 Laplacian 平滑的收缩和表面漂移。
- 研究特征保持细分，支持 sharp edge / crease / boundary feature 标记，避免细分和平滑抹掉关键几何特征。
- 改进块感知细分调度，根据 CPU 内存、GPU 显存、block 大小和 pipeline depth 自动调度，降低峰值内存并提升吞吐。
- 继续优化大网格精确剖切交互速度，必要时引入块/分片级剖切缓存，进一步降低全局 face-incidence 和 GPU clipper 的构建压力。
- 进一步并行化或 GPU 化多块 global id 生成。
- 降低多级细分中大网格 raw block 构建和文本读取成本。
- 增加二进制缓存或内存复用，避免重复文本解析和大规模重组。
- 根据目标机器显存和 CPU 内存，把自动分块阈值做成应用侧配置。
