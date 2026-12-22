# ProjectMesh

`dev` 分支要求 CUDA 和支持 CUDA 的 NVIDIA GPU。原有 CPU 计算路径保存在 `CPU` 分支。

ProjectMesh 是面向六面体网格的 C++/CUDA 几何处理与质量评估系统。命令行程序用于批量处理和验证，OpenGL 工作台用于编辑、比较和观察网格。两者共享网格、几何算子及 CUDA 质量计算模块。完整网格保存点坐标和六面体顶点索引，计算阶段按需构建分块、`MeshBlock` 和 TCSR/TCSC。

[构建](#构建) · [工作台操作](#opengl-查看器--mesh-工作台) · [质量分析与对比](#质量分析与对比) · [交互性能验证](#交互性能验证) · [脚本指南](test/SCRIPT_GUIDE.md)

当前点坐标统一使用 `Vec3 = Eigen::Vector3f`，即每个顶点为 `3 * float`，用于降低大规模网格的主机/GPU 内存占用。

当前主流程：

1. 读取 MEDIT `.mesh` 文件中的 `Vertices` 和 `Hexahedra`。
2. 在 `Mesh` 中保存全局 `verts + hexes`。
3. 执行 Catmull-Clark 体细分时，优先使用指定块数。自动模式按当前级别的单元数选择单块或多块。工作台默认显式指定 32 块。
4. 单块基线直接从全局 `verts + hexes` 构建一个计算用 `MeshBlock` 并细分，跳过聚类、raw block 包装、ribbon 和全局 id 合并。
5. 多块路径按单元重心递归划分，给每个核心块补充所有与其共享顶点的邻居，再逐块构建 TCSR/TCSC、细分和合并。
6. 输出新的全局 `verts + hexes`，可选写回 `.mesh`。

## 当前能力

- 支持 MEDIT 风格 `.mesh` 读写。
- 支持六面体体网格 Catmull-Clark 体细分。
- 支持 CUDA 路径，加速体心计算、局部 TCSR/TCSC 构建、单个 `MeshBlock` 上的细分点计算和子 hex 生成。
- 支持 OpenGL/ImGui Mesh 工作台：导入 `.mesh`、导出当前网格、对当前网格执行 CC 体细分、Laplacian 平滑和 CAE 质量优化，并在 GUI 中刷新显示。
- 支持轻量工作台文档状态层：维护当前网格、文件路径、细分级别和一次操作前快照，用于导入、CC 体细分、Laplacian 平滑、CAE 优化等编辑操作的单步回退。
- Viewer 中的 Scaled Jacobian、Aspect Ratio 和 Skewness 均由 CUDA 计算，可用于表面着色、剖切着色和阈值过滤。
- 工作台默认在后台计算质量指标、阈值标记、全网格直方图和操作前后配对统计。可组合使用视角剖切、逐层剥离与质量阈值，并叠加奇异图和透明外壳观察内部结构。
- Laplacian 体网格平滑由 CUDA 执行，GUI 默认执行 1 次迭代。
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

`MeshBlock` 在 CUDA 上生成 top-down TCSR（`edgeVerts`、`faceEdges`、`cellFaces`），再通过 count + prefix-sum + scatter 转置构建 bottom-up TCSC（`vertEdges`、`edgeFaces`、`faceCells`）和表面标记。CC 细分直接复用设备侧拓扑。多块合并在主机上使用轻量 TCSR 和 `faceOnSurf` 做全局编号映射。普通块构建接口可将完整拓扑拷回主机。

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
    MeshSmoothingCuda.cu         # Laplacian 平滑和 CAE 局部试移
    MeshBlock.cpp                # MeshBlock/TCSR/TCSC 构建
  Clustering/include/
    clustering.h                 # AABB 聚类和 RawMeshBlock 接口
  Clustering/src/
    clustering.cpp               # AABB 分块、ribbon 构建、RawMeshBlock 构建
  CCSubdiv/include/
    MeshBlockSubdivision.h       # CUDA CC 体细分接口
    *Cuda.cuh                    # CUDA 声明
  CCSubdiv/src/
    MeshBlockSubdivision.cpp     # CUDA CC 体细分接口实现
    *Cuda.cu                     # CUDA 加速实现
  Workbench/include/
    MeshDocument.h               # 当前 Mesh 文档状态和单步回退
  Workbench/src/
    MeshDocument.cpp             # MeshDocument 状态替换和回退实现
  Quality/include/
    MeshQuality.h                 # hex 质量指标接口
    MeshQualityCuda.cuh           # CUDA 质量计算声明
    QualityStatistics.h           # 直方图及配对统计接口
  Quality/src/
    MeshQualityCuda.cu            # CUDA quality 指标计算
    QualityStatistics.cpp         # 直方图、父子及同拓扑质量对比
  Viewer/include/
    ViewerRender.h               # 查看器渲染网格和剖切 API
    QualityQueue.h               # 质量请求和结果类型
  Viewer/src/
    ViewerApp.cpp                # 可执行入口、窗口、ImGui、相机和绘制循环
    ViewerRender.cpp             # 表面提取、GPU 剖切和 OpenGL 缓冲
    QualityQueue.cpp             # 后台调度、缓存和结果有效性检查

test.cpp                         # meshblock_test 的命令行入口，供批量测试和性能脚本调用
test/                            # 查看器启动、网格工具和实验脚本，详见 SCRIPT_GUIDE.md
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

默认构建目录为 `build`。以下命令适用于 Visual Studio 2019 和安装在 `D:\CUDA` 的 CUDA Toolkit。

```powershell
cmake -S . -B build -G "Visual Studio 16 2019" -A x64 -T cuda="D:\CUDA" `
  -DCUDAToolkit_ROOT="D:\CUDA" `
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release
```

只需构建命令行程序时，可在配置命令中加上 `-DPROJECTMESH_BUILD_VIEWER=OFF`。

## OpenGL 查看器 / Mesh 工作台

`ViewerApp` 接收操作并在主线程更新界面和 OpenGL 资源。`QualityQueue` 负责质量任务、缓存与结果校验。`ViewerRender` 负责表面提取、剖切、剥离、奇异图和渲染缓冲。

`meshblock_viewer` 是当前的基础 Mesh 操作应用。程序通过 `meshblock::workbench::MeshDocument` 维护一个“当前网格” `meshblock::Mesh` 作为唯一数据源，同时记录当前文件路径、细分级别和最近一次可回退操作前的快照；OpenGL 顶点缓冲、可见 cell 缓存和剖切结果都只是从当前网格派生出来的渲染缓存。导入新网格、细分完成或执行 撤销 后，当前网格会被替换，GUI 展示也会同步重建。

运行示例：

```powershell
python test\run_viewer.py cow.mesh
```

也可以不传网格文件，直接打开空工作台，再点击 `导入`：

```powershell
python test\run_viewer.py
```

常用参数：

- 位置参数 `mesh` 可选；省略时打开空 GUI，`--extract-only` 和 smoke 模式仍需要传入 mesh。
- `--build-dir`：覆盖构建目录，默认为 `build`。
- `--skip-build`：跳过 CMake 配置和构建，直接运行已有查看器。
- `--quality-sync` 仅用于同步对照。普通启动默认异步，GUI 中无需切换开关。
- `--quality-trace` 在控制台输出成功提交的质量请求计时，可配合任一模式使用。
- `--extract-only`：不创建窗口，只加载 mesh 并验证渲染边界面提取，适合命令行冒烟测试；该模式不会测试 GUI 按钮。

`--extract-only` 示例：

```powershell
python test\run_viewer.py cow.mesh --extract-only
```

当前查看器支持：

- `导入`：弹出 Windows 文件选择窗口，读取 `.mesh` 并覆盖为当前网格。
- `导出`：弹出 Windows 保存窗口，把当前网格写出为 `.mesh`；未输入扩展名时自动补 `.mesh`。
- `CC 体细分`：在后台 worker 中对当前网格执行一次 `Mesh::catmullClarkSubdivideGpuWithBoundary()`，UI 线程保持响应。GUI 默认使用 `分块数 = 32` 的显式分块数。细分过程中状态栏显示 `正在细分…`，并暂时禁用会修改文档或剖切缓存的操作；细分成功后结果覆盖为当前网格，保留当前观察角度并在 UI 线程重建渲染缓存。
- `Laplacian 平滑`：在后台 worker 中对当前体网格执行 1 次 Laplacian 平滑，默认 `lambda = 0.5`。该操作保持 cell 拓扑不变，只更新顶点坐标；GUI 使用当前 `分块数` 分块参数，并把结果覆盖为当前网格。
- `CAE 优化`：在后台 worker 中使用 CUDA 执行 1 次保守质量优化。它以 Laplacian 位移作为候选移动，使用 incident hex 的最小 Scaled Jacobian 做接受准则；若候选移动没有改善局部最差 Scaled Jacobian 或会造成非正质量，则拒绝或回退步长。该操作保持 cell 拓扑不变。
- `分块数`：GUI 中的块数输入框，默认 `32`。导入网格和点击 `CC 体细分`、`Laplacian 平滑`、`CAE 优化` 前都会把该值写入当前 `Mesh` 的 `ClusteringParams`；设为 `1` 可测试单块 direct baseline，设为更大值可测试多块流水线。
- `平滑外表面`：控制 Laplacian/CAE 是否移动外表面顶点。关闭时固定表面，只优化内部顶点；开启时表面也参与移动。
- `撤销`：回退到最近一次导入、CC 体细分、Laplacian 平滑或 CAE 优化前的 `MeshDocument` 状态，随后重建查看器渲染缓存。
- 外表面着色渲染。
- 边界线框叠加显示。
- 鼠标左键旋转网格，中键平移视图，右键缩放，滚轮缩放。
- ImGui 面板显示顶点数、hex 数、可见 cell/face 数，并可切换表面/线框显示、调整线宽和颜色。
- 视角剖面：`视角剖切` 根据当前视角方向启用裁剪，`剖切位置` 沿视线方向推进平面，只保留完全在平面前方的 hex，并显示被裁开的内部暴露面。
- 勾选 `逐层剥离`，按共享面距离从边界向内隐藏单元。可调整 `外壳不透明度`，保留原始轮廓作为空间参照。
- 勾选 `奇异高亮`，通过 `奇异类型` 选择边和节点。分类基于完整网格，剥离改变遮挡关系。奇异边不能直接判为低质量区域。

### 质量分析与对比

1. 勾选 `质量分析`，选择 `归一化 Jacobian`、`长宽比` 或 `偏斜度`。界面显示计算状态，同一网格的同一指标可复用缓存。
2. 打开 `质量直方图` 查看全网格分布、低质量占比和退化计数。剖切或筛选后，直方图仍统计全网格。直方图计算失败时可点击 `重试`。
3. 勾选 `质量阈值` 定位当前低质单元。归一化 Jacobian 保留小于阈值的单元，长宽比和偏斜度保留大于阈值的单元。等于阈值算达标。连续修改时，工作台保留已应用的着色和筛选结果，待最新请求完成后一起更新。
4. 完成一次几何处理后，按下表打开对比窗口。选择指标和阈值，再点击窗口中的比较按钮。更改对比参数后需重新点击比较。

| 最近操作 | 窗口与操作 | 配对方式与结果 |
|---|---|---|
| CC 体细分 | `细分质量对比` → `比较父子单元质量` | 每个父单元对应八个直接子单元。显示父单元、全部子单元和最差子单元的分布，以及每个父区域中低质子单元的数量和质量差值。 |
| Laplacian 平滑、CAE 优化 | `平滑/优化前后质量对比` → `比较前后质量` | 检查连接关系一致后按单元编号配对，显示处理前后分布与逐单元差值。 |

差值图中正值表示改善，负值表示劣化。对比只覆盖最近一次受支持的编辑。导入、撤销或再次编辑后，过期结果不会覆盖新网格。在对比窗口点 `质量变化着色`（细分时为 `父区域质量变化着色`）或 `仅新增低质`，即可把所选指标映射到三维网格。也可以在 `质量分析` 中选择指标，再通过 `着色` 切换模式。

- **当前质量** 沿用原指标图例。普通质量直方图和最小值、平均值始终统计当前全网格。
- **质量变化** 用蓝色表示改善、红色表示劣化、白色表示零变化，紫色表示差值非有限。图例按全网格最大绝对有限差值对称取值，全零或无有限差值时范围为 ±1。颜色强度采用平方根映射，便于观察较小变化。平滑和优化逐单元着色，细分时同一父区域的八个子单元共用父单元到最差子单元的差值。勾选 `质量阈值` 可按处理后的指标原值筛选。
- **仅新增低质** 保留变化配色，只显示操作前达标、操作后越过阈值的单元。细分时逐个判断子单元，父单元已低质的区域不计入。等于阈值算达标。对比窗口的按钮采用点击时的参数，之后可在主面板调整阈值。
- 三种模式都可以叠加剖切、拓扑剥离和奇异高亮。剖切与剥离会进一步减少显示单元数。选择 `当前质量` 可退出变化显示。

细分窗口将新增低质父区域数除以**全部父单元数**。实验脚本 `run_quality_study.py` 的 `r_new` 使用**处理前达标的父单元数**作为分母，分母为零时留空。两项比例回答不同问题。

质量指标说明：

- Scaled Jacobian 对每个 hex 独立计算 8 个角点的归一化 Jacobian，并取最小值作为该 cell 的质量值。取值通常在 `[-1, 1]`：`1` 接近规则正交单元，`0` 表示退化，负值表示局部翻转或反向。
- Aspect Ratio 使用单元边长比例衡量拉伸，越接近 `1` 越好；Skewness 衡量角度/形状偏斜，越接近 `0` 越好。
- 三项逐单元质量指标由 CUDA kernel 计算。主机汇总质量统计。
- 角点 Jacobian 为正不能保证整个单元处处有效。CAE 的局部试移也不能保证并行更新后所有单元都改善，应重新评估处理后的网格。
- Viewer 使用 Parula-like 色带显示质量显示值：好质量接近蓝色，差质量接近黄色；负 Scaled Jacobian 用紫色标记。Aspect Ratio 和 Skewness 会先转换为“越大越好”的显示分数，但阈值过滤始终使用 raw metric。
- CUDA 计算的质量值用于剖切面着色。启用 `质量阈值` 后，GPU 也会根据筛选掩码生成可见面，支持与视角剖切同时使用。

`剖切位置` 可用滑块交互调整。需要精确放置时，可以编辑 `精确位置`，然后点击 `应用`；单独编辑数值输入框不会更新剖切平面，因此大网格不会在每输入一位数字时重新计算剖切。

大网格显示说明：

- GUI `CC 体细分` 现在使用 `Mesh::catmullClarkSubdivideGpuWithBoundary()`。核心细分会同时返回新的 `Mesh` 和细分后的边界四边形面，因此细分后的普通显示不再需要扫描所有 hex face 来重新发现外表面。
- `buildRenderSourceFromBoundaryFaces()` 直接根据这些边界面构建普通表面渲染缓存，并且只复制/重映射边界顶点。这让大网格 GUI 细分后的普通显示成本与可见边界规模相关，而不是与总体 cell 数相关。
- GUI 细分计时会写入启动目录下的 `output/subdiv_log/gui_subdiv_<timestamp>.log`。日志包含细分计时，以及 `Viewer post-subdiv` 中表面源构建、渲染网格生成、OpenGL 上传和查看器缓存重建总耗时；写日志本身保留，但不再向终端打印日志路径。
- 首次通过质量阈值启用筛选时，后台构建完整面邻接表并整理上传数组，主线程负责 OpenGL 资源创建和上传。直接开启视角剖切仍可能在主线程构建面表。后续剖切复用面表以及未变化的质量值与掩码，仍需重新判定单元、提取暴露面。可处理规模受显存、OpenGL 存储缓冲区和索引上限约束。
- 边界细分显示冒烟测试：

```powershell
build\Release\meshblock_viewer.exe input\cow.mesh --subdiv-extract-smoke
```

为降低细分的峰值内存，查看器在执行 `CC 体细分` 前会释放可重建的主机表面缓存和 GPU 剖切缓存，并保留用于预览的 GPU 网格缓冲。细分在后台 worker 中运行，OpenGL 和 ImGui 资源仍由 UI 线程管理。

GPU 剖切冒烟测试：

```powershell
build\Release\meshblock_viewer.exe input\cow.mesh --clip-compute-smoke
```

## 交互性能验证

使用同一 Release 构建和输入，比较默认异步与 `--quality-sync` 同步模式。先运行队列回归，再在图形桌面上自动回放。回放期间保持窗口可见，不要操作相机或控件。

```powershell
cmake --build build --config Release --target meshblock_viewer meshblock_test quality_queue_test --parallel 6
ctest --test-dir build -C Release -R viewer_quality_queue --output-on-failure
python -B test/run_quality_response.py cow.mesh --subdivide --filters --repeat 3
python -B test/run_quality_response.py cow.mesh --subdivide --filters --repeat 1 --profile
```

默认回放首次着色、缓存重看、切换指标和直方图。`--subdivide` 在计时前生成一份固定子网格，增加两次父子对比。子单元数量增至八倍，大模型先核对资源预算。`--filters` 增加首次筛选与两次阈值调整。建议将 `--profile` 的资源分析与常规计时分开运行。

每次运行在 `output/quality_response/` 下保存日志、`raw.csv` 和 `summary.csv`。开启采样时还会输出 `resources.csv` 和 OpenGL 时间戳。若 `gpu_memory_source` 为 `total-device-delta`，数值代表设备整体显存增量。

- `longest_frame_ms` 衡量一次请求期间最慢的一帧，反映界面卡顿。
- `present_ms` 从请求计至结果帧交换缓冲返回，反映结果等待时间。
- `ratio` 为该项同步中位数除以异步中位数。最长帧缩短时，结果仍可能晚一帧显示。该倍率不能作为 CUDA 算法的加速比。

## 常用脚本

- [启动查看器](#opengl-查看器--mesh-工作台)：`python test/run_viewer.py cow.mesh`。省略网格名可打开空工作台。
- 统计网格元素：`python test/mesh_stats.py cow.mesh`。
- 执行一次 CC 体细分并保存结果：`python test/run_full_pipeline.py input/cow.mesh --write-subdiv`。
- 分块结果和流水窗口对照可运行 `python -B test/run_mesh_validation.py cow.mesh --clusters 4 16 --stream-limit 2 --skip-build`。该脚本包含单块运行，大模型先检查资源预算。
- 质量指标与配对验证可运行 `python -B test/run_quality_study.py cow.mesh --clusters 4`，需要 NumPy。输出包含 CPU/CUDA 误差、分布、配对和新增低质量单元坐标。

多级细分、性能测试、质量对照实验及绘图脚本的运行方式与参数见 [ProjectMesh 脚本文件指南](test/SCRIPT_GUIDE.md)。

## C++ 用法

```cpp
#include "Mesh.h"

int main() {
    meshblock::Mesh mesh("input/cow.mesh");
    meshblock::Mesh subdivided = mesh.catmullClarkSubdivideGpu();
    subdivided.saveMeshFile("output/cow_after_subdiv.mesh");
}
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
meshblock::Mesh optimized = mesh.caeOptimizeGpu(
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
- 回退操作标签，例如 `Import`、`Subdiv`、`Laplacian` 或 `CAE_Optimize`。

`replaceCurrent()` 提交新状态并将旧状态移入单步撤销槽。`undo()` 恢复上一步状态并清空撤销槽。提交和撤销均推进 `revision()`，撤销回同一份网格时也能识别先前的请求。后台质量任务用 `snapshot()` 和 `previousSnapshot()` 共享只读数据，队列按文档修订号与请求序号校验结果。

## CUDA 使用位置

- 六面体单元的体心计算。
- `MeshBlock` TCSR/TCSC 连接关系构建。
- `MeshBlock` 上的 Catmull-Clark 点计算和 child hex 拓扑生成。
- Laplacian 平滑的逐顶点邻域平均，以及 CAE 优化的质量检查和步长回退。
- Scaled Jacobian、Aspect Ratio 和 Skewness 的逐单元计算。

## 运行时调参

可用环境变量：

- `PROJECTMESH_SINGLE_BLOCK_MAX_CELLS`：覆盖 auto 模式的单 block 阈值。
- `PROJECTMESH_DISABLE_SINGLE_BLOCK_FAST_PATH=1`：禁用单块快速路径。
- `PROJECTMESH_SUBDIV_PIPELINE_DEPTH`：覆盖使用有界队列的流水线深度。当前多块 CUDA 流式细分仍逐块提交任务，不受此变量限制。
- `PROJECTMESH_STREAM_LIMIT` 限制流式体细分已提交的块任务数量。0 保留默认调度，正数指定任务窗口上限。该值不能用来推断 CUDA stream 数量或实际并发度。
- `PROJECTMESH_TRACE_CLUSTERING=1`：向 stderr 打印 clustering 阶段细分计时。
- `PROJECTMESH_CLUSTER_BUILD_THREADS`：覆盖 raw block 并行组装的最大线程数；实际线程数还会受 block 数和 scratch 内存预算限制。
- `PROJECTMESH_CLUSTER_SCRATCH_MB`：限制 raw block 并行组装阶段线程本地 stamp/remap scratch 的总预算，默认 `512` MB。

## 当前限制

- 只支持六面体体单元。
- `.mesh` reader 只解析 `Vertices`、`Hexahedra`、`End` 和基础头字段。
- 输出仍为文本 `.mesh`，超大细分结果写盘会很慢；性能测试默认不写输出网格。
- 多块路径中 global edge/face/cell id 生成已作为预处理单独计时；block 构建已经改为 CSR vertex-cell 邻接、stamp 去重、dense local remap 和 per-cluster 并行 `MeshBlock`/TCSR/TCSC 构建。后续仍可继续优化该预处理和局部/全局 remap 的内存访问。

## 后续开发计划

质量变化着色已接入工作台，当前阶段以稳定性测试为主。后续可按拓扑层深、奇异边和分块交界分组统计，并开展分块粒度与流水调度对照。质量分析交互性能优化已阶段性完成，暂缓进一步开发。正式实验沿用现有同步与异步回放，分别报告最长帧和结果等待时间。

### 可选优化方向

- 通过分阶段计时定位细分瓶颈，关注全局编号预处理、分块与局部拓扑、局部到全局重映射、GPU 计算、下载与装配。
- 继续改进 CAE 质量优化目标函数，在 Scaled Jacobian 之外加入更完整的 Aspect Ratio、Skewness、体积保持和边界特征约束。
- 评估加入 Taubin 平滑、体积感知平滑或 Winslow/optimization-based smoothing，用于降低普通 Laplacian 平滑的收缩和表面漂移。
- 研究特征保持细分，支持 sharp edge / crease / boundary feature 标记，避免细分和平滑抹掉关键几何特征。
- 改进块感知细分调度，根据 CPU 内存、GPU 显存、block 大小和 pipeline depth 自动调度，降低峰值内存并提升吞吐。
- 进一步并行化或 GPU 化多块 global id 生成。
- 降低多级细分中大网格 raw block 构建和文本读取成本。
- 增加二进制缓存或内存复用，避免重复文本解析和大规模重组。
- 根据目标机器显存和 CPU 内存，把自动分块阈值做成应用侧配置。
