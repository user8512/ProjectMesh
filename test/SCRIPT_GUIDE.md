# ProjectMesh 脚本文件指南

以下命令均从仓库根目录执行。测试和实验脚本默认使用 `build` 目录下的 Release 版本。首次运行可由脚本配置 CMake 并编译。已有对应可执行文件时，可以加 `--skip-build`。构建环境见[项目构建说明](../README.md#构建)。

## 论文实验

系统操作见 [README 的质量分析与对比](../README.md#质量分析与对比)，开发方向见[后续开发计划](../README.md#后续开发计划)。

- `run_mesh_validation.py` 支持用 `--stream-limit` 限制流式细分任务数，并输出冗余率与负载均衡度。
- `run_quality_study.py` 使用已编译的 Release 可执行文件，需要 NumPy，输出逐指标数值对照、直方图、父子及同拓扑配对统计和新增低质单元坐标。
- `run_quality_response.py` 使用同一查看器构建回放同步与异步操作，按步骤核对结果并汇总最长帧和结果等待时间。

### 质量变化着色回归

使用 Release 构建，以下最后一条命令中的 `child.mesh` 换成与输入配套的一次细分结果，可使用 `run_quality_response.py` 细分回放目录内的文件。查看器只检查单元数量关系，需确保父子编号对应。

~~~powershell
cmake --build build --config Release --target meshblock_viewer quality_queue_test --parallel 6
ctest --test-dir build -C Release --output-on-failure
build\Release\meshblock_viewer.exe input\cow.mesh --clip-compute-smoke
build\Release\meshblock_viewer.exe input\cow.mesh --quality-benchmark-subdivision child.mesh --quality-change-smoke
~~~

队列测试覆盖差值方向、阈值相等、非有限值、父区域映射与撤销。剖切测试读取 GPU 顶点颜色并与普通表面配色比较。最后一条命令依次切换父区域变化、仅新增低质和当前质量。输出 `NEW_LOW,新增低质子单元数,去重父区域数`，使用归一化 Jacobian 阈值 0.5。可追加 `--quality-sync`。该回放仅作功能检查。

### 质量分析同步与异步对照

默认异步。使用同一 Release 构建，基线仅增加 `--quality-sync`。手动查看时可加 `--quality-trace`，每次提交成功后向控制台输出一行 QUALITY 记录。

```powershell
cmake --build build --config Release --target meshblock_viewer meshblock_test --parallel 6
python -B test/run_viewer.py cow.mesh --skip-build --quality-trace
python -B test/run_viewer.py cow.mesh --skip-build --quality-sync --quality-trace
python -B test/run_quality_response.py cow.mesh --repeat 3
python -B test/run_quality_response.py input/original/bunny.mesh --subdivide --repeat 5
```

自动回放每轮分别启动同步、异步两个独立进程，偶数轮反转顺序。需要图形桌面，保持窗口可见，不要操作相机、窗口或控件。默认 1280×800、交换间隔 1，不读写个人 ImGui 布局。固定显示器刷新率、电源策略与其他 GPU 负载。每次启动先绘制 12 帧再请求，操作之间间隔 6 帧。

| 步骤 | 请求 | 原值缓存 |
|---|---|---|
| 1 | 首次归一化 Jacobian 着色 | 未命中，可能含 CUDA 初始化 |
| 2 | 重复同指标着色 | 命中，两模式均直接提交 |
| 3 | 切换到偏斜度 | 未命中 |
| 4 | 偏斜度直方图，阈值 0.5 | 命中，重新统计 |
| 5 | 父子归一化 Jacobian 对比，阈值 0.5 | 仅子网格命中 |
| 6 | 重复父子对比 | 父子均命中，重新统计 |

默认只执行前四步。`--subdivide` 用 CLI 指定 32 块并细分一次，保留 child.mesh，各进程读取相同父子文件，前四步针对子网格。这样可避免每轮重新生成子网格带来的阈值附近计数差异。准备、加载和表面初始化不纳入请求计时。对大模型先评估八倍单元数量的内存和磁盘开销。

每次运行在 `output/quality_response` 下新建目录。raw.csv 包含各轮数据，metric 的 1、2、3 分别对应归一化 Jacobian、长宽比、偏斜度。cached 表示所需原值全部命中。queue_ms 为排队至开始执行，compute_ms 含必要的质量计算与连接检查，stats_ms 为统计耗时。submit_ms 从请求计至主线程完成提交，present_ms 从请求计至提交帧的 glfwSwapBuffers 返回，不等同于物理显示延迟。longest_frame_ms 是请求帧到提交帧之间最慢一帧的墙钟时间，含交换等待。所有时间单位均为毫秒。

脚本核对步骤、单元数、缓存状态、当前指标均值、直方图低质数和新增低质父区域数，摘要不一致则停止汇总。完整数组数值对照另用 run_quality_study.py。summary.csv 按步骤报告中位数、最近秩 P95、最大值。ratio = 同步中位数 / 异步中位数，大于 1 表示该项耗时下降。分别报告最长帧和结果等待倍率，不把最长帧改善写成算法加速。短任务可能因等待下一帧而增加延迟，少量复跑的 P95 往往就是最大值。

### 异步稳定性与筛选回放

```powershell
cmake -S . -B build -DPROJECTMESH_BUILD_VIEWER=ON
cmake --build build --config Release --target quality_queue_test meshblock_viewer meshblock_test --parallel 6
ctest --test-dir build -C Release -R viewer_quality_queue --repeat until-fail:10 --output-on-failure
build/Release/meshblock_viewer.exe input/cow.mesh --clip-compute-smoke
python -B test/run_quality_response.py cow.mesh --subdivide --filters --repeat 3
python -B test/run_quality_response.py input/original/bunny.mesh --filters --profile --repeat 1
```

CTest 使用自动生成的六面体网格和真实 CUDA 指标计算，可在没有图形窗口的环境运行。它会在结果提交前追加请求、切换文档或销毁任务队列，检查原值和着色数组、阈值标记、直方图分箱、父子关系及同拓扑配对。还覆盖撤销后重做同名同级别操作、错误连接、过期异常和重试。测试直接调用文档和调度接口，未模拟系统文件选择器或真实鼠标事件。

`--filters` 在原序列末尾追加偏斜度阈值 0.50、0.35、0.65 三次筛选。每步等待上一步显示完成。第一步包括完整面表构建和剖切资源初始化，后两步复用已创建的资源。脚本核对 0.50 的显示单元数与直方图低质数、三次计数的单调性、跨模式的单元和暴露面数量。连续输入时的请求合并由 CTest 单独检查。大模型先检查内存和显存预算。

raw.csv 的 prepare_ms 记录用于渲染的 CPU 数据准备，commit_ms 记录主线程取到结果后的提交耗时。threshold 为实际阈值，visible_cells 与 visible_faces 为结果帧的显示单元和暴露面计数。stats_ms 包含相应步骤的阈值标记或统计计算。以上分段不应另加到端到端时间上。

性能主表建议关闭 `--profile`，另跑相同输入和操作序列采集资源数据。启用时会在提交帧插入 GL 时间戳，最后一帧结束后统一读取。raw.csv 增加以下数值，未发生的步骤留空。

| 字段 | GL 时间戳区间，单位 ms |
|---|---|
| gl_source_ms | 首次创建剖切网格的存储缓冲 |
| gl_upload_ms | 表面缓冲更新或筛选时的质量值、单元标记与计数器更新 |
| gl_compute_ms | 可见性判断、暴露面计数与生成，含计数回读和输出缓冲分配之间的等待 |
| gl_draw_ms | 结果帧的三维场景绘制，不含 ImGui 和交换缓冲 |

GL 时间戳反映命令间的时间，可能包含主机提交间隔和驱动等待，不代表纯内核耗时。resources.csv 按整个查看器进程记录工作集和显存，包含加载与初始化。复用 run_full_pipeline 的采样器，每轮查询结束后等待 0.1 秒，实际频率受 nvidia-smi 耗时影响。gpu_memory_source 为 per-process 时使用进程采样，为 total-device-delta 时是整机设备相对启动前的增量，可能受其他进程影响。缺失值留空，样本过少时不要作峰值结论。

## 按目的选择

| 要做什么 | 脚本 |
| --- | --- |
| 打开查看器或检查表面提取 | [run_viewer.py](#run_viewerpy) |
| 统计网格的顶点、边、面和单元 | [mesh_stats.py](#mesh_statspy) |
| 执行单级或多级 CC 体细分，或导出分块网格 | [run_full_pipeline.py](#run_full_pipelinepy) |
| 对比单块和多块细分或 Laplacian 平滑的阶段耗时、内存和显存 | [run_mesh_performance_breakdown.py](#run_mesh_performance_breakdownpy) |
| 验证单块和多块的细分、平滑或 CAE 优化结果是否一致，并测量不同块数的效率 | [run_mesh_validation.py](#run_mesh_validationpy) |
| 查看分块及各块的核心区与 ribbon | [visualize_blocks.py](#visualize_blockspy) |

## 通用参数

- **构建**。调用 C++ 可执行文件的脚本均支持 `--build-dir DIR`、`--config Release|Debug` 和 `--skip-build`。CUDA 测试目标是 `meshblock_test`，查看器目标是 `meshblock_viewer`。
- **自动分块**。接受 `auto` 的参数使用 `--target-cells-per-block N` 作为目标块大小，默认 `200000`。若网格单元数未超过脚本的单块阈值，就走单块路径；阈值设为 `0` 后按目标块大小决定分块。传入具体块数则显式指定。自动策略的阈值参数名和默认值见各脚本说明。
- **内存采样**。支持 `--profile-memory` 的脚本通过 `--memory-sample-interval SECONDS` 设置采样间隔，默认 `0.5` 秒。细分耗时分解脚本默认开启采样，间隔为 `0.1` 秒。Windows 下的进程显存数据取决于驱动提供的计数器，详见[内存和显存监控](#内存和显存监控)。
- **输出与帮助**。每个脚本都支持 `--help`。复跑使用固定输出目录的实验时，日志和结果可能被覆盖。需要保留多次结果时，给每次运行指定不同的输出目录。

## 查看器和网格工具

### `run_viewer.py`

编译并启动 OpenGL 网格查看器。未传入网格时打开空工作台，可在界面导入。仅传文件名时也会在 `input/` 下查找。

```powershell
python test/run_viewer.py cow.mesh
python test/run_viewer.py cow.mesh --extract-only --skip-build
```

除通用构建参数外，`--extract-only` 只加载网格并检查边界面提取，需要提供输入网格。GPU 剖切等冒烟测试的命令见[查看器说明](../README.md#opengl-查看器--mesh-工作台)。

### `mesh_stats.py`

读取 `.mesh` 文件并统计顶点、唯一边、唯一面和六面体单元数。唯一边和唯一面按顶点编号去重。只需要 Python。参数为一个网格路径或 `input/` 下的文件名，结果输出到终端。

```powershell
python test/mesh_stats.py cow.mesh
```

## 细分与分块性能

### `run_full_pipeline.py`

读取网格并执行单级或多级 CC 体细分。连续细分时，每一级以上一级的结果为输入。可选输出原网格、最后一级细分网格和初始输入的带标签分块，也可以在输入网格上独立跑 Laplacian 平滑。

```powershell
python test/run_full_pipeline.py input/cow.mesh --write-subdiv
python test/run_full_pipeline.py input/cow.mesh --subdivision-levels 2 --profile-memory
python test/run_full_pipeline.py input/cow.mesh --write-blocks -k 4
python test/run_full_pipeline.py input/cow.mesh --no-profile-subdiv --profile-smooth
```

- `-k N` 或 `--clusters N` 指定块数，默认 `auto`。自动模式支持 `--target-cells-per-block` 和 `--single-block-max-cells`，后者默认 `2000000`。
- `--subdivision-levels N` 默认 `1`。终端和 `summary.json` 都会列出每一级的细分耗时。
- `--write-source`、`--write-subdiv` 和 `--write-blocks` 分别写出 `source.mesh`、`after_subdiv.mesh` 和 `blocks/`。细分默认计时，网格文件按需生成。`--no-subdiv-output` 明确禁止写出细分结果。
- `--no-profile-subdiv` 关闭默认细分。需要跳过细分时，同时省略 `--write-subdiv`。`--profile-subdiv` 是保留的兼容参数。`--cluster-only` 只测构建分块的耗时。
- `--profile-smooth` 执行平滑计时。`--write-smooth` 执行平滑并写出 `after_smooth.mesh`。`--smooth-iterations N` 默认 `1`，`--smooth-lambda X` 默认 `0.5`，`--smooth-move-boundary` 允许移动外表面顶点。
- 支持通用构建和内存采样参数。`--output-root DIR` 可覆盖默认目录。单级默认写入 `output/<网格名>/`，多级默认写入 `output/<网格名>_levels_<N>/`。两者都包含 `pipeline.log`、`timing_detail.txt` 和 `summary.json`。`--keep-output` 跳过脚本的运行前清理，重新生成的文件仍可能覆盖同名文件。

### `run_mesh_performance_breakdown.py`

对同一个网格分别运行单块和多块配置。两种算法都输出逐轮日志、各阶段耗时、内存和显存采样、相对单块的加速比，以及同口径下的显存变化。

```powershell
python test/run_mesh_performance_breakdown.py cow.mesh --blocked-clusters 4 --repeat 3
python test/run_mesh_performance_breakdown.py cow.mesh --algorithm laplacian --blocked-clusters 4 --smooth-iterations 3 --repeat 3
```

- `--algorithm subdivision|laplacian` 默认 `subdivision`。细分阶段包含聚类、拓扑构建、CUDA 计算和合并。平滑阶段包含边界构建、块结构构建、顶点平滑和合并。
- `--blocked-clusters N|auto` 在细分模式默认 `auto`，平滑模式默认 `32`。自适应模式支持 `--target-cells-per-block` 和 `--single-block-max-cells`（别名 `--blocked-single-block-max-cells`），默认单块阈值为 `0`。小网格可显式指定多个块。
- `--repeat N` 默认 `1`。`--no-profile-memory` 关闭默认启用的内存采样，`--memory-sample-interval SECONDS` 默认 `0.1`。只有一次采样的运行仍留在逐轮明细里，但不会进入内存峰值汇总。
- 平滑可设 `--smooth-iterations N`（默认 `1`）、`--smooth-lambda X`（默认 `0.5`）和 `--smooth-move-boundary`（默认固定边界）。`--write-smooth` 会单独导出每组的 `after_smooth.mesh`，导出运行不计入采样和计时。
- 支持通用构建参数。`--output-root DIR` 可覆盖默认目录 `output/reviewer_<算法>_breakdown/<网格名>/`。报告包括 `component_breakdown.csv`、`.json` 和 `.txt`。

### `run_mesh_validation.py`

以单块为基线，逐个测试指定的多块配置。计时运行不写网格，单独运行正确性检查。细分按父子单元顺序匹配拓扑，允许输出使用不同的全局顶点编号。Laplacian 平滑和 CAE 优化要求输出与输入的单元连接关系相同，按原顶点编号比较坐标。固定边界时还会核对边界顶点相对于输入的位移，使用相同的坐标容差。运行时显存不足会记录该配置并继续测试其余配置。

```powershell
python test/run_mesh_validation.py
python test/run_mesh_validation.py cow.mesh input/original/BU.mesh --clusters 4 16 32 --repeat 5
python test/run_mesh_validation.py cow.mesh --algorithm laplacian --clusters 4 32 --iterations 3
python test/run_mesh_validation.py cow.mesh --algorithm cae --clusters 4 32 --iterations 3
```

- 位置参数可传多个网格。默认使用 `cow.mesh` 和 `input/original/good-bracket_1.hh.sat.mesh`。`--clusters 4 16 32` 设置待比较的多块配置，单块基线自动加入。`--repeat N` 默认 `3`。
- `--algorithm subdivision|laplacian|cae` 默认 `subdivision`，执行一级 CC 体细分。平滑和优化可设 `--iterations N`（默认 `1`）、`--lambda X`（默认 `0.5`）和 `--move-boundary`（默认固定边界）。
- `--absolute-tolerance X` 和 `--relative-tolerance X` 均默认 `1e-6`。坐标误差的判定上限是绝对容差加上相对容差乘以包围盒对角线长度。细分使用单块输出的包围盒，平滑和优化使用输入网格的包围盒。
- 正确性检查默认不限规模。可手动通过 `--max-correctness-cells N` 限制参与校验的输出单元数，`0` 表示不限。`--skip-correctness` 仅计时和检查输出规模。大模型若单块运行失败，报告会注明无法执行基线对比。
- `--no-profile-memory` 禁用默认启用的采样。`--memory-sample-interval SECONDS` 默认 `0.1`，最小 `0.05`。汇总排除只有一次采样的运行，以及未观测到显存占用或增量的运行。只有显存采样口径一致时才计算相对降幅。
- 支持通用构建参数。默认按 `output/<网格名>/<参数设置>/` 写出，例如 `output/cow/细分验证_块数1-4-16-32_每组3次_Release_内存采样100毫秒_校验不限规模/`。非默认坐标容差也会写入名称。配置需要缩写或使用自定义构建目录时，附加短标识。同一组参数重新执行时会追加 `_02`、`_03` 等后缀。`--output-dir DIR` 可指定其他输出根目录。
- 先读 `report.json`。它用中文列出结论、各块数的正确性和关键指标。耗时或显存相对单块的变化为正表示增加，为负表示减少。逐轮数据、完整汇总 CSV、JSON 和日志放在同级的 `details/` 中。单块容量不足或因规模上限跳过正确性检查时，报告为「部分完成」。计算报错或正确性不通过时，报告为「失败」，进程返回非零。


## 分块可视化

### `visualize_blocks.py`

用 NumPy 和 PyVista 显示 `run_full_pipeline.py --write-blocks` 生成的分块网格和 core/ribbon 标签。默认仅显示全局分块图。

```powershell
python test/visualize_blocks.py cow
python test/visualize_blocks.py output/cow/blocks --show-blocks --block 1 --save output/cow/block_1.png
```

- 位置参数 `target` 可以是结果目录名、结果目录路径或 `blocks/` 路径。`--blocks-dir DIR` 显式指定分块文件所在目录。`--prefix PREFIX` 默认 `block`。
- `--show-blocks` 显示各块，`--block N` 限定单个编号，`--no-global` 跳过全局图，`--show-edges` 显示边线。
- `--save PATH` 保存截图。输出多张图时可传目录，单块截图可传 PNG 路径。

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
- `subdivide mesh`：C++ 中从进入 `Mesh::catmullClarkSubdivideGpu()` 到返回结果 `Mesh` 的时间。
- `compute cell centroids`：仅当单次细分实际处理多个块时打印，记录 AABB 分块前由 CUDA 计算单元体心的耗时。
- `AABB clustering`：仅当单次细分实际处理多个 block 时打印；表示基于 centroid 生成 AABB partition / cluster label 的单线程时间。
- `build block structures`：仅当单次细分实际处理多个 block 时打印；从 core cell lists 构建、CSR vertex-cell 邻接到所有 ready-to-compute `MeshBlock` 构建完成的 wall time。当前每个 `MeshBlock` ready 时已完成局部 TCSR/TCSC 构建，并会立即进入 GPU streaming 细分队列。
- `cluster only`：仅在 `--cluster-only` 模式下打印，表示从进入 `buildClusteredRawMeshBlocks()` 到得到全部 raw blocks 的 wall time；这个模式不会写 blocks 或执行细分。
- `user compute wall`：Python 测量整个 `meshblock_test.exe` 子进程的运行时间，并扣除已记录的网格和分块文件写出时间。

因此这些字段不能直接相加。通常：

```text
user compute wall ~= read mesh + build global ids + subdivide mesh + small overhead
subdivide mesh    包含 compute cell centroids / AABB clustering / build block structures
```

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
- `compute cell centroids`：AABB 聚类前使用 CUDA 计算单元体心的 wall time。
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

### 逐级细分耗时

终端显示每一级在 C++ 中测得的细分耗时：

```text
subdivision level 1: 115.297 ms
```

`summary.json` 的 `level_timings` 用 `level` 和 `subdivision_ms` 保存级数和耗时。各级的阶段分解见 `timing_detail.txt`。整个子进程的 `user compute wall` 仍在总计时中单独列出。

### 内存和显存监控

`run_full_pipeline.py` 的单级与多级模式均支持外部采样：

```powershell
python test\run_full_pipeline.py input\cow_subdiv_4.mesh --profile-memory --no-subdiv-output
python test\run_full_pipeline.py input\cow.mesh --subdivision-levels 5 --profile-memory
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
