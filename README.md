# ProjectMesh

ProjectMesh 是一个基于 C++17 和 CUDA 的六面体网格处理与质量评估系统。通过 OpenGL 工作台，可以执行体细分、平滑和优化，观察网格内部结构，定位处理后质量下降的单元。命令行程序和 Python 脚本用于批量处理与实验验证。

[构建](#构建) · [工作台操作](#opengl-查看器--mesh-工作台) · [质量分析与对比](#质量分析与对比) · [分块计算](#分块计算) · [脚本指南](test/SCRIPT_GUIDE.md)

## 分支说明

- `main`：项目主版本。
- `dev`：用于后续功能开发与测试。
- `topology`：论文 *Topology-Aware Block-Partitioning for GPU Accelerated Volumetric Mesh Processing* 的代码存档。

## 构建

构建需要支持 CUDA 的 NVIDIA GPU、CUDA Toolkit、C++17 编译器和 CMake 3.18 及以上版本。工作台还需要 OpenGL 4.5 Core。Eigen、GLFW、GLAD、Dear ImGui 和 GLM 已随仓库提供。

以下命令在仓库根目录执行，以 Windows、Visual Studio 2019 和计算能力 8.6 的 GPU 为例。请按本机配置调整 CUDA 路径和 GPU 架构。

```powershell
cmake -S . -B build -G "Visual Studio 16 2019" -A x64 -T cuda="D:\CUDA" `
  -DCUDAToolkit_ROOT="D:\CUDA" `
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release
```

只构建命令行程序时，在配置命令中添加 `-DPROJECTMESH_BUILD_VIEWER=OFF`。这也会关闭查看器的质量队列测试。

## OpenGL 查看器 / Mesh 工作台

构建完成后，打开仓库自带的示例网格。

```powershell
build\Release\meshblock_viewer.exe input\cow.mesh
```

省略文件路径可启动空工作台。也可运行 `python test/run_viewer.py cow.mesh`，由脚本构建并启动查看器。

**首次体验**　点击 `CC 体细分` → `细分质量对比`，选择归一化 Jacobian，点击 `比较父子单元质量`。再点击 `仅新增低质`，查看哪些原本达标的父单元产生了低质量子单元。

### 网格编辑

| 操作 | 说明 |
|---|---|
| 导入 / 导出 | 通过 Windows 文件对话框读写文本 `.mesh` 文件。导出保存当前完整网格，筛选不改变导出范围 |
| CC 体细分 | 每个六面体细分为八个子单元，连续执行可进行多级细分 |
| Laplacian 平滑 | 顶点向沿边邻点的平均位置移动，保持连接关系 |
| CAE 优化 | 对候选位移逐步缩小步长并试算，仅接受局部最差归一化 Jacobian 为正且至少提高 `1e-6` 的试移 |
| 撤销 | 回退最近一次导入、细分、平滑或优化，仅支持一步 |

平滑和优化每次执行一轮，初始步长为 0.5。默认固定边界顶点，勾选 `平滑外表面` 后允许移动。CAE 的单点试移不能保证并行更新后每个单元都改善，建议操作后重新评估质量。

### 视图操作

鼠标左键拖动旋转网格，中键平移，右键拖动或滚轮缩放。`重置` 恢复相机与显示设置，保留网格和撤销记录。

- **视角剖切** 仅保留八个顶点均在指定一侧的单元，显示暴露的内部面。锁定剖切平面后可旋转模型观察同一剖面。
- **逐层剥离** 从边界单元开始，按共享面邻接关系逐层向内隐藏单元。可调整外壳不透明度以保留轮廓。
- **奇异高亮** 按类型显示奇异边和节点。分类依据完整网格，奇异边本身不代表低质量。
- **截图** 将白底场景保存到 `output/screenshots/`，不含控制面板、图例和坐标轴。

## 质量分析与对比

勾选 `质量分析` 并选择指标。点击 `质量直方图` 查看全网格分布，勾选 `质量阈值` 只显示未达标单元。阈值可调整，等于阈值时视为达标。

| 指标 | 计算方式 | 默认低质判据 |
|---|---|---|
| 归一化 Jacobian | 八个角点归一化有向混合积的最小值，负值表示存在反向角点 | < 0.5 |
| 长宽比 | 最长边与最短边之比 | > 3 |
| 偏斜度 | 各角点相邻边夹角余弦绝对值的最大值 | > 0.5 |

归一化 Jacobian 反映角点方向和正交性，无法单独衡量边长差异。所有角点取值为正也不能保证整个单元处处有效。

### 比较最近一次操作

细分后打开 `细分质量对比`。平滑或优化后打开 `平滑/优化前后质量对比`。选择指标与阈值后点击比较，更改参数后需重新比较。导入、撤销或再次编辑会清除上一次对比。

在主面板的 `着色` 下拉框切换显示模式。三种模式都可与剖切、剥离和奇异高亮组合，普通直方图始终统计当前全网格。

| 模式 | 显示内容 |
|---|---|
| 当前质量 | 蓝色表示质量较好，黄色表示较差。负归一化 Jacobian 用紫色标记 |
| 质量变化 / 父区域质量变化 | 蓝色表示改善，红色表示劣化，白色表示零变化，紫色表示非有限差值。图例以零为中心 |
| 仅新增低质 | 保留变化配色，仅显示操作前达标、操作后未达标的单元 |

平滑和优化按单元编号逐一比较。细分时，界面中的“父区域”指同一父单元的八个直接子单元。系统将父单元与最差子单元比较，八个子单元共用该差值颜色。选择 `仅新增低质` 时，系统逐个检查子单元。

例如，一个原本达标的父单元产生了两个低质量子单元，视图会筛出 **2 个子单元**，统计时只计 **1 个新增受影响父单元**。对比窗口用全部父单元数计算该项占比，实验脚本的 `r_new` 用细分前达标的父单元数作分母，分母为零时留空。

## 分块计算

工作台默认指定 32 块，最小为 1。命令行细分脚本默认自动选择块数。输入不超过 200 万个单元时使用单块，超过时按每块 20 万个核心单元的目标向上取整。多级细分逐级重新选择块数。

单块细分直接构建计算用的 `MeshBlock`，跳过分块和全局装配。多块细分分三步完成。

1. 按单元重心递归划分核心块，补充与核心单元共享顶点的邻居。
2. 在块内建立 TCSR/TCSC 拓扑邻接，用 CUDA 计算细分点和子单元。已就绪块的计算可与后续块的构建重叠。
3. 按全局实体编号装配结果，只写回核心单元的子单元及其引用的细分点。

工作台质量分析直接在当前全网格上计算。CUDA 计算指标原值和退化标记，主机负责统计、配对和生成筛选掩码，OpenGL 负责可见面提取与绘制。质量任务默认异步执行，同一网格可复用已计算的指标。

<details>
<summary>可选的分块与调度环境变量</summary>

| 变量 | 作用 |
|---|---|
| `PROJECTMESH_SINGLE_BLOCK_MAX_CELLS` | 覆盖自动模式的单块阈值。设为 0 时直接按目标块大小计算块数 |
| `PROJECTMESH_DISABLE_SINGLE_BLOCK_FAST_PATH=1` | 关闭单块细分的快速装配路径，不强制分块 |
| `PROJECTMESH_STREAM_LIMIT` | 限制流式细分的在途块任务数，默认 0 表示不设上限。该值不代表 CUDA 流数 |
| `PROJECTMESH_SUBDIV_PIPELINE_DEPTH` | 控制多块平滑、CAE 和非流式细分的有界队列深度 |
| `PROJECTMESH_CLUSTER_BUILD_THREADS` | 指定请求的块组装线程数 |
| `PROJECTMESH_CLUSTER_SCRATCH_MB` | 按临时数组预算估算组装线程数，默认 512 MiB，不限制进程总内存 |
| `PROJECTMESH_TRACE_CLUSTERING=1` | 将分块阶段计时输出到标准错误 |

</details>

## 常用脚本与测试

以下示例使用已构建的 Release 版本。质量研究需要 NumPy，分块可视化需要 PyVista。

```powershell
# 统计网格规模
python test/mesh_stats.py cow.mesh

# 一次细分并保存到 output/cow/after_subdiv.mesh
python test/run_full_pipeline.py input/cow.mesh --write-subdiv --skip-build

# 对照单块、4 块和 16 块的结果与性能
python test/run_mesh_validation.py cow.mesh --clusters 4 16 --skip-build

# 比较原始网格、细分结果及从同一细分结果出发的平滑和优化
python test/run_quality_study.py cow.mesh --clusters 4
```

质量研究结果保存到 `output/quality_study/`，包含指标汇总、直方图、配对统计和新增低质单元位置。脚本默认把绝对差值不超过 `1e-6` 的有限配对计为持平。与 GUI 核对改善和劣化计数时使用 `--epsilon 0`，两者的直方图分箱仍有区别。

### 交互性能验证

```powershell
ctest --test-dir build -C Release -R viewer_quality_queue --output-on-failure
build\Release\meshblock_viewer.exe input\cow.mesh --extract-only
build\Release\meshblock_viewer.exe input\cow.mesh --subdiv-extract-smoke
build\Release\meshblock_viewer.exe input\cow.mesh --clip-compute-smoke
python test/run_quality_response.py cow.mesh --subdivide --filters --repeat 3
```

回放脚本在一次运行内复用固定子网格，对比同步与异步模式。最长帧时间反映界面卡顿，结果等待时间反映从请求到结果帧提交的延迟。两项应分别解读。

更多参数、输出字段、计时口径和资源采样方法见[脚本指南](test/SCRIPT_GUIDE.md)。

## C++ 用法

链接 CMake 目标 `meshblock` 后，可直接调用 [Mesh](modules/Core/include/Mesh.h) 和 [MeshQuality](modules/Quality/include/MeshQuality.h) 接口。

```cpp
#include "Mesh.h"
#include "MeshQuality.h"
#include <filesystem>

int main() {
    meshblock::Mesh mesh("input/cow.mesh");
    auto child = mesh.catmullClarkSubdivideGpu();
    auto quality = meshblock::quality::computeScaledJacobianGpu(
        child.positions(), child.cells());

    std::filesystem::create_directories("output");
    child.saveMeshFile("output/cow_after_subdiv.mesh");
}
```

## 代码结构

| 路径 | 职责 |
|---|---|
| `modules/Core` | 网格读写、局部拓扑、几何处理与全局装配 |
| `modules/Clustering` | 空间划分和补充邻域构建 |
| `modules/CCSubdiv` | CUDA 拓扑构建与 Catmull-Clark 体细分 |
| `modules/Quality` | 质量指标、直方图和配对统计 |
| `modules/Workbench` | 网格文档、操作快照和单步撤销 |
| `modules/Viewer` | 交互界面、异步质量任务和 OpenGL 渲染 |
| `test.cpp`、`test/` | 命令行入口、实验脚本与回归测试 |

## 当前限制

- 支持文本 MEDIT `.mesh` 中的 `Vertices` 和 `Hexahedra`，额外边界段或其他单元类型会导致读取失败。导出时参考标签写为 0。
- 每级细分将单元数扩大到原来的 8 倍。大模型运行前需检查内存和显存，尤其是包含单块对照的验证脚本及需要完整面邻接的剖切和筛选操作。
- 独立运行可能产生微小的浮点差异。复核阈值附近的单元时应使用同一份处理结果。
- `run_full_pipeline.py` 重跑会清理指定的旧输出文件。保留历史结果时，用 `--output-root` 指定新目录。

## 后续开发计划

当前版本作为毕业论文基础代码，暂时固定系统功能和脚本范围。后续根据论文写作中的具体实验需求补充工具。
