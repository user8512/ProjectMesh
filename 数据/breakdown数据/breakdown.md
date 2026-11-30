# Subdivision Breakdown Metrics

This document explains the metrics emitted by `test/run_subdivision_reviewer_breakdown.py` and by the C++ `subdivide detail` section in `timing_detail.txt`.

The goal of these metrics is to analyze the subdivision pipeline described as:

```text
Pk -> Lk -> (Mk || Ok -> Sk) -> Ak
```

where `Pk` is CPU-side block preparation, `Lk` is local entity construction, `Mk` is deterministic local-to-global remapping, `Ok` is local TCSR/TCSC operator construction, `Sk` is GPU subdivision, and `Ak` is deterministic assembly.

## Aggregation Tags

Each timing label may include an aggregation tag:

```text
[wall]  Elapsed wall-clock time for one stage.
[sum]   Sum of the same component over processed blocks.
[max]   Maximum component time over processed blocks.
[span]  Time from the earliest begin to the latest end among overlapping block tasks.
```

Component costs are diagnostic and are not generally additive. In blocked mode, CPU preparation, remapping, GPU kernels, transfers, and assembly may overlap across in-flight blocks.

## Top-Level Timing

`subdivision wall` / `subdivide_total_measured_ms`

Elapsed wall time inside the C++ subdivision entry point. This is the main runtime metric for subdivision-only comparisons.

It excludes:

```text
read mesh
build global ids
optional mesh output/write time
Python process overhead
```

It includes:

```text
AABB partitioning
block preparation
local TCSR/TCSC construction
GPU subdivision
local-to-global remapping
deterministic assembly
```

`process wall including mesh read` / `user_compute_wall_ms`

Python-measured elapsed time for the `meshblock_test.exe` process, after subtracting optional output writes. It includes mesh reading, global-id prepass, subdivision, and small process/output overhead. This is not the preferred metric for subdivision-only analysis.

`wall excluding mesh read` / `wall_excluding_read_ms`

`process wall including mesh read - read mesh`. It still includes `build global ids` and process overhead.

`read mesh`

Time to parse the input `.mesh` file and load vertex/cell arrays. This is I/O and parsing overhead, not part of subdivision.

`build global ids`

Shared preprocessing step before subdivision. It constructs deterministic global parent entity identifiers, primarily global edge IDs and face IDs, plus global subdivision indexing information used for output slots. Input vertices and cells already have array-based IDs.

This prepass supports formulas such as:

```text
updated vertex slot = global vertex id
edge point slot     = |V| + global edge id
face point slot     = |V| + |E| + global face id
cell point slot     = |V| + |E| + |F| + global cell id
child cell slot     = 8 * global cell id + child id
```

It is excluded from `subdivision wall`.

## Mesh Size and Scheduling

`processed blocks`

Number of non-empty blocks actually processed by subdivision.

`pipeline depth`

Number of in-flight block tasks used by the subdivision pipeline. In the current streaming path this usually equals the number of processed blocks.

`source vertices`, `source cells`

Input mesh size.

`subdivided vertices`, `subdivided cells`

Output mesh size after one Catmull-Clark volumetric subdivision level.

## Partitioning

`compute cell centroids [wall]`

Wall time to compute centroids for input cells before AABB partitioning.

`AABB clustering [wall]`

Wall time for recursive AABB centroid bisection / block label assignment.

`partitioning [wall]`

Derived metric:

```text
compute cell centroids + AABB clustering
```

This is a wall-time cost for generating core block ownership.

## Pk: CPU Block Preparation

`Pk core lists [wall]`

Wall time to build per-cluster core cell lists from partition labels.

`Pk vertex-cell adjacency [wall]`

Wall time to build the global vertex-to-incident-cells adjacency used to collect vertex-incident ribbon support.

`Pk raw block packing [sum]`

Sum over processed blocks of raw block packing time. This includes collecting core cells, collecting ribbon cells, packing local vertices/cells/centroids, and creating local-to-global arrays for the raw block.

This is a diagnostic total work metric, not a wall-time stage duration.

## Lk: Local Entity Construction

`Lk input upload [sum]`

Sum over blocks of time spent uploading packed cell connectivity into CUDA connectivity construction.

`Lk local entities [sum]`

Sum over blocks of local entity construction time. This is usually a major cost. It includes GPU-side construction of the local topological complex:

```text
generate face occurrences
sort/unique faces
assign dense local face ids
fill cell->face and unique face vertices
generate edge references
sort/unique edges
assign dense local edge ids
fill edge->vertex and face->edge relations
```

For the unblocked case there is only one block, so this value is close to the single global entity-construction cost. In blocked mode this is accumulated over all blocks and can increase due to ribbon duplication and repeated per-block construction.

`Lk top-down materialize [sum]`

Sum over blocks of time spent materializing top-down TCSR-style data needed by host/debug structures, such as edge vertices, face edges, cell faces, and fixed offsets.

`Lk/Ok connectivity total [sum]`

Sum over blocks of total CUDA connectivity construction time. This includes `Lk input upload`, `Lk local entities`, `Lk top-down materialize`, and `Ok TCSC/operators`, plus small internal overhead.

## Ok: Local TCSR/TCSC Operator Construction

`Ok TCSC/operators [sum]`

Sum over blocks of bottom-up coboundary/TCSC construction and surface flag generation. This includes transposes and incidence construction such as:

```text
edge -> face
face -> cell
vertex -> edge
faceOnSurf / edgeOnSurf / vertOnSurf flags
device-resident connectivity cache setup
```

## Block Connectivity Summary

`build block structures [wall]`

Wall time for the block construction stage. In blocked mode this includes core/ribbon packing and ready-to-compute `MeshBlock` construction, with parallel/streaming behavior.

`block build TCSR/TCSC [wall]`

Wall time for building ready-to-compute block connectivity/TCSR/TCSC structures. This is the stage-level wall time, not the sum over per-block detailed substeps.

For unblocked runs, this can often be approximately decomposed by:

```text
block build TCSR/TCSC [wall] ~= Lk/Ok connectivity total [sum] + small overhead
```

For blocked runs, `Lk/Ok connectivity total [sum]` may be much larger than `block build TCSR/TCSC [wall]` because it is accumulated over blocks and block construction can run in parallel/streaming mode.

## Sk: GPU Subdivision

`block point compute [span]`

Wall span from the earliest point-computation begin time to the latest point-computation end time across processed blocks.

This covers subdivision point kernels:

```text
computeEdgeCentersKernel
computeFacePointsKernel
computeEdgePointsKernel
computeVertexPointsKernel
assembleVerticesKernel
```

It is not a sum or average over blocks.

`block child topology [sum]`

Sum over blocks of child-cell topology construction time. This includes generating the eight child hexahedra per parent cell, and may include device-side local-to-global cell remapping when that path is active.

`block GPU download [sum]`

Sum over blocks of time spent downloading subdivision results from GPU to CPU.

`block total [wall]`

Wall time for the block-processing pipeline after block construction begins/finishes depending on the path. This includes GPU subdivision, topology generation, downloads, remapping, and merge work as scheduled by the pipeline. It is not additive with component sums.

## Mk: Local-to-Global Remapping

`block local/global remap [max]`

Maximum local-to-global remapping time among processed blocks. This includes constructing or using deterministic subdivision output slots and converting local subdivision results to global vertex/cell IDs.

This is reported as a maximum, not a sum, because the current multi-block timing keeps this as the longest per-block remap cost observed.

## Ak: Deterministic Assembly

`merge/dedup [sum]`

Accumulated main-thread time to write each processed block's output vertices and child cells into the global refined arrays using deterministic slots.

`final raw assembly [wall]`

Wall time for final construction/move of the global output mesh containers after all block results are merged.

`assembly [sum]`

Derived metric:

```text
merge/dedup + final raw assembly
```

This is a diagnostic assembly cost.

`after block build [wall]`

Wall time from the end of block construction to subdivision completion. In streaming mode, some GPU work may already have been submitted before block construction finishes, so this is not the total GPU work.

## Memory Metrics

`peak CPU working set`

Peak process working set sampled by the Python wrapper.

`peak CPU private`

Peak private process memory sampled by the Python wrapper.

`peak GPU memory`

Peak GPU memory sampled by the Python wrapper. The `gpu_memory_source` field explains the source:

```text
per-process         NVIDIA per-process memory query was available.
total-device-delta  Per-process memory was unavailable; value is total device usage minus baseline.
```

`total-device-delta` is less reliable because other GPU processes can affect the reading.

## How to Compare Results

Use `subdivision wall` as the main runtime comparison between blocked and unblocked subdivision.

Use detailed component metrics to explain why the design behaves as it does:

```text
block build TCSR/TCSC [wall] shows stage-level topology construction cost.
Lk/Ok [sum] fields show accumulated topology-construction work over blocks.
block point compute [span] shows the active GPU point-computation window.
Mk/Ak fields show CPU remap and assembly overhead introduced by blocking.
```

Do not add all component timings and expect them to equal `subdivision wall`. In blocked mode, stages overlap and several fields use different aggregation rules.

For unblocked single-block runs, a useful approximate decomposition is:

```text
total measured [wall]
  ~= block build TCSR/TCSC [wall]
   + block total [wall]
   + final raw assembly [wall]
   + small overhead
```

For blocked runs, prefer the interpretation:

```text
wall-time fields show elapsed pipeline time.
sum fields show accumulated work across blocks.
max fields show the slowest block for that component.
span fields show the active window of overlapping work.
```

