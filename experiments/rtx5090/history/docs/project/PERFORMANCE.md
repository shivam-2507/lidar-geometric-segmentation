# RTX 5090 inference replay

A frame consists of both TOP returns from one Waymo timestamp. Each independently spawned worker loads the retrained FP32 C16, reuses one dense input buffer, and calls the public paired predictor. A CUDA forward uses batch size one. The two returns run serially. cuDNN TF32 is disabled to match the checkpoint evaluation. The materialized CPU arrays contain calibrated XYZ, source pixel indices, scan shape and identity. The timer ends when both point-aligned binary masks exist in host memory. [Runner](../../src/ml/predict.py) · [Paired inference](../../src/hybrid/paired_return.py) · [Replay](../../src/hybrid/performance.py)

The replay covers all 48 validation timestamps across three segments, with four warmup frames followed by two passes. Archive hashes are checked before the replay, warming the filesystem cache. “Prepared frame” starts after loading the input arrays from both local NPZs. “Archive to masks” includes that array loading as well as range-image construction, transfers, both CNN passes, gathering, any enabled CPU geometry, logit fusion and thresholding. Frames per second uses the wall time of the complete serial replay, including verification and timing bookkeeping. Raw Parquet decoding, motion compensation, sensor acquisition, queue delays and output serialization fall outside this measurement. Ninety-six timings characterize this short replay. The p99 is particularly sensitive to individual frames. The online arrival rate, sustainable thermal performance and deadline-miss rate require a paced, longer target-device test.

## Profiling connectivity

On the first four validation returns in manifest order, Python cProfile attributed 0.414 of 0.783 seconds of geometry to connected-region sizes. The original traversal probes 124 offsets per occupied ground-like voxel and can process both directions of a successful union. The optimized implementation computes the same radius-two graph with 62 vectorized neighbor lookups. Integer addresses preserve exact voxel keys with a two-cell boundary pad. Each edge is visited at the earlier endpoint in the original insertion order. All unions retain that endpoint’s current root. Processing later reverse edges in the reference is redundant because both endpoints already share a root. This preserves the original component IDs as well as sizes. Sparse extreme integer ranges fall back to the reference, as do incremental union-find calls. Padded coordinate ranges determine the integer *address*, while allocated arrays scale with occupied cells and discovered edges. Randomized regressions compare root dictionaries and subsequent unions. The matched reference and optimized replays also hash all float logits and hard masks on every measured timestamp. [Implementation](../../src/optimized_regions.py) · [Public entry and retained reference](../../src/region_growing.py) · [Regression tests](../../tests/test_performance_regions.py)

Reproduce the attribution from the repository root with the ML environment active.

```bash
python - <<'PY'
import cProfile
import pstats
from src.hybrid.geometry import geometry_features
from src.hybrid.predict import load_inputs
from src.ml.splits import load_manifest
from src.region_growing import VoxelUF
from unittest.mock import patch

rows = load_manifest('.cache/worktrees/road-generalization/.cache/expanded/manifest.json')
profile = cProfile.Profile()
with patch.object(VoxelUF, 'group_voxels', VoxelUF.group_voxels_reference):
    for row in [r for r in rows if r['split'] == 'val'][:4]:
        xyz = load_inputs(row['path'])['points']
        profile.runcall(geometry_features, xyz, iterations=32, seed=42)
pstats.Stats(profile).strip_dirs().sort_stats('cumulative').print_stats(20)
PY
```

## Memory experiment

Each budget/method combination runs in a fresh Linux process. The capped workers set the PyTorch CUDA caching allocator ceiling to 8 × 2³⁰ bytes using its per-process fraction before checkpoint loading. The experiment records peak live tensor bytes, peak allocator-reserved bytes, process-lifetime peak host RSS and device process memory reported by NVIDIA-SMI after warmup and at replay completion. The latter snapshots include CUDA context/library overhead and can miss transient non-allocator peaks. GPU and host measurements cover different memory domains. The allocator cap cannot reproduce the memory bandwidth, CPU, clocks, power, shared RAM, runtime libraries, or usable OS headroom of an Orin Nano. TensorRT, FP16 and actual Jetson latency remain target-device experiments. [PyTorch allocator limit](https://docs.pytorch.org/docs/2.11/generated/torch.cuda.memory.set_per_process_memory_fraction.html)

## Workstation measurements

Measured on AMD Ryzen 7 9800X3D 8-Core Processor with NVIDIA GeForce RTX 5090, NVIDIA driver 580.178.04 and 450 W power limit. The FP32 runtime used PyTorch 2.11.0+cu128, CUDA 12.8, cuDNN 91900, Python 3.10.12 and NumPy 2.2.6. GPU access was exclusive among these experiments. Other CPU-side development jobs briefly overlapped the initial unrestricted baseline replay. Clocks and cooling were managed by the workstation. Each distribution pools 48 distinct frames replayed twice. [Baseline trace](hybrid/performance-rtx-baselines.json) · [Contextual trace](hybrid/performance-rtx-paired.json)

| Frame method | Allocator cap | Archive→masks p50 / p95 / p99 (ms) | Prepared→masks p50 / p95 / p99 (ms) | Frames/s | Peak allocated / reserved (MiB) | Sampled GPU process (MiB) | Peak host RSS (MiB) |
|---|---|---|---|---:|---|---:|---:|
| Independent C16 | Unrestricted | 5.8 / 7.1 / 8.9 | 3.4 / 4.3 / 4.5 | 156.58 | 26.2 / 46 | 636 | 960 |
| Frozen rule, reference graph | Unrestricted | 308.7 / 338.6 / 363.9 | 305.8 / 336.1 / 361.4 | 3.37 | 26.2 / 46 | 636 | 988 |
| Frozen rule, indexed graph | Unrestricted | 228.5 / 285.1 / 296.5 | 225.6 / 282.0 / 293.6 | 4.15 | 26.2 / 46 | 636 | 989 |
| Contextual C16 | Unrestricted | 7.3 / 8.7 / 10.1 | 4.9 / 6.0 / 6.1 | 128.02 | 26.2 / 46 | 636 | 960 |
| Contextual hybrid | Unrestricted | 225.0 / 278.2 / 281.3 | 222.6 / 275.2 / 278.3 | 4.23 | 26.2 / 46 | 636 | 990 |
| Independent C16 | 8 GiB | 5.7 / 6.7 / 8.6 | 3.4 / 4.1 / 4.2 | 160.49 | 26.2 / 46 | 636 | 960 |
| Frozen rule, reference graph | 8 GiB | 305.6 / 337.5 / 343.0 | 303.2 / 335.3 / 340.2 | 3.42 | 26.2 / 46 | 636 | 988 |
| Frozen rule, indexed graph | 8 GiB | 219.2 / 274.6 / 281.7 | 216.7 / 271.7 / 279.0 | 4.29 | 26.2 / 46 | 636 | 996 |
| Contextual C16 | 8 GiB | 7.2 / 8.5 / 9.8 | 4.9 / 5.8 / 5.9 | 128.73 | 26.2 / 46 | 636 | 960 |
| Contextual hybrid | 8 GiB | 218.8 / 273.6 / 275.2 | 216.3 / 270.6 / 272.3 | 4.32 | 26.2 / 46 | 636 | 1000 |

Under the 8 GiB cap, replacing the reference traversal reduced the frozen rule’s archive-to-mask p95 from 337.5 to 274.6 ms (18.6% lower). All 48 frame output digests matched across graph backends, including the float logits and hard masks of both returns. Memory-capped and unrestricted executions also matched within each method. The 8 GiB allocator budget admitted the full workload. The original 373.0 ms comparison was a CPU-only p95 for the pilot checkpoint and its richer diagnostic output boundary. [Historical CPU measurements](hybrid/cpu-benchmark.json)

### Stage profile

A separate instrumented pass uses explicit CUDA synchronizations around the two copies and each forward to attribute time. It runs the selected contextual hybrid on all 48 validation frames. The residual includes point gathering, context overlays, adding the logit correction, identity checks and instrumentation overhead. Marginal stage percentiles can occur on different frames. [Stage report](hybrid/performance-rtx-stages.json) · [Instrumentation](../../src/hybrid/latency_profile.py)

| Stage (both returns) | p50 ms | p95 ms |
|---|---:|---:|
| Archive input loading | 2.34 | 2.75 |
| Construct dense XYZ and occupancy | 3.15 | 3.81 |
| Host-to-device copy | 0.42 | 0.53 |
| CNN execution | 0.86 | 1.04 |
| Device-to-host copy | 0.14 | 0.18 |
| Validate second echo | 0.03 | 0.04 |
| Compute geometric features | 211.72 | 262.82 |
| Compute rule evidence | 1.02 | 1.22 |
| Threshold point logits | 0.05 | 0.07 |
| Gather, overlay and other processing | 0.92 | 1.24 |
| Archive to masks | 220.90 | 273.15 |

## Two-minute serial replay

Each 8 GiB worker repeats all 48 validation frames in their original order until at least 120 seconds of timed replay have elapsed, then finishes the current cohort pass. The sustained run uses the same four warmup frames, pipeline, precision and batch size as the short replay. The first and last windows include frames whose completion timestamps fall within the respective 30-second intervals. A window can contain partial passes, so its exact scene mixture can differ. Throughput measures completed two-return frames divided by total measured wall time. These accelerated workstation runs used the observed 450 W GPU power limit. Power draw, temperature and clock histories were unmeasured. [Sustained replay](hybrid/performance-rtx-sustained.json)

| Method | Seconds / frames / passes | Archive→masks p50 / p95 / p99 (ms) | Frames/s | First 30 s p50 / p95 (ms) | Last 30 s p50 / p95 (ms) | Peak allocated / reserved / sampled process GPU (MiB) | Peak host RSS (MiB) |
|---|---|---|---:|---|---|---|---:|
| Independent C16 | 120.2 / 20,736 / 432 | 5.65 / 6.75 / 7.06 | 172.49 | 5.66 / 6.79 | 5.65 / 6.75 | 26.2 / 46 / 636 | 965 |
| Contextual hybrid | 121.5 / 528 / 11 | 217.49 / 272.19 / 274.97 | 4.34 | 216.28 / 273.52 | 220.00 / 271.86 | 26.2 / 46 / 636 | 990 |

The first-pass score and mask hashes for both methods matched the corresponding 96-frame replays on all 48 timestamps. The sustained report also gives prepared-frame percentiles, IO percentiles, window counts and process memory samples.

## Reproduction

Use the ML environment with its CUDA-enabled Torch build. Place the matching checkpoint and validated source archives at these paths, or substitute their locations. When rebuilding the manifest at a different location, add `--archives configs/hybrid/release-archives.json` to the replay and stage-profile commands. This verifies the full set of validation identities and archive hashes. This input-check option was added after collecting the traces. The archived trace used the term “decompression” for loading these uncompressed NPZ arrays. Independent methods exercise the reference and optimized implementations in separate processes. The contextual ML control retains both neural passes and uses zero geometry weight at threshold 0.5 on both returns. Results paths must be new.

```bash
PY=.venv-ml/bin/python
MODEL=.cache/worktrees/road-generalization/runs/expanded/base/best.pt
MANIFEST=.cache/worktrees/road-generalization/.cache/expanded/manifest.json
PAIR=configs/hybrid/paired-c16.json
common=(--manifest "$MANIFEST" --checkpoint "$MODEL" --frozen configs/hybrid/retrained-c16-rule.json
        --budgets 0 8 --warmup-frames 4 --frames-per-segment 0 --repeats 2)
"$PY" -m src.hybrid.performance "${common[@]}" --methods ml rule-reference rule \
    --output runs/performance-baselines.json
"$PY" -m src.hybrid.performance "${common[@]}" --paired "$PAIR" \
    --paired-ml configs/hybrid/paired-c16-neural.json --methods paired-ml paired \
    --output runs/performance-paired.json
"$PY" -m src.hybrid.performance --manifest "$MANIFEST" --checkpoint "$MODEL" \
    --frozen configs/hybrid/retrained-c16-rule.json --paired "$PAIR" \
    --methods ml paired --budgets 8 --min-seconds 120 --output runs/performance-sustained.json
"$PY" -m src.hybrid.latency_profile --manifest "$MANIFEST" --checkpoint "$MODEL" \
    --paired "$PAIR" --output runs/performance-stages.json
```

## Additional matched controls

The global independent rule at .4 on both returns used 221.08/275.19/279.28 ms archive-to-masks p50/p95/p99, 993 MiB peak host RSS and 46 MiB peak reserved GPU memory. The rejected 1 m close-echo neural control used 6.64/9.06/10.34 ms, 968 MiB RSS and 46 MiB reserved. Both replays used four warmup frames, 96 timed two-return frames, and the 8 GiB allocator cap. To reproduce either with the short protocol above, use `--methods paired --budgets 8` with `--paired configs/hybrid/independent-c16.json` or `--paired configs/hybrid/close-echo-control.json`, and a new output path. [Tuned independent timing](hybrid/performance-rtx-independent-tuned.json) · [Close-echo timing](hybrid/performance-rtx-close-control.json)
