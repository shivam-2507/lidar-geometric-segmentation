# C16-100 paired-return inference on RTX 5090

The benchmark uses the 100-training-segment C16 checkpoint and all 48 validation frames from three Waymo TOP scenes. Every method consumes the same 96 calibrated returns in the same order. A paired frame requires two serial, batch-one CNN calls. The recorded outputs are binary road masks in the original order of each return's physical points.

## Unrestricted RTX 5090

| Paired-frame method | p50 ms | p95 ms | p99 ms | Pairs/s | Peak allocation MiB | Peak GPU process MiB¹ | Peak host RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent ML | 3.35 | 4.01 | 4.35 | 289.49 | 26.17 | 636 | 1091 |
| Original frozen rule | 216.17 | 272.60 | 275.31 | 4.36 | 26.17 | 636 | 1123 |
| Previous independent rule | 212.96 | 267.22 | 273.59 | 4.43 | 26.17 | 636 | 1120 |
| Previous paired rule | 218.37 | 273.15 | 275.45 | 4.33 | 26.17 | 636 | 1117 |
| Paired rule, packed keys | 138.92 | 166.12 | 169.21 | 6.88 | 26.17 | 636 | 1118 |
| Context with R2 cutoff 0.7 | 4.89 | 5.91 | 6.14 | 198.37 | 26.17 | 636 | 1092 |
| Context, R1 buffer reuse | 3.38 | 4.10 | 4.42 | 287.59 | 26.17 | 636 | 1091 |
| Context + tile suppression | 8.21 | 9.80 | 10.10 | 118.50 | 26.17 | 636 | 1094 |
| Context + tile, R1 buffer reuse | 6.57 | 7.79 | 8.01 | 148.31 | 26.17 | 636 | 1091 |

## 8 GiB allocator budget

| Paired-frame method | p50 ms | p95 ms | p99 ms | Pairs/s | Peak allocation MiB | Peak GPU process MiB¹ | Peak host RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent ML | 3.35 | 3.99 | 4.25 | 290.10 | 26.17 | 636 | 1090 |
| Original frozen rule | 215.32 | 273.02 | 275.08 | 4.37 | 26.17 | 636 | 1122 |
| Previous independent rule | 213.94 | 268.28 | 273.69 | 4.42 | 26.17 | 636 | 1117 |
| Previous paired rule | 214.09 | 270.67 | 280.56 | 4.40 | 26.17 | 636 | 1116 |
| Paired rule, packed keys | 138.44 | 166.07 | 168.22 | 6.90 | 26.17 | 636 | 1119 |
| Context with R2 cutoff 0.7 | 4.84 | 5.77 | 6.04 | 200.47 | 26.17 | 636 | 1092 |
| Context, R1 buffer reuse | 3.35 | 4.02 | 4.27 | 290.47 | 26.17 | 636 | 1091 |
| Context + tile suppression | 8.13 | 9.68 | 9.96 | 119.47 | 26.17 | 636 | 1092 |
| Context + tile, R1 buffer reuse | 6.68 | 7.88 | 8.21 | 146.59 | 26.17 | 636 | 1090 |

¹ GPU process figures are sampled high-water marks. Peak reserved allocator memory was 46 MiB across these runs. All nine capped configurations passed the observed 8 GiB check. Masks and float32 score digests matched between memory modes on every validation pair. The first unrestricted independent ML and contextual trials overlapped a CPU evaluation. The tables use two subsequent isolated repeats. Both original trials remain in the compact report.

## Cost of geometry and input preparation

The original paired rule spent 210.26 ms of its diagnostic median pair time computing geometry. NumPy unique/grouping calls accounted for 87.67 ms across the original voxel and tile pipeline. Packing integer grid keys cut unrestricted end-to-end median latency from 218.37 to 138.92 ms (36.4%). The optimized geometry reproduced all 13 reference fields and signed road evidence at 6,804,846 points, including absent fits and height estimates. Real-valued scores and masks matched on all 48 paired replay frames.

Reusing the already prepared R1 image lowered the context-only median from 4.89 to 3.38 ms and the tile median from 8.21 to 6.57 ms. Both implementations first collect R1 predictions, then place measured R2 positions into the host buffer and collect logits at actual R2 beams. Every validation pair produced identical float32 scores and masks to the implementations that reconstructed the R1 image.

Stage timings below sum the two serial returns per frame. Additional CUDA barriers isolate device execution from transfers. Each percentile summarizes its own stage across the 48 frames. Nested rows overlap and individual medians need not sum to the end-to-end median.

| Diagnostic paired-frame stage | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| Original paired · construct range images | 3.16 | 3.95 | 4.01 |
| Host → GPU | 0.37 | 0.74 | 0.87 |
| CNN device forwards | 0.85 | 0.93 | 0.99 |
| GPU → host | 0.14 | 0.17 | 0.17 |
| Voxel coordinate quantization | 0.24 | 1.17 | 1.29 |
| RANSAC and PCA fits | 64.35 | 82.21 | 84.64 |
| Connected voxel neighborhood | 5.56 | 40.53 | 43.68 |
| Height reference neighborhood | 58.54 | 73.55 | 74.64 |
| Remaining voxel grouping, features and alignment | 77.30 | 104.86 | 106.66 |
| All nested NumPy unique/grouping calls | 87.67 | 119.41 | 121.31 |
| Dense-to-point gathers, R2 overlay, identity checks | 0.56 | 0.79 | 0.83 |
| Point-aligned scoring of geometric evidence | 1.02 | 1.22 | 1.75 |
| Add geometry to logits | 0.04 | 0.44 | 0.59 |
| Threshold point masks | 0.05 | 0.06 | 0.07 |
| Tile + reuse · R1 input validation and scatter | 1.55 | 1.89 | 1.94 |
| R2 input validation | 0.04 | 0.05 | 0.06 |
| CNN device forwards | 0.77 | 0.84 | 0.87 |
| Host → GPU | 0.32 | 0.39 | 0.46 |
| GPU → host | 0.12 | 0.14 | 0.15 |
| Overlay, gathers and pair checks | 0.55 | 0.77 | 0.79 |
| Tile elevation, lookup and point alignment | 3.24 | 3.85 | 3.86 |
| Apply bounded tile penalty | 0.04 | 0.05 | 0.05 |
| Threshold point masks | 0.05 | 0.06 | 0.06 |

Standalone Patchwork++ 1.4.1 took 10.30/13.21/13.33 ms (p50/p95/p99) for both returns on the same 48 validation frames. This measurement covers sensor recentering, fresh estimator construction, ground extraction and mask alignment. The measured semantic fusion systems use voxel evidence or local elevation, so Patchwork++ is a separate CPU comparator.

## Timing boundary and memory

Each timer starts with two calibrated XYZ arrays, their row-major beam indices and metadata resident in host RAM. It includes input checks, construction of the XYZ/validity images, host/device copies, both forwards, gathering valid logits, applicable CPU geometry, fusion and thresholding. CUDA synchronizes at each frame end. Loading model weights, reading NPZ archives, raw sensor conversion, label access and rendering are outside the timer. The historical 5.60/6.70 ms p50/p95 measured *archive* to masks. The same historical report measured 3.38/4.00 ms from prepared arrays to masks.

Each method and budget runs in a fresh Linux process, with four warmup pairs followed by full passes over all 48 frames until at least 30 seconds elapse. Throughput is completed pairs divided by timed wall seconds. Percentiles describe repetitions of these 48 frames. They do not represent additional independent validation scenes. The harness verifies each archive digest before the run and fingerprints every frame's float32 point logits and final uint8 masks on an untimed pass.

The RTX 5090 used driver 580.178.04 with a 450 W configured power limit and persistence enabled. Inference used PyTorch 2.11.0+cu128 in FP32 with TF32 disabled, one Torch CPU thread and one interop thread on an AMD Ryzen 7 9800X3D. BLAS and OpenMP thread limits were one. The 8 GiB mode sets the PyTorch allocator fraction before loading weights and checks peak reserved bytes and the highest observed GPU process memory. NVIDIA-SMI polls per-process memory every 20 ms from before checkpoint load through the output check. Shorter transient peaks can escape sampling. Host peak RSS includes Python, the CUDA runtime, the prepared validation inputs and inference working memory. Jetson shared RAM, power and latency require target measurements.

## Reproduce

Run from the repository root after preparing the C16-100 validation manifest and reproducing the validation candidate configurations. The following commands create independent fresh reports. For replay on this checkout the existing result folder contains the preserved measurements.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d runs/c16-100-benchmark-XXXXXX)
for budget in 0 8; do
  for method in ml original independent paired paired_indexed context_calibrated tile_suppression; do
    .venv-ml/bin/python -m src.hybrid.c16_100_profile replay \
      --method "$method" --cap "$budget" --seconds 30 \
      --output "$out/$method-$budget.json" || exit 1
  done
  for method in context_calibrated tile_suppression; do
    .venv-ml/bin/python -m src.hybrid.c16_100_context replay \
      --method "$method" --cap "$budget" --seconds 30 \
      --output "$out/${method}_reuse-$budget.json" || exit 1
  done
done
mkdir "$out/isolated"
for method in ml context_calibrated; do
  .venv-ml/bin/python -m src.hybrid.c16_100_profile replay \
    --method "$method" --cap 0 --seconds 30 --output "$out/isolated/$method-0.json" || exit 1
done
.venv-ml/bin/python -m src.hybrid.c16_100_profile stages --output "$out/stages.json"
.venv-ml/bin/python -m src.hybrid.c16_100_context tile-profile --output "$out/tile-profile.json"
.venv-ml/bin/python -m src.hybrid.c16_100_profile equivalence --output "$out/equivalence.json"
```

For the standalone Patchwork++ timing, use the adapter already present in the ground-estimation worktree and the local pypatchworkpp 1.4.1 installation. If the ML interpreter needs an external binding, set `PATCHWORK_SITE` to the matching site-packages directory first. The saved calibration origins are the TOP extrinsic translations read from the per-segment calibration Parquets. Each file's SHA-256 must match its validation manifest entry. The adapter uses the origin's z component as nominal mounting height and constructs one estimator per return.

```bash
PYTHONPATH="${PATCHWORK_SITE:+$PATCHWORK_SITE:}${PYTHONPATH:-}" \
  .venv-ml/bin/python -m src.hybrid.c16_100_profile patchwork \
  --calibrations docs/project/c16-100-hybrid/top-origins.json --output "$out/patchwork.json"
.venv-ml/bin/python -m src.hybrid.c16_100_performance_report \
  --raw "$out" --output "$out/summary.json"
```

The full traces are stored in `runs/c16-100-hybrid/performance/`. The compact report contains the archive manifest, model identity, exact settings, per-row timings and memory, output hashes, stage summaries and hashes of the raw reports. [Machine-readable performance results](hybrid/c16-100-performance.json)
