# Road fusion with the 100-segment C16

**Keep independent C16 as the latency-first deployment candidate. Retain the paired tile-height rule as a research option when false-road predictions are costly.** The original voxel rule achieved the highest validation road IoU at 77.76%. The tile rule reached 77.69%, versus 77.18% for ML alone, and had a lower false-positive rate than ML on both validation and development-test. Its second-return gain on validation reversed on the development scenes. No acceptable false-road rate, minimum R2 recall or target-device latency budget has been specified. [Workstation performance](C16_100_PERFORMANCE.md) · [Selection record](../../configs/hybrid/c16-100/selection.json)

## Evaluation cohort and model identity

The 100-segment checkpoint and training manifest matched the saved freeze and ONNX metadata byte-for-byte. The 72,225-parameter C16 processes both returns serially in FP32. It receives calibrated, motion-compensated vehicle-frame XYZ divided by 75 m and a binary occupancy channel on a 64 × 2650 beam grid. Empty beams have four zeros. There are 16 base feature channels inside the CNN. All methods return one decision per physical hit. For evaluation, road-v1 scores IDs 18 and 19 positive, ignores 0 and 20, and scores other eligible IDs negative. The comparison uses the same calibrated points, in the same order, for every method. [Validation configuration and 96 archive hashes](c16-100-hybrid/validation-config.json) · [Label policy](../../src/ml/targets.py)

| Artifact | SHA-256 |
|---|---|
| `runs/road-c16-100/best.pt` | `533e0f18eeeff700efd1933d2aabc38f59d824d71b44edf0c67cc76f28bffa7d` |
| `runs/road-c16-100/road-c16.onnx` | `bef6f6c4c76d5953604ebcd1439f7a7bd1e267c1939a340f32d4152a7b53e8cc` |
| C16-100 prepared training manifest | `b81c25cfd0fe3258d5fbea491f59984cd0fec45b74555ddb6fc4bcf9641243e5` |

| Exposure | Segment IDs |
|---|---|
| Validation, 16 paired frames each | `10203656353524179475_7625_000_7645_000`, `17135518413411879545_1480_000_1500_000`, `9579041874842301407_1300_000_1320_000` |
| Previously inspected development-test, 16 paired frames each | `1024360143612057520_3580_000_3600_000`, `9472420603764812147_850_000_870_000` |
| Final scenes previously scored for the 100-scene training study | `8133434654699693993_1162_020_1182_020`, `5289247502039512990_2640_000_2660_000` |

All 109 distinct segments in local prepared manifests had prior exposure or a training assignment. The original 74.23% final road IoU and 15.71% R2 IoU describe independent ML on the last row. The present study selected candidates on the first row and replayed the middle row after freezing. There is no new independent final result. The main checkout was on `hybrid-road-fusion` at `ee3bffe`, with existing edits, alongside the geometry, baseline and generalization worktrees. Checkpoints and prior run artifacts were used read-only. [Exposure protocol](c16-100-hybrid/protocol.json) · [Earlier final report](c16-100/final.json)

## Validation outcomes

All six rows score 6,455,281 eligible points across 48 timestamps. FPR is FP divided by all eligible non-road points. Δ is the percentage-point change in pooled IoU against independent C16 at cutoff 0.5 on each return. The original rule used weight 4 and cutoff 0.5. The historical independent rule used 4 and 0.4. The historical paired rule used 4 on both echoes and cutoffs 0.4 and 0.7. Their validation transfers preserved these settings exactly. Both new rows use contextual R2 and cutoffs 0.5 and 0.7. [Frozen metrics](c16-100-hybrid/frozen-validation.json) · [Candidate metrics](c16-100-hybrid/candidates.json)

| Method | Road IoU % | Δ pp | Precision % | Recall % | F1 % | FPR % | R2 IoU % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent ML | 77.18 | +0.00 | 85.42 | 88.89 | 87.12 | 4.27 | 38.77 |
| Original frozen rule | 77.76 | +0.58 | 86.16 | 88.86 | 87.49 | 4.02 | 39.78 |
| Frozen independent rule | 76.92 | -0.26 | 82.82 | 91.53 | 86.96 | 5.35 | 43.22 |
| Frozen paired rule | 77.20 | +0.02 | 83.46 | 91.13 | 87.13 | 5.08 | 43.38 |
| Context only | 77.44 | +0.26 | 85.79 | 88.84 | 87.29 | 4.14 | 43.10 |
| Context + tile height | 77.69 | +0.51 | 86.10 | 88.83 | 87.44 | 4.04 | 43.34 |

| Method | TP | FP | FN | TN |
|---|---:|---:|---:|---:|
| Independent ML | 1,260,305 | 215,198 | 157,461 | 4,822,317 |
| Original frozen rule | 1,259,822 | 202,436 | 157,944 | 4,835,079 |
| Frozen independent rule | 1,297,725 | 269,262 | 120,041 | 4,768,253 |
| Frozen paired rule | 1,292,046 | 255,969 | 125,720 | 4,781,546 |
| Context only | 1,259,554 | 208,645 | 158,212 | 4,828,870 |
| Context + tile height | 1,259,376 | 203,264 | 158,390 | 4,834,251 |

The original rule removed 21,379 false roads while introducing 8,617. It also recovered 5,689 missed roads and removed 6,172 correctly predicted roads. Its IoU gain came predominantly from fewer false positives. The historical paired rule recovered many more missed roads, but its net 40,771 extra false roads bought only 0.016 percentage points of pooled IoU. Matching each method's cutoffs reveals how much of a change comes from geometry, R2 context or a different operating point. [All 11 controls and four-way transitions](C16_100_HYBRID_ABLATIONS.md)

![Validation IoU by return](c16-100-hybrid/figures/validation-accuracy.png)

## Distance and second-return performance

Road IoU (%) is pooled separately within each echo or horizontal-distance band. Distance uses vehicle-frame XY range, with each upper boundary exclusive. The farthest band contains just 5,412 labeled road points. Its low IoU limits the case for deploying any of the methods as a reliable far-road classifier. [Point counts and metrics by slice](c16-100-hybrid/failure_modes.json) · [Candidate distance results](c16-100-hybrid/candidates.json)

| Method | R1 | R2 | 0–20 m | 20–40 m | 40–60 m | ≥60 m |
|---|---:|---:|---:|---:|---:|---:|
| Independent ML | 78.34 | 38.77 | 83.69 | 60.30 | 33.81 | 12.17 |
| Original frozen rule | 78.88 | 39.78 | 84.27 | 60.84 | 33.93 | 12.17 |
| Frozen independent rule | 78.04 | 43.22 | 83.68 | 60.00 | 37.64 | 17.16 |
| Frozen paired rule | 78.04 | 43.38 | 83.90 | 60.40 | 37.09 | 17.36 |
| Context only | 78.34 | 43.10 | 83.93 | 60.79 | 33.38 | 12.26 |
| Context + tile height | 78.58 | 43.34 | 84.12 | 61.12 | 33.70 | 12.31 |

Tile suppression raised R2 precision from 62.30% to 80.05% on validation and lowered R2 recall from 50.65% to 48.59%. The corresponding R2 IoU rose 4.58 points. Comparing against the matched contextual control isolates the tile's contribution to R2 IoU at 0.24 points. Most of the R2 gain came from the change in input and operating point. [Matched comparisons](C16_100_HYBRID_ABLATIONS.md)

![True and predicted classes, by method](c16-100-hybrid/figures/validation-confusions.png)

![Bird’s-eye view using the original XY coordinates of the first validation pair](c16-100-hybrid/figures/validation-cloud.png)

## Cost of the retained research option

With R1 input-buffer reuse, tile fusion took 6.57 / 7.79 / 8.01 ms p50/p95/p99 on the unrestricted 5090, or 148.3 paired frames/s. Under the 8 GiB allocator cap it took 6.68 / 7.88 / 8.21 ms, or 146.6 paired frames/s. Context without tiles took 4.10 ms p95 unrestricted and 4.02 ms capped. The tile and context runs each peaked at 26.17 MiB allocated by PyTorch and 636 MiB sampled GPU process memory. Peak host RSS was about 1,091 MiB and includes all 48 prepared pairs held for replay. In the tile stage profile, computing and aligning tile heights took 3.24 ms median, compared with 0.77 ms for the two CNN forwards. These workstation timings start with calibrated points and beam IDs in host RAM. [Complete timing matrix, memory and profiles](C16_100_PERFORMANCE.md)

## Development-test transfer after validation freeze

The following diagnostic scores 5,269,252 eligible points across 32 timestamps. The independent C16 confusion matrix exactly reproduces the archived development evaluation. Both candidates and the research choice were recorded before this replay. [Candidate lock](../../configs/hybrid/c16-100/selection.json) · [Frozen development metrics](c16-100-hybrid/frozen-development.json) · [Live candidate replay](c16-100-hybrid/development-candidates.json)

| Method | Road IoU % | Precision % | Recall % | FP | R2 IoU % | Scene 102436… IoU % | Scene 947242… IoU % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent ML | 78.38 | 91.22 | 84.78 | 73,160 | 37.22 | 81.65 | 71.53 |
| Original frozen rule | 79.40 | 92.87 | 84.55 | 58,176 | 38.87 | 81.50 | 74.81 |
| Frozen independent rule | 80.95 | 90.24 | 88.72 | 86,027 | 52.76 | 83.91 | 74.71 |
| Frozen paired rule | 80.53 | 90.69 | 87.80 | 80,839 | 33.23 | 83.87 | 73.43 |
| Context only | 78.31 | 91.40 | 84.54 | 71,332 | 32.22 | 81.61 | 71.36 |
| Context + tile height | 79.14 | 92.53 | 84.54 | 61,174 | 32.70 | 81.71 | 73.55 |

The tile candidate removed 11,986 net false roads and gained 0.75 pooled IoU points on development-test, while R2 lost 4.52 points. For R2 it removed 2,273 net false roads, but also lost 2,135 net true roads. On these scenes the old independent rule achieved the highest pooled and R2 IoU, while adding 12,867 net false roads. The ranking changed across cohorts. Two development scenes and three selection scenes cannot establish an operational false-positive budget or generalization to the deployment sensor.

## Verification

The full test suite passed 87 tests and 53 subtests. Two warnings came from the existing PyTorch ONNX exporter. The historical eight-segment checkpoint reproduced the published validation confusion counts for all four frozen methods. Running C16-100 validation again in a new directory reproduced both candidate configurations and the entire candidate metrics report byte-for-byte. The CLI also ran on a real pair using the optimized input buffer. [Regression and correspondence tests](../../tests/test_c16_100_hybrid.py) · [Optimization edge cases](../../tests/test_c16_100_optimizations.py)

Across 6,804,846 valid validation points, CUDA FP32 matched CPU PyTorch's decisions on all six methods. CPU ONNX Runtime differed on three independent-ML R2 decisions, all within 0.00000113 logit of the zero cutoff. The other five methods had zero decision changes. The largest absolute neural logit differences from CPU PyTorch were 0.00002098 for CUDA and 0.00001907 for ONNX. These comparisons check logit tolerance and separately count binary differences because the inclusive threshold can flip within floating-point roundoff. [CUDA parity](c16-100-hybrid/parity-cuda.json) · [ONNX parity](c16-100-hybrid/parity-onnx.json)

## Reproduce the study

Run from the repository root on the workstation that contains the model, prepared archive manifests, the three historical worktrees and the two Python environments. The full replay writes into a new directory, checks input digests, runs evaluation and export parity, creates figures, times the methods serially under each GPU budget, and runs the tests. The replay script defaults to `.venv-ml/bin/python` and `.venv-waymo/bin/python`. Set `ML_PYTHON` and `WAYMO_PYTHON` to use interpreters at other paths. It expects the existing Patchwork++ 1.4.1 CPython 3.10 package. Set `PATCHWORK_SITE` to its site-packages path if it is installed elsewhere. [Replay script](../../scripts/replay_c16_100_hybrid.sh) · [Individual benchmark commands and timing boundaries](C16_100_PERFORMANCE.md)

```bash
bash scripts/replay_c16_100_hybrid.sh runs/c16-100-hybrid-reproduction
```

For an accuracy-only replay with the frozen choices, use the ML environment. The development command calls the public label-free prediction path and then scores its outputs against the labels.

```bash
ML=.venv-ml/bin/python
OUT=runs/c16-100-hybrid-accuracy-reproduction
LOCK=configs/hybrid/c16-100/selection.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$ML" -m src.hybrid.c16_100_frozen --out "$OUT/frozen"
"$ML" -m src.hybrid.c16_100_diagnostics --stage diagnose --cache "$OUT/frozen" --output "$OUT/diagnostics"
"$ML" -m src.hybrid.c16_100_diagnostics --stage candidates --cache "$OUT/frozen" --output "$OUT/diagnostics"
"$ML" -m src.hybrid.c16_100_frozen --stage development --out "$OUT/development"
"$ML" -m src.hybrid.c16_100_replay --lock "$LOCK" development --output "$OUT/dev-candidates.json"
```

To inspect one pair using the frozen research configuration, this example finds the first validation timestamp and retains a distinct grid-coordinate array for each echo. Its NPZ output contains point-order logits and decisions. The model reads only identifiers and geometric inputs from the prepared archives.

```bash
readarray -t PAIR < <(.venv-ml/bin/python -c "from src.hybrid.c16_100_frozen import cohort; print(*[r['path'] for r in cohort('validation')[1][:2]], sep='\n')")
.venv-ml/bin/python -m src.hybrid.c16_100_replay --lock configs/hybrid/c16-100/selection.json \
  pair --candidate tile_suppression --reuse-context --first "${PAIR[0]}" --second "${PAIR[1]}" \
  --output runs/c16-100-hybrid-example/masks.npz
```

The raw run under `runs/c16-100-hybrid/` contains per-return evidence, input identities, and the unaggregated timing traces. The compact validation and development JSON reports in this document preserve the cohort, metrics and confusion counts independently of the ignored run directory. The tile-height candidate configuration uses schema 2 so the historical reader rejects it instead of silently dropping its correction. [Validation methods](../../src/hybrid/c16_100_frozen.py) · [New candidates](../../src/hybrid/c16_100_diagnostics.py) · [Algorithm walkthrough and worked example](ALGORITHM_EXPLANATIONS.md#suppress-elevated-returns-using-a-local-height-reference)
