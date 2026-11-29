# Eight versus 100 training scenes

The primary comparison measures the effect of adding training scenes to the four-channel C16. Each checkpoint runs independently on each physical TOP return at probability 0.5. The checkpoint with the highest pooled validation road IoU wins within each run. Both checkpoints use the same three validation scenes, timestamps and operating point. Every timestamp stays paired. Ground geometry, fusion, contextual second-return input and threshold sweeps would change the comparison.

## Matched results

| Cohort | Training scenes | Road IoU | Precision | Recall | F1 | Second-return IoU | False roads | Missed roads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Development test | 8 | 65.67% | 79.03% | 79.53% | 79.28% | 0.52% | 189,186 | 183,488 |
| Development test | 100 | 78.38% | 91.22% | 84.78% | 87.88% | 37.22% | 73,160 | 136,427 |
| New final test | 8 | 69.25% | 87.14% | 77.12% | 81.83% | 4.81% | 118,256 | 237,773 |
| New final test | 100 | 74.23% | 92.39% | 79.07% | 85.21% | 15.71% | 67,737 | 217,551 |

Both models scored the same 64 final-test returns. On those two scenes the larger training set improved pooled road IoU by 4.99 percentage points and second-return road IoU by 10.90 points. The improvement held on each final scene. Second-return performance remains substantially lower than first-return performance. [Development breakdown](../../runs/road-c16-100/development.json) · [Final breakdown](../../runs/road-c16-100/final.json)

## Historical reference

| Published eight-scene C16 | Development test | Previously inspected fresh scenes |
|---|---:|---:|
| Road IoU | 65.67% | 60.84% |
| Precision | 79.03% | 89.28% |
| Recall | 79.53% | 65.64% |
| Second-return road IoU | 0.52% | 1.54% |
| False road points | 189,186 | 99,884 |
| Missed road points | 183,488 | 435,275 |

These figures come from the historical independent neural control. The new final test uses two different scenes. The historical two-scene fresh score has a different denominator from the new final test. Both models must therefore be replayed on the new final cohort. [Development report](hybrid/retrained-frozen-evaluation.json) · [Prior fresh-scene report](release/paired-final.json)

The new comparison code was checked on all 64 development-test returns by supplying the same historical weights on both sides. Pooled, per-segment and per-return results exactly reproduced the published counts. A validation control also replayed the historical ONNX graph on 6,804,846 valid points. Its maximum absolute point-logit difference from CPU PyTorch was 0.00001145, with zero changed decisions. The RTX worker completed an inference-only smoke test under the 8 GiB allocator cap using the historical weights. A comparison between different weights requires the new checkpoint.

## Checkpoint freeze and matched scoring

From the repository root after manual training, freeze the validation-selected weights and the reserved final IDs. The command checks the complete training dataset, the candidate's training manifest digest, both model contracts and the original checkpoint digest. Each comparison report is written once. Keep the freeze with the model and dataset manifests.

```bash
ML=.venv-ml/bin/python
"$ML" -m src.ml.compare_100 freeze
"$ML" -m src.ml.compare_100 development
```

The defaults point to the original checkpoint and development manifest in `.cache/worktrees/road-generalization`. On a relocated checkout, pass `--baseline` and `--manifest` to use those artifacts at their new paths. Validation and development timing/scoring verify the exact published archive identities. Both checkpoints score the same prepared bytes. Road-v1 excludes IDs 0 and 20, includes 18 and 19 as road and treats the other eligible IDs as negative.

Reports under `runs/road-c16-100/` contain pooled IoU, precision, recall, F1, TP/FP/TN/FN, per-scene and per-return breakdowns, and horizontal vehicle-frame distance bands [0, 20), [20, 40), [40, 60) and ≥60 m. FP is a false road, FN is a missed road. Read pooled changes alongside the second-return denominator, second-return recall and each scene's IoU. A two-scene final test gives limited evidence about deployment generalization.

## Open the new final cohort after the freeze

```bash
CUDA_VISIBLE_DEVICES='' TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  .venv-waymo/bin/python -m src.ml.prepare_final_100 --download
.venv-ml/bin/python -m src.ml.compare_100 final
```

The first command verifies the frozen checkpoint and plan before accessing any final inputs. It reuses checked local objects and retrieves missing objects at their pinned GCS generations. The same seed-42 timestamp rule selects 16 paired timestamps per scene. The second command writes `runs/road-c16-100/final.json` with both checkpoints' results. Development-test and final results have separate files.

## RTX 5090 performance and export

```bash
ML=.venv-ml/bin/python
"$ML" -m src.ml.compare_100 benchmark
"$ML" -m src.ml.export --checkpoint runs/road-c16-100/best.pt --output runs/road-c16-100/road-c16.onnx
"$ML" -m src.ml.compare_100 parity
```

Use an idle RTX 5090 for the matched benchmark. Each checkpoint gets a fresh process, a warmup and at least 120 seconds across the same 48 validation frames. Inference uses FP32 with TF32 disabled, one return at a time. Per-return measurements include input packing, transfers, the forward pass and point gathering. The paired replay reports both prepared-frame time and warm archive-to-both-masks time. The report includes p50/p95/p99, throughput, host RSS, peak PyTorch allocation and reservation, sampled NVIDIA process memory, device, driver and power limit. The 8 GiB budget caps the PyTorch allocator. Separate process-memory observations include CUDA overhead and can miss transient peaks.

### Measured RTX 5090 replay

| Training scenes | Paired p50 (ms) | Paired p95 (ms) | Paired p99 (ms) | Frames/s | Peak Torch reserved (MiB) | Peak host RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 5.61 | 6.74 | 7.03 | 172.4 | 46.0 | 965 |
| 100 | 5.60 | 6.70 | 7.00 | 172.8 | 46.0 | 966 |

These timings include warm archive reads, both serial batch-one predictions and both output masks, measured once per checkpoint. Both passed the 8 GiB feasibility check. The report also gives per-return timings and paired timings with archive reads excluded. [Workstation benchmark](../../runs/road-c16-100/benchmark.json)

The parity command compares candidate FP32 CPU PyTorch and CPU ONNX Runtime logits at the same valid pixels across all 96 validation returns. It checks numerical tolerances and counts changed decisions at threshold 0.5. The 100-scene export passed the original real-data logit tolerances (absolute 0.00001, relative 0.0001) across 6,804,846 valid points. The largest absolute logit difference was 0.00001907. Three second-return decisions changed, each within 0.00000113 logit of the zero cutoff. Every first-return decision matched. [Validation parity report](../../runs/road-c16-100/parity.json)

For the two synthetic export probes, the exporter allows an absolute FP32 logit floor of 0.00005 with relative tolerance 0.0001, and separately bounds absolute probability error to 0.0000125. Both probes produced identical binary decisions across backends for this checkpoint. Metadata and the deployment probe are published with the graph after the checks pass. [Export metadata](../../runs/road-c16-100/road-c16.onnx.json)
