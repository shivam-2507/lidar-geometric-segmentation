# Train C16 on all 798 Waymo training segments

This run trains RangeNet C16 from seed 42 on the full labeled training partition of Waymo Perception v2.0.1. It includes the [original 100 training segments](DATASET_100_SEGMENTS.md). The three validation segments, development tests and previously evaluated final scenes retain their original roles. Reusing those final scenes supports comparison with C16-100, but they have already been inspected.

Each scene contributes 16 labeled TOP timestamps chosen by the existing seed-42 ranking. Both returns are independent examples. The model uses calibrated, motion-compensated XYZ divided by 75 m and a validity channel on a 64 × 2650 grid. Under `road-v1`, road and lane markers (IDs 18 and 19) are positive. Invalid pixels and IDs 0 and 20 are ignored.

| Training setting | [C16-100](TRAINING_100_SEGMENTS.md) | [C16-798](../../configs/experiments/road-c16-798.json) |
|---|---:|---:|
| Training return images | 3,200 | 25,536 |
| Validation return images | 96 | 96 |
| Images per full batch | 4 | 729 |
| Maximum optimizer steps per epoch | 800 | 36 |
| Maximum optimizer steps over 18 epochs | 14,400 | 648 |

Each C16-798 epoch has 35 full batches and a final batch of 21. Four loader workers supply chunks of 27 images to a reusable GPU buffer to limit host memory use. The model processes each assembled batch in one forward and backward pass. The change in optimizer step count means this comparison cannot isolate the effect of more data.

The RTX 5090 sizing probe used BF16 training steps on repeated real examples with expandable CUDA allocations. Batch 729 left 785 MiB free and batch 730 left 739 MiB. The selection allowed 768 MiB of headroom. Available memory varies with other GPU workloads. The training history records peak allocated and reserved bytes since process start.

## Reproduce from the repository root

Use the [separate Waymo and CUDA environments](../ML_QUICKSTART.md). Downloading missing inputs requires licensed bucket access and Google Application Default Credentials. With the original workstation caches, the missing raw inputs totaled 139,021,230,194 bytes. Allow additional space for prepared archives. Omit `--download` if all inputs are available locally.

```bash
.venv-waymo/bin/python -m src.ml.discover_798 --download
.venv-waymo/bin/python -m src.ml.prepare_100 --segments 798
.venv-ml/bin/python -m src.ml.train_100 check --segments 798
```

The preflight checks the split, timestamps, source records and archive hashes. The shared preparation and training commands default to 100 segments, so keep `--segments 798` on both. To launch a fresh run, use an unused `runs/road-c16-798/` destination.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True .venv-ml/bin/python -m src.ml.train_100 launch --segments 798
```

AdamW starts at 0.001 with weight decay 0.01 and gradient norm limit 5. The trainer selects `best.pt` by pooled FP32 validation road IoU at threshold 0.5. It halves the learning rate after two consecutive epochs without improvement and stops after six. To recover from an interruption after a completed epoch, replace `launch` with `resume` to restore `last.pt`.

## Evaluate and export

Keep the 798-segment cache available. The comparison also requires the original `runs/road-c16-100/best.pt` and the `prepared/` and `final/` archives under `.cache/road-100/`. Run the FP32 comparison and matched batch-one benchmark on CUDA. ONNX parity runs on CPU.

```bash
.venv-ml/bin/python -m src.ml.evaluate_798 --device cuda --benchmark-seconds 120
```

Each model runs in a separate process for at least 120 seconds after warmup. The `benchmark.json` report measures preprocessing through point masks for each return and both returns together. A separate paired timing includes reading the prepared archives. Raw Waymo conversion and model loading are excluded.

Check `validation.json` and `final.json` for paired model metrics in `runs/road-c16-798/`. The same directory contains the ONNX export, its metadata and the real-scan parity report in `parity.json`.

## Remove the temporary dataset

After training, evaluation, export and release verification, remove only the new cache from the repository root. This removes downloaded components, the local plan and prepared archives. Rebuild them before rerunning the preflight. The original data, `.cache/road-100/`, experiment settings and `runs/road-c16-798/` remain in place.

```bash
rm -rf -- .cache/road-798/
```

## Workstation training record

The model completed 18 epochs in **23 min 42 s** on one RTX 5090. The training loops took 1,405.1 seconds including data loading, transfers and optimizer steps. Validation took 14.3 seconds. The wall clock also includes trainer setup and checkpoint writes. It excludes dataset discovery, preparation, the launcher's archive preflight, export and benchmarking. PyTorch peak allocation was 31,655,473,664 bytes and peak reservation was 31,732,006,912 bytes. The validation winner was epoch 17 (index 16), with 74.54% pooled road IoU.

All 25,536 training and 96 validation returns passed preparation checks. The 27 flagged second returns comprised 23 with less than 1% valid pixels and five without road points, with one return in both groups. All had supervised pixels and were retained.

[Source and timestamp ledger](../../configs/experiments/road-798-cohort.json) · [Preparation summary](c16-798/dataset-summary.json) · [Run settings with repository-relative paths](c16-798/run.json) · [Epoch history](c16-798/history.jsonl) · [Wall time](c16-798/timing.jsonl)

## Matched results and checkpoint

**C16-100 remains the preferred model.** C16-798 produced 6,407 more false road predictions and missed 6,667 more road points on the two held-out scenes. The timing differences are small in this single run. The three validation scenes were used for checkpoint selection. The two held-out scenes were previously scored for C16-100. These results do not establish generalization to new sensors.

| Metric | C16-100 | C16-798 |
|---|---:|---:|
| Validation road IoU | 77.18% | 74.54% |
| Held-out road IoU | 74.23% | 73.21% |
| Held-out precision | 92.39% | 91.66% |
| Held-out recall | 79.07% | 78.43% |
| Prepared pair to masks, median / p95 | 3.26 / 3.82 ms | 3.25 / 3.80 ms |
| Warm archive to masks, median / p95 | 5.50 / 6.48 ms | 5.47 / 6.45 ms |
| Sustained paired frames per second including archive reads and checks | 176.49 | 177.28 |
| Peak PyTorch GPU allocation / reservation | 26.17 / 46 MiB | 26.17 / 46 MiB |

The benchmark used one RTX 5090 at a 450 W power limit with driver 580.196.07, CUDA 12.8, PyTorch 2.11.0+cu128 and cuDNN 9.19. Each FP32 model warmed up on 20 returns, then replayed the same validation set for over 120 seconds with TF32 disabled. Process GPU memory sampled before and after each run was 652 MiB. Jetson latency and memory remain unmeasured.

[Checkpoint identity](c16-798/freeze.json) · [Validation](c16-798/validation.json) · [Held-out evaluation](c16-798/final.json) · [Benchmark](c16-798/benchmark.json) · [ONNX checks](c16-798/parity.json)

The [local ONNX export](c16-798/road-c16.onnx.json) passed the synthetic probes. On 96 real returns, 172 of 6,804,846 point logits exceeded the original tolerance (relative 0.0001, absolute 0.00001). The largest absolute error was 0.0000222. No road decisions changed. The strict comparison failed, so the release contains the PyTorch checkpoint only. Inspect the `passed` field in `parity.json` when reproducing this experiment. The evaluator completes the benchmark even if individual logits exceed tolerance.

Download the [private PyTorch release](https://huggingface.co/sh1vam10/waymo-road-c16-798/tree/4b07e23e357ef933de9038e486e837c21f8a5e39) with an authorized Hugging Face account.

```bash
hf download sh1vam10/waymo-road-c16-798 --revision 4b07e23e357ef933de9038e486e837c21f8a5e39 --local-dir .cache/models/c16-798
(cd .cache/models/c16-798 && sha256sum -c SHA256SUMS)
```

After cleanup, reproduce evaluation with the original C16-100 data and checkpoint plus the downloaded C16-798 checkpoint. Choose a fresh output directory.

```bash
.venv-ml/bin/python -m src.ml.evaluate_798 --run .cache/models/c16-798 --replay docs/project/c16-798/freeze.json --output .cache/replay-798 --device cuda --benchmark-seconds 120
```
