# Checkout audit · 26 November 2026

This audit records the November 26 checkout. The subsequent workstation release includes the retrained checkpoint, fresh final scenes, matched RTX benchmarks and export checks. [Eight-scene study](FINAL_REPORT.md) · [C16-100 results](C16_100_HYBRID_RESULTS.md)

**The saved road checkpoint is usable.** Independent CPU replay of the reconstructed validation segment gave **57.9563% road IoU** on 60 returns. The historical training log reports **57.9585%** at its selected epoch. Those results describe one validation segment. Independent test quality, Patchwork++ and hybrid results, and sustained Jetson performance remain open.

## Artifact and split evidence

Audited local `main` at `1ea6e68` with the user's existing changes to `src/ml/prepare.py`, `docs/ML_QUICKSTART.md` and untracked `system_plan.md`. The ignored `runs/road-c16/` holds `config.json`, `run.json`, 30 sequential epoch records in `history.jsonl`, and loadable `best.pt` and `last.pt`. The run records RTX 5090, PyTorch 2.11.0+cu128, CUDA 12.8, BF16 training, batch size 4, AdamW learning rate 0.001 and seed 42. The checkpoint/config describe C16, 64 × 2650, XYZ scale 75 m, threshold 0.5 and policy `road-v1`.

| Split in original manifest | Official source | Segment | NPZ indices inclusive | Rows |
| --- | --- | --- | --- | ---: |
| Train | training | `10017090168044687777_6380_000_6400_000` | 0–59 | 60 |
| Validation | validation | `10203656353524179475_7625_000_7645_000` | 60–119 | 60 |
| Reserved local test | validation | `1024360143612057520_3580_000_3600_000` | 120–179 | 60 |

The path saved in the run, `prepared-road-retry/manifest.json`, and its original NPZ files are absent from this checkout. All 15 Parquets named by `.cache/jobs.json` exist locally. Reconstructing the ordered JSON rows from the three jobs and the producer's numbering/serialization yielded the exact manifest SHA-256 stored in **both** checkpoints. This establishes **180 distinct archive paths with disjoint segment assignments**. Train and validation each have 30 distinct TOP frame keys. Two returns per frame is consistent with the producer, the original manifest counts and the source file row counts. Both returns were independently regenerated for validation. The manifest has no timestamp, laser, return index or payload digest per row, so it cannot attest the historical contents of every archive. Test inspection was limited to metadata. No test points, label values or scores were used for model selection or this audit.

| Evidence | SHA-256 |
| --- | --- |
| Reconstructed historical manifest | `c9d2a96e01f6e5b9828827c96b062be6477cb3630e6fe53691d39f8a8ea14962` |
| Best checkpoint | `4b5c5e38a60d40e2212e8d5b5f9b468ea03a46da57a103fe92177e90f773290a` |
| Last checkpoint | `6bb67b17fd832962df204ec2e608491ec367ce9cdd85bcf18df60ef535855dbc` |

One segment per split gives little evidence of scene-to-scene generalization. The code enforces segment boundaries inside one manifest. A later standalone evaluation can still use a different manifest containing a training segment. Record model training segments, development exposures, a frozen split ledger and source/archive digests across experiments. `train` checks the manifest hash on resume. `evals` checks the archive segment against its row but does not bind the eval population to training provenance or call the archive validator.

## Accuracies actually available

| Source | Road IoU | Precision | Recall | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | --- |
| Saved validation log, best epoch 20 of 30 (index 19) | 57.9585% | 69.3492% | 77.9184% | 1,611,749 / 482,731 / 309,525 / 1,092,207 |
| Independent CPU replay, same checkpoint, batch one | 57.9563% | 69.3466% | 77.9177% | 1,611,693 / 482,787 / 309,534 / 1,092,198 |
| Saved validation log, final epoch (index 29) | 40.2729% | 82.1049% | 44.1480% | 1,959,602 / 134,878 / 782,895 / 618,837 |

The CPU replay rebuilt **30 return-1 and 30 return-2 samples** in a fresh temporary directory. Of **3,516,155 valid points**, the unchanged policy scored **3,496,212** (1,401,732 road, 2,094,480 non-road). The CPU and saved GPU results differ by about 0.0022 percentage points of IoU. Their supports match. The original arrays and per-point GPU predictions are unavailable to attribute the small difference. Best and last are materially different models for evaluation.

The trained ONNX graph and CPU PyTorch checkpoint also ran on every regenerated validation return. ONNX Runtime and PyTorch agreed on **all 3,516,155 point decisions** at threshold 0.5. The largest absolute difference across dense output logits was 0.00000631810. The paired CPU comparison used the same input tensors. TensorRT needs its own target-device probe and real-return comparison.

The local ignored directory `runs/audit-road-c16-20261126/` holds the trained `road.onnx`, its JSON and numerical-probe sidecars, `torch-val.json`, `onnx-val.json` and `provenance.json` with the checkpoint, config, parser, preparation source, validation manifest and 60 archive digests. These artifacts can be reused by A and D. The regenerated validation NPZs are temporary and can be recreated below. The reconstruction's validation-only manifest digest is `04ce01ce8fd98274b567273707fc9dfc5f97a1c32b08fa0dad4273afe5d67172`.

## Functional checks and gaps

| Component | Evidence here | Remaining validation or missing work |
| --- | --- | --- |
| Waymo SDK conversion | Local Python 3.10 / SDK 1.6.7 / TF 2.13.0. Notebook validation helper passed on real training TOP frame 1550083469745187. Return 1 had 154,450 valid / 153,661 nonzero labels. Return 2 had 11,041 / 10,698. Checked finite XYZ, SDK Cartesian agreement, feature/label order, mismatched keys, incomplete poses, bad label dimensions and label-free conversion. | One training frame for direct coordinate comparison, plus structural checks on all 60 regenerated validation returns. Colab authentication/cache workflow and deployment sensor calibration were outside this local run. |
| Voxel ground classifier | Horizontal, vertical, sparse, duplicate, collinear and empty inputs, negative keys and radius-two diagonal grouping checked. A seeded return-1 training-frame smoke test gave 8,001 occupied voxels, 2,214 ground voxels and 84 regions, with 38,142 points inheriting ground. | No ground reference or confidence calibration. Current RANSAC and full-cloud mask per occupied voxel are CPU costs. One exploratory desktop run spent 27.853 s in classification; grouping and reprojection each took under 0.08 s. This identifies a profiling priority. Target latency requires device measurements. |
| Learning | Trained checkpoints load on CPU. Masked BCE, validation selection, archive loading, inference, metrics and split guards are implemented. Independent best-checkpoint CPU validation above. | Wider cohorts, per-segment error reports, confidence calibration, live CUDA resume and strict reproducibility across backends. Existing train and eval can run on CPU (`--amp off` for CPU training); CUDA needs a compatible GPU, driver and PyTorch build. |
| ONNX and ML tests | All 15 tests in `tests/test_ml.py` passed, including the new regression for split selection. Trained opset-17 ONNX export passed random and zero CPU checks against PyTorch. Exporter recorded random-probe max absolute logit error 0.00000572205, ONNX 1.23.2, ONNX Runtime 1.23.2. | Trained graph SHA-256 `254927470f3e46ec3c08f7a7b403941c943f00f7e1ae1bb7434b6000eb4a215f`. PyTorch emitted a deprecation warning for the explicitly selected legacy exporter. Revalidate future exporter changes. |
| Jetson replay | Source implements target build, engine/ONNX hashes, probe validation, static I/O checks, synchronous PyCUDA runner, prediction and batch-one benchmarking. CPU synthetic CLI replay exercised by tests. | No target engine or Jetson telemetry found. FP16/FP32 decision parity, full-frame latency, memory, power, thermal behavior and accuracy on deployment sensor are unmeasured. |
| Hybrid and comparisons | Existing geometric benchmark maps a voxel flag back to every point. Aligned branch input and original pixel order make a common interface feasible. | Patchwork++, per-point geometric evidence/fit validity API, retained neural scores, fixed/adaptive fusion, ground truth policy, paired evaluator and full-frame telemetry need implementation. |

Run record, history and checkpoint tensors supersede the older “no trained ML classifier or training loop” description in AGENTS.md and the earlier implementation-time snapshot in the ML report. The draft's three classes, confidence, adaptive fusion and traversability are prospective. Raw ID 20 is ignored in today's binary policy. The geometric algorithm fits one plane per eligible voxel. The legacy local demo uses approximate angles and zero-based row 5, despite the row-0 guidance. The tracked Colab notebook enables its optional classifier by default and contains saved stream outputs. This audit leaves the user's notebook and plan intact.

## Tooling and environment boundaries

| Activity | Existing entry points | Dependencies and access |
| --- | --- | --- |
| Local calibration/preparation | `src.ml.prepare`, `src.data_parser.convert_waymo_frame`, notebook sections 2–4 | Local Parquet files, Linux x86_64 Python 3.10 SDK pins, TensorFlow and PyArrow. Can run with CUDA hidden. Fresh Colab setup and cloud fetch additionally need network, Drive/GCP access and credentials. |
| Geometry | `src.voxelizer.voxel_classification`, `src.region_growing.VoxelUF`, `src.main`, `src.ml.benchmark --geometric` | Core geometry is NumPy/CPU. Legacy demo adds Parquet dependencies and optional Matplotlib/Open3D display. Keep the geometric visualization environment's NumPy constraint. |
| Training/accuracy | `src.ml.config`, `validate_data`, `train`, `evals`, `predict --checkpoint` under `src.ml` | SDK-free NPZ replay. CPU for functional checks. Training target is RTX 5090 with compatible CUDA-enabled PyTorch. Only package installation needs network when data and wheels are local. |
| Deployment | `src.ml.export`, `src.ml.tensorrt_runtime`, `src.ml.predict --engine`, `src.ml.benchmark` | Export needs PyTorch, ONNX and CPU ONNX Runtime. Target-specific build/run needs JetPack 6, matching TRT 10.x, PyCUDA and NVIDIA driver. No Torch/Waymo SDK on the edge path. Fetch/build Patchwork++ separately when implementing its adapter. |

The audit environment had local SDK and ML venvs. The ML venv held PyTorch but lacked pytest and ONNX dependencies. The audit installed test/export dependencies under a fresh temporary directory and used CPU for replay/export. Deployment hardware access and its installed software, power mode and cooling are still needed.

## Reproduce the evidence

From the repository root, reproduce the historical manifest digest without opening any archive or Parquet payload. This reconstructs metadata in memory only.

```bash
.venv-ml/bin/python - <<'PY'
import hashlib, json
from pathlib import Path
import torch

jobs = json.loads(Path('.cache/jobs.json').read_text())
rows = []
for job in jobs:
    for _ in range(60):
        rows.append(dict(path=f'{len(rows):08d}.npz',
                         segment=Path(job['lidar']).stem, split=job['split']))
digest = hashlib.sha256((json.dumps(rows, indent=2) + '\n').encode()).hexdigest()
for name in ('best', 'last'):
    ckpt = torch.load(f'runs/road-c16/{name}.pt', weights_only=True, map_location='cpu')
    assert digest == ckpt['manifest_sha256']
print(len(rows), digest)
PY
```

To reproduce the CPU result, use an empty scratch directory on a machine with these local inputs, the two working venvs and enough temporary space. The filtered job creates new validation-only archive names and a new manifest hash. Do not use that manifest to resume the pilot run.

```bash
export AUDIT_DIR="$(mktemp -d)"
python3 - <<'PY'
import json, os
from pathlib import Path

jobs = Path('.cache/jobs.json').resolve()
selected = [j for j in json.loads(jobs.read_text()) if j['split'] == 'val']
assert len(selected) == 1
assert Path(selected[0]['lidar']).stem == '10203656353524179475_7625_000_7645_000'
for job in selected:
    for key in ('lidar', 'labels', 'calibration', 'lidar_pose', 'vehicle_pose'):
        job[key] = str((jobs.parent / job[key]).resolve())
(Path(os.environ['AUDIT_DIR']) / 'jobs.json').write_text(json.dumps(selected))
PY

CUDA_VISIBLE_DEVICES="" .venv-waymo/bin/python -m src.ml.prepare \
  --jobs "$AUDIT_DIR/jobs.json" --output "$AUDIT_DIR/val" --returns 1 2
.venv-ml/bin/python -m src.ml.validate_data --manifest "$AUDIT_DIR/val/manifest.json" \
  --config runs/road-c16/config.json --split val
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv-ml/bin/python -m src.ml.evals \
  --manifest "$AUDIT_DIR/val/manifest.json" --checkpoint runs/road-c16/best.pt \
  --device cpu --split val --output "$AUDIT_DIR/torch-val.json"
```

The additive `validate_data --split` option checks the entire manifest for leakage/duplicate paths before opening only selected archives. Omitting it retains the prior all-archive validation. The new regression uses an unavailable reserved test archive to verify this boundary, rejects an empty requested split and still detects cross-split segment leakage. Runtime and learning behavior are unchanged by this validator option.

[Interfaces](INTERFACES.md) · [Implementation plan](IMPLEMENTATION_PLAN.md) · [Benchmark protocol](BENCHMARK_PROTOCOL.md)
