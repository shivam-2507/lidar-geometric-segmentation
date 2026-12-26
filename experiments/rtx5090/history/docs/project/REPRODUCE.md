# Reproduce the workstation study

Use Bash at the repository root. The saved reports and figures can be reviewed directly. Inference replay requires the user-held, four-channel expanded **base/best.pt** with SHA-256 `b585e9ad7772d22b393772285052bd873ddbe43369024d93c8bd5d85a07c7c73`. The historical one-scene pilot checkpoint in `runs/road-c16/` has different weights. Source Waymo objects require licensed data access. This repository tracks the settings, identities, object digests, aggregate results and derived figures. Checkpoints and LiDAR archives remain local.

## Existing research checkout

This checkout also contains a verified local model bundle at `runs/portfolio-release/road-c16-inference.tar.gz`. It packages the exact checkpoint, both frozen-rule configurations, the exported ONNX graph, metadata and numerical probe. Its SHA-256 is `d2e824a5c11491a155e18c6fe94a0a31d648a1ccb7703bcc54f6f91cfd771807`. After extracting it into a fresh directory, set `CKPT` to its `best.pt` for replay. The public source tree contains the artifact inventory. [File checksums](release/model-artifacts.json)

```bash
ML=.venv-ml/bin/python
SDK=.venv-waymo/bin/python
WORKTREE=.cache/worktrees/road-generalization
CKPT="$WORKTREE/runs/expanded/base/best.pt"
DEV="$WORKTREE/.cache/expanded/manifest.json"
FINAL=.cache/release-prepared/manifest.json
PAIR=configs/hybrid/paired-c16.json
OUT=runs/portfolio-replay
mkdir -p "$OUT"
sha256sum "$CKPT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The SDK preparation environment used Linux Python 3.10, Waymo SDK 1.6.7 and TensorFlow 2.13. The ML environment used PyTorch 2.11.0+cu128, NumPy 2.2.6, ONNX 1.23.2 and ONNX Runtime 1.23.2. Install the SDK pins separately from the ML dependencies. Add pytest for the checks and Matplotlib for drawing figures. Only the workstation performance measurements require CUDA. [Environment setup](../ML_QUICKSTART.md) · [SDK pins](../../src/colab_setup/requirements.txt) · [ML dependencies](../../requirements-ml.txt)

## Prepare on another machine

Provide the five local Parquet components per evaluation scene in official `validation/<component>/<segment>.parquet` layout. Development replay uses the three validation and two development-test scenes. Final replay uses two more scenes whose raw object names and SHA-256 values are pinned. Training scenes are recorded in the exposure ledger and can be omitted from replay inputs. Multiple `--root` arguments can resolve components from existing directories. The planning command reads filenames. The calibrated producer uses TOP pixel and vehicle poses, both returns, seed 42 and the original timestamp selection. A rerun verifies and reuses prepared archives. [Scene roles](../../configs/hybrid/release-scenes.json) · [Final source objects](release/final-preparation.json) · [Preparation](../../src/ml/prepare_cohort.py)

```bash
# Set RAW to the directory with the official split subdirectories.
for GROUP in development final; do
  "$SDK" -m src.ml.prepare_plan --ledger configs/hybrid/release-scenes.json \
    --group "$GROUP" --root "$RAW" --output "$OUT/jobs-$GROUP.json"
  CUDA_VISIBLE_DEVICES='' TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
    "$SDK" -m src.ml.prepare_cohort --jobs "$OUT/jobs-$GROUP.json" \
    --output "$OUT/prepared-$GROUP" --returns 1 2 --seed 42 --max-frames-per-segment 16
done
DEV="$OUT/prepared-development/manifest.json"
FINAL="$OUT/prepared-final/manifest.json"
```

Absolute raw source paths can change the manifest digest. The portable ledger verifies segment, timestamp, return and exact archive digest independently of those paths. Rebuilds with different array formats, timestamps or archive bytes need investigation. [Archive ledger](../../configs/hybrid/release-archives.json)

In the research checkout, the two approved final-scene downloads occupy approximately 375 MiB in `.cache/release-scenes`. Its `jobs.json` already points to all ten files. The existing `.cache/release-prepared` manifest can be replayed directly.

## Replay the study and the public predictor

The independent frozen-transfer replay, validation weight grid and sidewalk diagnostic have separate commands. The paired study below recreates the validation selection in a fresh output file, compares it to the published freeze, and applies it to both evaluation cohorts. Final scene scores are now public within this repository. Future model changes need another independent evaluation. [Independent ablation commands](RETRAINED_EVALUATION.md)

```bash
common=(--checkpoint "$CKPT" --transfer configs/hybrid/retrained-c16-rule.json
        --ledger configs/hybrid/release-scenes.json --archives configs/hybrid/release-archives.json
        --frozen "$OUT/paired-c16.json")
"$ML" -m src.hybrid.paired_study select --manifest "$DEV" "${common[@]}" --output "$OUT/validation.json"
cmp "$PAIR" "$OUT/paired-c16.json"
"$ML" -m src.hybrid.paired_study dev-test --manifest "$DEV" "${common[@]}" --output "$OUT/dev-test.json"
"$ML" -m src.hybrid.paired_study final --manifest "$FINAL" "${common[@]}" --output "$OUT/final.json"
```

This example selects the first complete validation pair by scene, time and laser. The public predictor accepts archives without semantic labels. Each output contains the source pixel indices, fused logits and binary road decisions for each return. The `--device cuda` option runs the checkpoint on the workstation GPU.

```bash
mapfile -t echoes < <("$ML" - "$DEV" <<'PYTHON'
import json
import sys
from src.hybrid.paired_study import frames
with open('configs/hybrid/release-scenes.json') as stream:
    scenes = json.load(stream)['val']
_, pair = next(frames(sys.argv[1], 'val', scenes))
for row in pair:
    print(row['path'])
PYTHON
)
FIRST=${echoes[0]}
SECOND=${echoes[1]}
"$ML" -m src.hybrid.paired_return --checkpoint "$CKPT" --frozen "$PAIR" \
  --first "$FIRST" --second "$SECOND" --output "$OUT/frame.npz"
```

Use `--frozen configs/hybrid/independent-c16.json` for the simpler validation-tuned global rule. It runs the CNN independently on each return, uses geometry weight 4 and applies threshold .4 to both echoes. [Tuned independent settings](../../configs/hybrid/independent-c16.json)

## Verify export, figures and tests

```bash
"$ML" -m src.ml.export --checkpoint "$CKPT" --output "$OUT/road.onnx"
"$ML" -m src.hybrid.verify_pair --manifest "$DEV" --checkpoint "$CKPT" --onnx "$OUT/road.onnx" \
  --frozen "$PAIR" --reference docs/project/release/paired-validation.json \
  --output "$OUT/onnx-verification.json" --example "$OUT/validation-example.npz"
"$SDK" -m src.hybrid.release_figures point-cloud --example "$OUT/validation-example.npz" \
  --output "$OUT/point-cloud.png"
"$SDK" -m src.hybrid.release_figures tradeoff --output "$OUT/accuracy-latency.png"
"$ML" -m pytest -q
```

The parity check compares actual paired predictions and fused scores for all 96 validation returns. The figures read the first validation frame in key order and the archived accuracy/timing reports. The benchmark guide provides commands for fresh RTX 5090 replays, the 8 GiB allocator test, and stage-level profiling. [Measured results and commands](PERFORMANCE.md)

The selected checkpoint already exists. **No new training is required** for these experiments. The original training configuration, run history and model-selection records belong to the historical training revision `b65aee83dd76ddfce0a2932562531848a291eb87` in the local `ml/road-generalization` branch. That study used eight training scenes, batch size four, BF16 and a validation-driven learning-rate schedule. An independently trained checkpoint will have its own identity and needs its own freeze and evaluation.

## Future Orin Nano run

The paired predictor also accepts a TensorRT engine whose metadata includes the originating checkpoint digest. Build the exported graph on the target with the matching TensorRT 10 / JetPack environment. The engine and validation-probe metadata must travel together. A single-frame smoke test is only the first step. Compare FP16 point decisions on complete scenes, then measure sustained batch-one, two-return latency, power, thermals and shared system RAM with the actual sensor and power mode.

```bash
python -m src.ml.tensorrt_runtime --onnx road.onnx --output road.engine --precision fp16
python -m src.hybrid.paired_return --engine road.engine --frozen configs/hybrid/paired-c16.json \
  --first "$FIRST" --second "$SECOND" --output frame.npz
```
