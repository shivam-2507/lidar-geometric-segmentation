# Train the 100-segment C16 on the RTX 5090

The manual launcher trains one new RangeNet C16 from seed 42. It reads the validated 100-segment training manifest, selects the checkpoint on the original three validation segments, and writes to `runs/road-c16-100/`. The previous eight-segment checkpoint stays in `.cache/worktrees/road-generalization/runs/expanded/base/best.pt`, SHA-256 `b585e9ad7772d22b393772285052bd873ddbe43369024d93c8bd5d85a07c7c73`.

## Fixed experiment

| Setting | Eight-segment baseline and 100-segment run |
|---|---|
| Input and output | Independent TOP returns. Four FP32 channels of calibrated, motion-compensated XYZ divided by 75 m and binary validity. Input shape 4 × 64 × 2650, output one logit per pixel. |
| Architecture | RangeNet with base width 16 and 72,225 trainable parameters. |
| Supervision | Unweighted mean binary cross-entropy with logits over supervised pixels. Road and lane marker (IDs 18, 19) are positive. IDs 0, 20 and invalid pixels are ignored. |
| Optimizer | AdamW, initial LR 0.001, weight decay 0.01, PyTorch default betas (0.9, 0.999), gradient norm limit 5. |
| Training | BF16 autocast, batch size 4, 4 loader workers, seed 42, shuffle seed 42 + epoch, deterministic PyTorch algorithms. No augmentation. |
| Validation | FP32, three fixed segments × 16 timestamps × two returns. Best strictly improving pooled road IoU at probability threshold 0.5 wins. |
| LR scheduler | ReduceLROnPlateau maximizing validation IoU, factor 0.5, patience 1, threshold 0. Two consecutive nonimproving epochs trigger a reduction. |
| Stopping | At most 18 epochs. Early stop after six consecutive epochs without improvement. |

These settings were checked against the historical `runs/expanded/base/run.json`, logs and trainer at revision `b65aee83dd76ddfce0a2932562531848a291eb87`. Epoch budget stays fixed. With complete supervised batches, each new epoch has 800 optimizer updates versus 64 for eight segments, for maxima of 14,400 versus 1,152 updates. Early stopping and wholly ignored batches can reduce those counts. This compares equal passes over each corpus with a 12.5× difference in possible optimization steps. [Experiment settings](../../configs/experiments/road-c16-100.json) · [Model contract](../../configs/waymo-road-small.json) · [Trainer](../../src/ml/train.py)

## Dataset gate and manual commands

Run these commands in Bash at the repository root using the CUDA-enabled ML environment. The preparation command and data prerequisites are in the dataset guide. The launcher expects `.cache/road-100/plan.json`, `.cache/road-100/prepared/manifest.json`, and `.cache/road-100/prepared/dataset-summary.json`. It rechecks the completion receipt, manifest and plan digests, identities, all train/validation archive hashes, the fixed 96 validation return identities, historical exclusions and the two reserved final IDs. A partial dataset stops at this gate. [Discovery and preparation](DATASET_100_SEGMENTS.md) · [Validation](DATASET_VALIDATION.md)

The completed workstation dataset passed the launcher's read-only preflight. A four-example batch from a newly added training scene loaded through the normal SDK-free DataLoader and produced finite 4 × 1 × 64 × 2650 logits with the original C16 in inference mode. It contained two first and two second returns. The ML environment includes PyTorch 2.11.0+cu128, ONNX 1.23.2 and ONNX Runtime 1.23.2.

To recheck readiness before starting the GPU run:

```bash
.venv-ml/bin/python -m src.ml.train_100 check
```

When ready, launch the experiment in the foreground:

```bash
.venv-ml/bin/python -m src.ml.train_100 launch
```

In a second terminal, display the three most recent completed epochs, including validation road IoU, loss and learning rate. The log appears after the first validation pass.

```bash
watch -n 5 'tail -n 3 runs/road-c16-100/history.jsonl'
```

An epoch is committed when `last.pt` has been atomically published. If interrupted after that point, explicitly continue from the most recent completed epoch:

```bash
.venv-ml/bin/python -m src.ml.train_100 resume
```

The resume command verifies manifest, model and optimizer settings and restores weights, optimizer, scheduler, scaler, random state, best-validation record and epoch history. An interruption during an epoch repeats that epoch. A fresh launch refuses an existing run. If interrupted before the first checkpoint, preserve that incomplete run by moving its directory aside, then explicitly use `launch` again.

## Outputs

| Path under `runs/road-c16-100/` | Contents |
|---|---|
| `best.pt` | Checkpoint selected on fixed validation road IoU |
| `last.pt` | Latest committed epoch and resume state |
| `history.jsonl` | One completed epoch per line |
| `run.json`, `config.json` | Resolved arguments, manifest digest, runtime and model configuration |
| `road-c16.onnx`, `road-c16.onnx.json`, `road-c16.onnx.validation.npz` | Exported graph, provenance and numerical probe produced by the export command |

After training, freeze both checkpoint identities and evaluate on the previously inspected development-test cohort:

```bash
.venv-ml/bin/python -m src.ml.compare_100 freeze
.venv-ml/bin/python -m src.ml.compare_100 development
```

Export the selected model with the existing fixed-batch-one ONNX exporter:

```bash
.venv-ml/bin/python -m src.ml.export --checkpoint runs/road-c16-100/best.pt --output runs/road-c16-100/road-c16.onnx
```

Export compares PyTorch and ONNX Runtime outputs on seeded valid/invalid inputs and an all-zero frame. The comparison protocol covers independent final scoring, both returns, distance slices, and the 8 GiB RTX benchmark. [Evaluation and benchmark commands](EXPERIMENT_COMPARISON.md)
