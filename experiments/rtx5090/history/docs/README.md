> **Historical documentation:** these setup commands refer to the pinned pre-reorganization checkout. Notebook/Colab tooling is no longer part of the active repository. See [current setup](../../../../README.md) and [exact replay instructions](../../../README.md).

# LiDAR segmentation documentation

**C16-100 is the preferred low-latency road model.** It evaluates each Waymo TOP return independently. The paired tile-height rule is a research alternative that reduced false-road predictions on validation and development-test. Its second-return IoU gain on validation reversed on development-test. Jetson Orin Nano performance remains unmeasured. [C16-100 results and limitations](project/C16_100_HYBRID_RESULTS.md)

[C16-798 training, benchmark and private checkpoint](project/TRAINING_798_SEGMENTS.md) covers all 798 training segments. With batch 729, it scored 73.21% held-out road IoU compared with 74.23% for C16-100.

## C16-100 results and reproduction

| Question | Record |
|---|---|
| How did training on 100 scenes affect evaluation on held-out scenes? | [Eight versus 100 training scenes](project/EXPERIMENT_COMPARISON.md) · [Final confusion counts and return breakdown](project/c16-100/final.json) |
| What changed with fusion or a different cutoff? | [Frozen validation and development comparisons](project/C16_100_HYBRID_RESULTS.md) · [Matched-cutoff ablations](project/C16_100_HYBRID_ABLATIONS.md) |
| What did a paired frame cost on the RTX 5090? | [Timing boundaries, stage measurements and memory](project/C16_100_PERFORMANCE.md) · [Machine-readable timings](project/hybrid/c16-100-performance.json) |
| Which checkpoint and export produced the results? | [Model download instructions](MODEL_DOWNLOAD.md) · [Checkpoint freeze](project/c16-100/freeze.json) · [ONNX metadata](project/c16-100/road-c16.onnx.json) · [Real-scan ONNX parity](project/c16-100/parity.json) |
| Which data and training settings were used? | [Cohort and preparation](project/DATASET_100_SEGMENTS.md) · [Dataset validation](project/DATASET_VALIDATION.md) · [Training record](project/TRAINING_100_SEGMENTS.md) · [Per-epoch history](project/c16-100/history.jsonl) |
| How do I replay the hybrid study? | [Workstation prerequisites and commands](project/C16_100_HYBRID_RESULTS.md#reproduce-the-study) · [Replay script](../scripts/replay_c16_100_hybrid.sh) |

## Environments and source

Run the documented commands from the repository root. Checkpoints, licensed Waymo components, prepared archives and full timing traces live outside Git. The reports identify the models, splits and artifacts used for each comparison.

| Workflow | Environment and entry point |
|---|---|
| Geometric demonstration | The desktop environment uses `requirements.txt`, Parquet and optional Open3D visualization. The Colab notebook uses calibrated, motion-compensated points. [Local launch](../AGENTS.md#launch-locally-macos--zsh) · [Notebook setup and parser API](HISTORICAL_OVERVIEW.md#work-in-vs-code) |
| Waymo preprocessing | Use Linux x86_64 and the Python 3.10 Waymo SDK environment. [Canonical pins](../src/colab_setup/requirements.txt) · [Local preparation guide](ML_QUICKSTART.md#1-prepare-existing-waymo-data-locally) |
| Neural inference, training, ONNX and tests | Use the PyTorch environment, with the recorded CUDA build for RTX reproduction. Install pytest in that environment and run `python -m pytest -q tests`. [Workstation setup](ML_QUICKSTART.md#2-set-up-the-rtx-5090-training-environment) · [Dependencies](../requirements-ml.txt) |
| Optional Patchwork++ comparison | The benchmark loads the geometry-worktree adapter and pypatchworkpp 1.4.1. [Standalone replay commands](project/C16_100_PERFORMANCE.md#reproduce) |
| Jetson TensorRT replay | Build the engine on the target with the matching JetPack CUDA and TensorRT bindings. [Jetson setup and replay](ML_QUICKSTART.md#5-build-on-the-8-gb-jetson-orin-nano) · [Benchmark protocol](project/BENCHMARK_PROTOCOL.md) |

## Methods and earlier experiments

- The mathematical walkthrough follows a point from its LiDAR beam to its road decision. The engineering notes explain the label policy, geometry and point ordering. [Algorithms](project/ALGORITHM_EXPLANATIONS.md) · [Engineering decisions](project/ENGINEERING_DECISIONS.md) · [ML system report](ML_SYSTEM_REPORT.md) · [Architecture](project/ARCHITECTURE.md) · [Data interfaces](project/INTERFACES.md)
- The one-scene pilot established the first frozen fusion rule. Its report includes held-out results and geometric limitations. [Pilot results](project/HYBRID_RESULTS.md) · [Pilot fusion method](project/HYBRID_FUSION.md) · [RANSAC/PCA and Patchwork++ benchmark record](project/release/historical-ground.json)
- The eight-scene study compared independent, tuned and paired rules. Its final report and benchmarks use that study's checkpoint and cohorts. [Final report](project/FINAL_REPORT.md) · [Replay guide](project/REPRODUCE.md) · [RTX benchmarks](project/PERFORMANCE.md) · [Historical overview and Colab guide](HISTORICAL_OVERVIEW.md)
- The original design proposal, checkout audit and implementation plan record what was known or planned at the time. [Design proposal](project/SYSTEM_PLAN.md) · [Checkout audit](project/CURRENT_STATUS.md) · [Implementation plan](project/IMPLEMENTATION_PLAN.md)
