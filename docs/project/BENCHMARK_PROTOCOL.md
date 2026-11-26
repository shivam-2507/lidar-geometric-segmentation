# EdgeGround benchmark protocol

## Evidence and comparison scope

The `road-c16` pilot log records 30 epochs on an RTX 5090 with PyTorch `2.11.0+cu128`, CUDA 12.8, BF16 training and seed 42. The highest logged validation `road-v1` IoU was 0.579585 at zero-based epoch 19, with 3,496,212 labeled validation points. The reconstructed manifest matches the checkpoints' stored manifest hash and lists 60 return samples per split. The original archive bytes lack recorded hashes. The pilot measures road quality on one validation segment. The CPU validation replay reproduced 0.579563 road IoU. The trained CPU ONNX and PyTorch paths agreed on every valid point in that replay. Independent held-out test quality and Jetson Orin Nano 8 GB performance are pending. [Audit evidence](CURRENT_STATUS.md)

| Candidate | Output eligible for scoring | Implementation status |
|---|---|---|
| Existing voxel RANSAC | Ground under an approved ground target policy | Python baseline and timing CLI available. Ground scoring pending. |
| Patchwork++ | Ground under the same ground target policy | Planned adapter. |
| Range-image CNN | `road-v1` today. Ground eligible after a ground policy and learned ground output are available. | PyTorch checkpoint and ONNX/TensorRT CLIs available. |
| Fixed hybrid | Ground or road for each explicitly defined output | Planned. Run both constituent branches on every frame with a frozen fusion rule. |
| Adaptive hybrid | Same task outputs and mask as the corresponding fixed hybrid | Optional. Measure only if the implementation skips or reduces actual branch work. |

Keep `road-v1` unchanged. It uses positive semantic IDs 18 and 19 and ignores IDs 0 and 20. The existing benchmark emits `road-v1` metrics even for `--geometric`. Use that backend's timing and treat its score as an exploratory cross-task result. For the ground comparison, approve a target and ignore mask separately and require every candidate to emit a point-aligned ground prediction. A road-only checkpoint has no entry in the ground quality table. The existing geometry classifies voxels by plane orientation. Its horizontal false positives and sparse-voxel fallback merit separate analysis before drawing any conclusions about obstacles or traversability. [Road target policy](../../src/ml/targets.py) · [Voxel classifier](../../src/voxelizer.py)

For a matched four-way road comparison, include an explicitly named geometry-only road reference. One simple frozen rule is to predict road wherever the baseline ground flag is true, with the existing false fallback elsewhere. Score its semantic errors against the same `road-v1` mask and label its output “ground-as-road proxy”. This quantifies the limits of that decision rule. Ground segmentation quality still requires its own ground reference. Any improved geometry-only road readout must declare its rule, tuning split and coverage before final scoring.

Pin the upstream Patchwork++ commit, build mode, parameters, thread count and input adapter. Use identical calibrated points in the same frame and return set. Validate the coordinate transformation, sensor origin and height against the adapter's assumptions, and carry output indices back to original point IDs. Preserve any required point attributes in a versioned input schema. If an upstream feature needs data absent from the current archives, document whether the feature is disabled or the archive schema extended. Include conversion and index mapping in its timing. [Patchwork++ upstream implementation](https://github.com/url-kaist/patchwork-plusplus)

## Data freeze and paired scoring

1. Assign complete Waymo segments to train, validation or test before fitting or tuning. Keep both returns, nearby frames and duplicate identities together. Record the Waymo version, source split and local split, component checksums, preparation revision and arguments, ordered manifest hash and archive hashes. Preserve the tuple `(segment, timestamp, laser, return_index)` and the original row-major point order.
2. Validate train and validation independently with the candidate config. Require calibrated, motion-compensated TOP XYZ, finite coordinates, matching image shape, aligned labels and unique scan identities. Record segment, frame, return, valid-point and eligible-label counts plus class support. Validate sealed test archives after the candidate, thresholds, metrics and handling of invalid samples are frozen. A test split needs labeled segments and both relevant classes for the primary comparison.
3. Use train for learned fitting and statistics. Use validation for model width, checkpoints, thresholds, geometry parameters, fusion and gating, and FP16 selection. Use test segments for the frozen comparison. Keep any test encountered during tuning out of the independent final evaluation. A larger number of frames within the pilot segment leaves the number of independent scenes unchanged.
4. Give every candidate identical sample identities and an identical scoring mask within a task. Require the same input point count and order in every output. Score each unique sample once. Use support and per-return counts to document the eligible population. Freeze hard-case annotations or slice definitions before scoring, and include range, sparse returns, slopes, intersections and curb or obstacle boundaries where supported.
5. Save TP, FP, FN and TN by segment and candidate. Report pooled IoU, precision, recall, F1 and false-ground rate `FP / (FP + TN)` for the ground task. Report road IoU and road precision/recall/F1 in the road table. Report the denominator for each metric and leave undefined ratios blank. Summarize segment-level scores and pair all candidate deltas within the same segments. For intervals, bootstrap whole segments with replacement using the same sampled segment indices for both candidates, recompute pooled confusion-derived metric differences, and report the seed, resample count and 95% interval. Report raw results and limited evidence when independent segments are too few for a meaningful interval.

The current CLI provides pooled `road-v1` confusion counts. Paired segment exports, ground scoring, F1, slice scores and confidence intervals need the comparative evaluator. The validation command checks archive structure and alignment. Verify SDK conversion against real-frame checks as described in the [repository guidance](../../AGENTS.md). See [manifest validation](../../src/ml/splits.py), [archive validation](../../src/ml/validate_data.py) and [metric implementation](../../src/ml/metrics.py).

## Existing commands

Run from the repository root with the environment for each machine active. Set `MANIFEST` to the prepared manifest on that machine, `RESULTS` to an existing or new output directory, and `CHECKPOINT` to the selected `.pt` file on the RTX 5090. Use the pinned Python 3.10 Waymo environment for data preparation, a separate CUDA-enabled PyTorch environment for training and export, and the Jetson's system TensorRT/CUDA with a `--system-site-packages` venv and `requirements-jetson.txt` for replay. PyCUDA needs the JetPack development toolchain if it builds from source. JetPack 6.2.2 is one documented compatible stack with CUDA 12.6 and TensorRT 10.3. Record installed versions and use the bindings matched to the target image. The current runtime enforces TensorRT 10.x. PyTorch 2.7 introduced official Blackwell-enabled CUDA 12.8 wheels. Reproduce the pilot with its recorded environment where available and check an actual CUDA kernel before training. [ML setup instructions](../ML_QUICKSTART.md) · [NVIDIA JetPack 6.2.2](https://developer.nvidia.com/embedded/jetpack-sdk-622) · [PyTorch Blackwell support](https://pytorch.org/blog/pytorch-2-7/)

On the RTX 5090 in the ML environment, validate the prepared data, score the frozen checkpoint on validation and export it. Use the checkpoint's matching config rather than assuming dimensions. Substitute `test` only after the freeze.

```bash
mkdir -p "$RESULTS"
CONFIG="$(dirname "$CHECKPOINT")/config.json"
sha256sum "$MANIFEST" "$CHECKPOINT" "$CONFIG"
python -m src.ml.validate_data --manifest "$MANIFEST" --config "$CONFIG" --split train
python -m src.ml.validate_data --manifest "$MANIFEST" --config "$CONFIG" --split val
python -m src.ml.evals --checkpoint "$CHECKPOINT" --manifest "$MANIFEST" \
  --split val --device cuda --output "$RESULTS/torch-val.json"
python -m src.ml.export --checkpoint "$CHECKPOINT" --output "$RESULTS/road.onnx"
```

Use the exporter's `--config` mode and an output such as `road-probe.onnx` for early untrained graph compatibility checks. Start semantic evaluation with the checkpoint export. The exporter checks random and zero inputs against CPU ONNX Runtime using `rtol=1e-4, atol=1e-5` and writes the random probe in `.onnx.validation.npz`. [Exporter](../../src/ml/export.py)

Copy the ONNX file, `.onnx.json`, `.onnx.validation.npz`, source and allowed replay archives to the Jetson. Build engines on the target device. Record the module and carrier board, power supply, effective power mode, clock settings, cooling, ambient temperature, background load, storage, kernel, JetPack/L4T, CUDA, TensorRT, Python, NumPy and PyCUDA. Set `POWER_MODE` to the observed mode and nominal setting and `JETPACK_VERSION` to the installed version before timing. A power mode identifies a configuration. Record measured power separately. [Jetson power and performance guide](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)

```bash
mkdir -p "$RESULTS"
{
  tr -d '\000' < /proc/device-tree/model
  printf '\n'
  uname -a
  cat /etc/nv_tegra_release
  dpkg-query -W nvidia-l4t-core 'nvidia-jetpack*' 'libnvinfer*' 'cuda-cudart-*'
  nvpmodel -q
  jetson_clocks --show
  python --version
  python -m pip show numpy pycuda
  python -c 'import tensorrt, pycuda.driver as cuda; cuda.init(); print(tensorrt.__version__, cuda.get_driver_version(), cuda.Device(0).name())'
  sha256sum "$MANIFEST" "$RESULTS/road.onnx"
  git rev-parse HEAD
  git status --short
} > "$RESULTS/jetson-provenance.txt" 2>&1

python -m src.ml.tensorrt_runtime --onnx "$RESULTS/road.onnx" \
  --output "$RESULTS/road-fp16.engine" --precision fp16 --workspace-mb 512
python -m src.ml.tensorrt_runtime --onnx "$RESULTS/road.onnx" \
  --output "$RESULTS/road-fp32.engine" --precision fp32 --workspace-mb 512
```

Check provenance output for failed commands and query privileged settings with the appropriate device access if needed. Installations without the `nvidia-jetpack` metapackage can still identify the stack from their image and component versions. Keep each `.engine.json` sidecar with its engine. The builder enables FP16 tactics for the FP16 variant, keeps float32 input and output and clears TF32. The 512 MiB setting limits tactic workspace. Measure builder and replay memory separately. The runtime accepts engines with a matching checksum and a passing saved logit probe using `rtol=0.03, atol=0.003`. This synthetic probe is the first parity gate. [TensorRT builder and runtime](../../src/ml/tensorrt_runtime.py)

Run three matched short validation replays for each backend, alternating order and returning the board to the same initial thermal conditions between runs. Confirm output and telemetry files survive each run. This is a serial, accelerated replay with batch size one. All paths use the same manifest order and warm-up policy.

```bash
benchmark_common=(
  --manifest "$MANIFEST" --split val --seconds 120 --iterations 100 --warmup 20
  --power-mode "${POWER_MODE:?Set the observed power mode}"
  --jetpack "${JETPACK_VERSION:?Set the installed JetPack version}"
)

for run in 1 2 3; do
  if [ "$run" -eq 2 ]; then
    backends=(geometric fp32 fp16)
  else
    backends=(fp16 fp32 geometric)
  fi
  for backend in "${backends[@]}"; do
    read -r -p "Start $backend run $run when the board reaches the agreed starting temperature. Press Enter to continue. " || exit 1
    if [ "$backend" = geometric ]; then
      backend_args=(--geometric)
    else
      backend_args=(--engine "$RESULTS/road-$backend.engine")
    fi
    python -m src.ml.benchmark "${backend_args[@]}" "${benchmark_common[@]}" \
      --output "$RESULTS/$backend-val-$run.json" || exit $?
  done
done
```

`--seconds` and `--iterations` are lower bounds, and the CLI always processes the whole selected split. The baseline also runs all 20 warm-ups. If it is prohibitively slow, record the revised warm-up and replay configuration explicitly and rerun the comparable candidates under the same policy. `--min-road-iou` and `--max-p95-ms` check pooled road IoU and per-return core latency. Apply the IoU flag only to `road-v1` predictors after agreeing the floor. Failed gates write the report and return exit status 2. [Benchmark CLI](../../src/ml/benchmark.py)

Use the same trained weights, threshold and manifest for PyTorch, TensorRT FP32 and FP16. Compare their aggregate scores and point-aligned masks. For a per-sample check, set `SAMPLE` to a common validation archive. Record `sha256sum "$SAMPLE"` on both machines before running point inference. Run the first command on the RTX 5090 and the second on the Jetson. Repeat the second command for FP32 by changing the engine and output paths. [Point inference CLI](../../src/ml/predict.py)

```bash
python -m src.ml.predict --checkpoint "$CHECKPOINT" --device cuda \
  --sample "$SAMPLE" --output "$RESULTS/torch-prediction.npz"

python -m src.ml.predict --engine "$RESULTS/road-fp16.engine" \
  --sample "$SAMPLE" --output "$RESULTS/fp16-prediction.npz"
```

Copy the outputs to one machine, retaining their original names. With the common archive and outputs available, compare FP16 with PyTorch. Repeat with FP32 by substituting the filename.

```bash
python - "$SAMPLE" "$RESULTS/torch-prediction.npz" "$RESULTS/fp16-prediction.npz" <<'PY'
import sys
import numpy as np
from src.ml.targets import build_road_targets

with np.load(sys.argv[1], allow_pickle=False) as sample, \
     np.load(sys.argv[2], allow_pickle=False) as reference, \
     np.load(sys.argv[3], allow_pickle=False) as candidate:
    for field in ('policy', 'threshold'):
        np.testing.assert_array_equal(reference[field], candidate[field])
    for prediction in (reference, candidate):
        np.testing.assert_array_equal(sample['pixel_indices'], prediction['pixel_indices'])
    a, b = reference['prediction'], candidate['prediction']
    _, labeled = build_road_targets(sample['semantic_labels'])
    assert a.shape == b.shape == labeled.shape
    different = a != b
    print('Point disagreements and total', int(different.sum()), len(different))
    print('Labeled disagreements and total', int(different[labeled].sum()), int(labeled.sum()))
PY
```

Run this parity check across validation returns and segments. Compare disagreement by range and paired IoU and error-rate changes on the common labeled mask. Freeze the acceptable decision disagreement and allowed quality loss before selecting the precision. Keep FP32 as a measured fallback if FP16 fails. The current CLI needs a separate evaluator to accumulate pointwise disagreements and paired deltas across the split.

## What the timing measures

| Field | Boundary |
|---|---|
| `inference_end_to_end` | Starts after loading an archive. Includes the row/archive segment check. The neural path includes input validation, range-image construction, host-to-device copy, synchronized model execution and output copy, then point validation, logit gathering and thresholding. |
| `inference_end_to_end` for `--geometric` | Includes 0.5 m voxelization, 100 RANSAC iterations per eligible voxel with a 0.1 m distance and 10° orientation threshold, `VoxelUF` grouping and voxel-to-point lookup. Region IDs are computed and unused for the returned binary mask. RNG seed 42 is applied before warm-up and the RNG advances across samples. |
| `archive_io` | Opens the NPZ and materializes all arrays, including labels. |
| `replay_including_io` | Archive load through ready point predictions. |
| `sustained_replay_samples_per_second` | All completed iterations divided by timed loop wall time, including first-pass score updates, TensorRT memory sampling and Python loop overhead. |

The current reported latency percentiles are median and p95 alongside a mean. The clock starts after engine setup and the warm-up loop. The report includes first and last windows of up to 50 timings. Repeated archives contribute to latency and are scored only on the first traversal. Raw Parquet/SDK decoding, motion compensation, output serialization, visualization, queueing and paced acquisition are outside the existing timed sample path. A sample is one TOP return. For dual-return deployment, measure each frame from its arrival to completion of both return outputs under the intended scheduling and merge policy. Report return-samples/s for the current command and completed frames/s for the frame-level harness. A guessed conversion of per-return latency cannot establish frame p95. [Benchmark timing](../../src/ml/benchmark.py) · [TensorRT execution](../../src/ml/tensorrt_runtime.py)

## Target-device acceptance

1. **Accuracy and parity.** Confirm minimum road and ground accuracy, maximum false-ground and hard-case regression, and allowable FP16 deviation from the frozen reference before opening the test split. Run final tests on locked labeled segments using those criteria. Record support, paired segment deltas and intervals. Keep road and ground acceptance decisions task-specific.
2. **Latency and throughput.** Use repeatable accelerated serial replays for initial profiling, then a paced replay with arrival and completion timestamps plus queue depth, drop counts and input rate. Log per-frame processing and queue delay, p50/p95/p99, completed frames/s and the return set. Preserve the draft's proposed gates of p95 under 100 ms and at least 10 completed frames/s, with stretch targets of p95 under 50 ms and 20 completed frames/s processing capacity. Agree on cadence, the frame timing boundary and drop budget before accepting results. The paced frame-level gate needs instrumentation beyond the existing CLI.
3. **Sustained behavior and memory.** Run a 30-minute soak on the intended Jetson power mode and cooling configuration. The CLI can exercise a provisional serial soak using `--seconds 1800`. Save timestamped samples in the final harness and compare early and late latency, clock/temperature traces, dropped frames, allocation errors, swap growth and memory headroom. Current fields give lifetime process RSS, sampled TensorRT device usage and sampled system RAM when `tegrastats` is available. Shared memory can appear in more than one field. Report those values separately. Agree on headroom and record the usable system RAM on the 8 GB board. [NVIDIA Tegrastats utility](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)
4. **Power and energy.** Use the same measured power boundary for every candidate, such as a documented board-input rail or a whole-device input meter. Record the rail or meter, sampling rate, baseline idle power and the aligned steady-state measurement window. Integrate watts over elapsed seconds and divide by completed frames to obtain joules per frame. Report average power and any idle subtraction explicitly. The current CLI saves raw `tegrastats` where available and has no synchronized energy summary. Report unavailable readings as missing and agree the power ceiling before acceptance. [NVIDIA Tegrastats field definitions](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)
5. **Hybrid value.** Compare fixed fusion against each constituent on the same manifest, mask and output boundary. Profile each stage and total wall time, and record whether branches run serially or overlap. For an adaptive candidate, log routing frequency, neural and geometry calls, workload by route, and route-specific quality and latency. Select a candidate using the measured accuracy, latency, memory and energy tradeoff, with gains assessed against repeated measurements and paired uncertainty. A selector that computes both branches for every input belongs in the fixed-fusion comparison.

Archive the raw reports and telemetry, frozen configuration and input hashes, code revision, engine metadata, model checkpoint hash, invocation and resulting per-segment tables outside Git. Record replay findings as measurements of the named dataset and configuration. A live sensor deployment needs its own full input-to-output validation.
