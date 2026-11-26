# Local training and Jetson dataset replay

Run commands from the repository root. The math and limitations are documented in [ML_SYSTEM_REPORT.md](ML_SYSTEM_REPORT.md). The existing geometric/Colab instructions remain separate.

## 1. Prepare existing Waymo data locally

Use Linux x86_64 (including an appropriate WSL2 environment) and Python 3.10 for the legacy Waymo SDK. Keep it separate from the 5090 PyTorch environment. This step is CPU data conversion; it does not need the 5090 to run the old TensorFlow build.

```sh
python3.10 -m venv .venv-waymo
source .venv-waymo/bin/activate
python -m pip install -r requirements-waymo-py310.txt
```

Create `jobs.json` outside Git with existing local component paths. Each job specifies a split; use whole distinct segments for train, val, and test. Paths resolve relative to `jobs.json`. Add a job for each segment. Example structure (replace every path):

```json
[
  {
    "split": "train",
    "lidar": "/data/existing/train-segment/lidar.parquet",
    "labels": "/data/existing/train-segment/lidar_segmentation.parquet",
    "calibration": "/data/existing/train-segment/lidar_calibration.parquet",
    "lidar_pose": "/data/existing/train-segment/lidar_pose.parquet",
    "vehicle_pose": "/data/existing/train-segment/vehicle_pose.parquet"
  },
  {
    "split": "val",
    "lidar": "/data/existing/val-segment/lidar.parquet",
    "labels": "/data/existing/val-segment/lidar_segmentation.parquet",
    "calibration": "/data/existing/val-segment/lidar_calibration.parquet",
    "lidar_pose": "/data/existing/val-segment/lidar_pose.parquet",
    "vehicle_pose": "/data/existing/val-segment/vehicle_pose.parquet"
  }
]
```

Also add a `test` job for final evaluation using another **labeled** segment. The official unlabeled test components cannot supply supervised test metrics. Each job needs the five local Parquet components for the same segment. Preparation lists missing component paths before creating the output directory. If a previous attempt already created the output directory, choose a new path or remove the old directory if it is empty.

Preparation streams labeled TOP rows and writes both returns by default. Use `--returns 1` if you deliberately want a return-1-only experiment; all benchmark sample counts are per return.

```sh
CUDA_VISIBLE_DEVICES="" python -m src.ml.prepare \
  --jobs /data/jobs.json --output /data/prepared-road

deactivate
```

No downloads, bucket access, or Drive operations are performed. Existing data stays in place; prepared arrays are a derived training representation. Retain original semantic IDs in the archives. Preparation can be slow because each matching lookup opens/filters a component; it is not part of live inference.

## 2. Set up the RTX 5090 training environment

Use a supported Python version and an NVIDIA driver compatible with the installed PyTorch CUDA build. PyTorch with CUDA 12.8+ supports the RTX 5090; the command below explicitly selects the CUDA 12.8 wheel index. If your supported installation uses a newer CUDA wheel, use its matching official index instead. See [PyTorch's support guidance](https://discuss.pytorch.org/t/support-for-nvidia-rtx-5090-cuda-sm-120/223683/2).

```sh
python3 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install 'torch>=2.7,<3' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-ml.txt
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0)); print((torch.ones(8, device='cuda') + 1).cpu())"
```

The final command actually executes a CUDA operation. Do not proceed with a CPU-only wheel or a failed kernel test. Do not install root `requirements.txt` or the Waymo SDK into this environment.

Derive dimensions from the actual prepared data and validate the entire manifest:

```sh
python -m src.ml.config --sample /data/prepared-road/00000000.npz \
  --channels 16 --output /data/road-config.json
python -m src.ml.validate_data --manifest /data/prepared-road/manifest.json \
  --config /data/road-config.json
```

Review positive/negative supervision counts and split/return coverage. Different scan shapes cannot share one fixed-shape configuration. The included `configs/waymo-road-small.json` is an example, not a reason to resize your data.

## 3. Check export and target compatibility early

Before investing in full training, export an **untrained** model with the intended shape and width:

```sh
python -m src.ml.export --config /data/road-config.json \
  --output /data/export-probe/road.onnx
```

This produces `road.onnx`, `road.onnx.json`, and `road.onnx.validation.npz`. Copy all three to the Nano, build and test as described below, and confirm acceptable memory and latency. Predictions from this configuration-only export are meaningless for semantic quality. Random-graph timings are preliminary; benchmark the final trained engine too.

## 4. Train, resume, and evaluate

```sh
python -m src.ml.train --manifest /data/prepared-road/manifest.json \
  --config /data/road-config.json --policy road-v1 \
  --output /data/runs/road-c16 --device cuda \
  --epochs 30 --batch-size 4 --workers 4 --amp bf16
```

The batch size is a starting value, not a memory claim. Adjust it for your scan shape and device. Validation requires both classes and uses full precision. `best.pt` is selected by validation road IoU; `last.pt` is for continuation. To continue to a total of 60 epochs:

```sh
python -m src.ml.train --manifest /data/prepared-road/manifest.json \
  --config /data/road-config.json --policy road-v1 \
  --output /data/runs/road-c16 --device cuda \
  --epochs 60 --batch-size 4 --workers 4 --amp bf16 \
  --resume /data/runs/road-c16/last.pt

python -m src.ml.evals --checkpoint /data/runs/road-c16/best.pt \
  --manifest /data/prepared-road/manifest.json --split test --device cuda \
  --output /data/road-torch-test.json

python -m src.ml.export --checkpoint /data/runs/road-c16/best.pt \
  --output /data/export-trained/road.onnx
```

Keep the same manifest, training settings, data, and software when resuming. The optimizer state carries the original learning rate. For an intentional new experiment, use a new output directory. Use validation for width/threshold choices; do not repeatedly select models on the test set.

## 5. Build on the 8 GB Jetson Orin Nano

Use **JetPack 6 with its matching TensorRT 10.x bindings**. [JetPack 6.2 includes TensorRT 10.3 and CUDA 12.6](https://developer.nvidia.com/embedded/jetpack-sdk-62). The implementation deliberately checks the TensorRT major version. Do not install a generic TensorRT 11 desktop wheel onto this environment.

```sh
python3 -m venv --system-site-packages .venv-jetson
source .venv-jetson/bin/activate
export PATH=/usr/local/cuda/bin:$PATH
python -m pip install -r requirements-jetson.txt
python -c "import tensorrt, pycuda.driver as cuda; cuda.init(); print(tensorrt.__version__, cuda.Device(0).name())"
```

PyCUDA may build locally and requires the CUDA headers/toolchain and a host C++ compiler from your JetPack development setup. PyTorch, ONNX Runtime, TensorFlow, and Waymo SDK are **not required on the Nano**. Copy the source tree, exported ONNX and both sidecars, and the prepared replay dataset/manifest. Relative paths in the manifest make the dataset directory portable. Build on the Nano:

```sh
python -m src.ml.tensorrt_runtime --onnx /data/export-trained/road.onnx \
  --output /data/road-fp16.engine --precision fp16 --workspace-mb 512
```

The command builds an engine, checks the saved numerical probe, and records `probe_passed: true` on success. Treat a failure as a blocker for using that engine; do not skip numerical validation. The `.engine.json` sidecar must stay with the engine. The workspace setting limits builder tactic workspace, not total RAM. Keep sufficient free RAM during building. Engines are not portable from the 5090 or arbitrary TensorRT versions.

For an FP32 comparison, repeat with a new output and `--precision fp32`. Rebuild after changes to weights, shape, width, TensorRT/JetPack, or target hardware.

## 6. Predict and benchmark

Single-sample inference does not need labels:

```sh
python -m src.ml.predict --engine /data/road-fp16.engine \
  --sample /data/prepared-road/00000000.npz --output /data/prediction.npz
```

The output contains `prediction[N]` (0/1), original `pixel_indices[N,2]`, policy, and threshold. On the workstation you can instead pass `--checkpoint ... --device cuda`.

First inspect actual device settings with `nvpmodel -q` and `jetson_clocks --show`. Supply those settings and the installed JetPack version in the report arguments; the benchmark does not change them:

```sh
python -m src.ml.benchmark --engine /data/road-fp16.engine \
  --manifest /data/prepared-road/manifest.json --split test \
  --seconds 120 --iterations 100 --warmup 20 \
  --power-mode 'ACTUAL MODE AND WATTAGE' --jetpack 'ACTUAL VERSION' \
  --output /data/road-fp16-benchmark.json
```

Replace the two provenance placeholders before running. The benchmark synchronizes each inference and measures preprocessing, transfers, execution, and point gathering. It separately reports prepared-archive loading and full replay time. Raw Parquet/SDK decoding was offline and is excluded. It scores every sample in the selected split once and continues repeating for sustained timings. With both returns, samples/second is not frames/second.

`tegrastats` is captured when available, including its sampled system RAM peak. Reports include process peak RSS and sampled device usage, which overlap in Jetson unified memory. They should not be added together. Keep the raw telemetry and inspect temperature/clock throttling. Benchmark at the power mode and cooling setup you intend to use.

After choosing an accuracy floor and latency limit, optionally add `--min-road-iou VALUE --max-p95-ms VALUE`. Failed gates return exit status 2. Compare FP16 metrics against the workstation evaluation and/or FP32 engine; synthetic numerical parity does not replace real held-out accuracy.

The existing geometric baseline can be measured on the same data:

```sh
python -m src.ml.benchmark --geometric \
  --manifest /data/prepared-road/manifest.json --split test \
  --seconds 120 --iterations 100 --warmup 1 \
  --power-mode 'ACTUAL MODE AND WATTAGE' --jetpack 'ACTUAL VERSION' \
  --output /data/geometric-benchmark.json
```

It includes voxel classification, connected-region grouping, and voxel-to-point mapping. Its orientation-based ground heuristic is scored against the road policy only as a labeled reference comparison; the concepts differ. It can be much slower, so the minimum time is not a deadline.

## 7. Find the useful speed/accuracy tradeoff

Repeat with `--channels 8`, 16, and 24 configurations, separate run directories, identical splits, and comparable training settings. Build each on the Nano and compare validation IoU, median/p95, sustained replay rate, and memory. Choose the fastest measured candidate that meets an explicitly chosen quality requirement, then evaluate once on test segments. Keep the 8 GB memory variant, actual power mode, cooling, software versions, and return count in every comparison.

INT8, additional features, circular padding, finer decoders, or GPU preprocessing should follow evidence from these reports. None is automatically faster or more accurate. No Jetson FPS is promised from desktop testing.

## Tests

Install `pytest` into the training/test environment, then run:

```sh
python -m pytest -q tests/test_ml.py
```

The tests do not download data or train a model. They exercise synthetic contracts, gradients, reload, CLI inference/evaluation, and ONNX parity. Actual SDK preparation, RTX 5090 training, and TensorRT execution require the corresponding environments and real data.
