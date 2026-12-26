# LiDAR ground and road segmentation

A comparison of classical geometry, a compact learned road classifier, and geometric–neural fusion on Waymo TOP LiDAR.

## Repository layout

```text
geometric/    # CPU geometry, calibrated parser and shared native CUDA kernels
learned/      # C16 CNN, preprocessing, training, ONNX and TensorRT runtime
  legacy/     # C16-100 entry points and shared historical helpers
hybrid/       # Geometric–neural fusion, including CUDA inference
experiments/  # Hardware-specific results and dependencies
  rtx5090/    # RTX, training configs and shared matched-study archive
  jetson/     # Jetson results and deployment environment
scripts/      # Reproduction helpers
tests/        # Unit and regression tests
```

## Final matched hardware benchmark

| Method | Road IoU | RTX 5090 p95 | Jetson Orin Nano p95 |
|---|---:|---:|---:|
| CPU geometry | 45.41% | 274.91 ms | 1359.68 ms |
| CUDA geometry | 45.41% | 5.65 ms | 57.48 ms |
| C16-798 (batch 32, TensorRT FP16) | 81.01% | 5.82 ms | 40.64 ms |
| CPU hybrid | 81.19% | 279.38 ms | 1411.21 ms |
| CUDA hybrid | 81.19% | 6.17 ms | 65.21 ms |

50 timed runs; no CUDA mask disagreements over 104,630,778 valid points. The Jetson CUDA hybrid met the 100 ms deadline in all 10,899 replayed pairs. The accuracy gain is not statistically conclusive. These are archived scan replay results, not a live sensor deployment.

[Portfolio write-up](https://www.shivamwalia.com/lidar-segmentation) · [Full experiment and reproduction guide](experiments/README.md) · [Final report](experiments/rtx5090/matched_study/cuda_study/results/report.html) · [Results CSV](experiments/rtx5090/matched_study/cuda_study/results/tables/primary.csv)

## Running the code

Create a virtual environment and install the appropriate requirements. Each algorithm has its own requirements: `geometric/requirements.txt`, `learned/requirements.txt` and `hybrid/requirements.txt`. Use the hardware-specific files in `experiments/rtx5090/` or `experiments/jetson/` for benchmarks. Keep the Waymo SDK environment separate. Dataset and model directories stay local and are ignored by Git.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r geometric/requirements.txt
export LIDAR_PARQUET_PATH=/absolute/path/to/lidar.parquet
DISABLE_VISUALIZATION=1 python -m geometric.main
```

The calibrated Waymo parser is `geometric.data_parser.convert_waymo_frame`. The legacy demo uses approximate sensor angles. For learned inference, see `learned/predict.py` and `learned/tensorrt_runtime.py`; download checkpoints from the [model guide](experiments/rtx5090/history/docs/MODEL_DOWNLOAD.md).

On a compatible CUDA Linux host, build the shared native kernel using `bash geometric/cuda/build.sh` (use `NVCC` and `CUDA_ARCH` if needed). `geometric.cuda.runtime.CudaGeometry` runs geometry alone, and `hybrid.cuda.runtime.CudaHybrid` combines the same kernel with a compatible, locally compiled TensorRT FP16 engine. The exact original NVIDIA build and replay commands remain in [the pinned study](experiments/README.md). No new hardware performance is implied by restructuring the repository.

## Tests

From the repository root, run `python -m pytest tests` in a suitable environment. Some ML tests require PyTorch and some historical replays require Linux and existing pinned data. See the experiment guide for frozen source validation.

The Waymo Open Dataset and trained models are subject to its non-commercial and other license terms.
