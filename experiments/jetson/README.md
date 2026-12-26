# Jetson Orin Nano 8 GB experiments

Linux aarch64, JetPack 6, TensorRT FP16, 25 W module input mode.

| Method | Road IoU | p95 latency | Module energy/pair |
|---|---:|---:|---:|
| CPU geometry | 45.41% | 1359.68 ms | see CSV |
| CUDA geometry | 45.41% | 57.48 ms | 235 mJ |
| C16-798 (B32) | 81.01% | 40.64 ms | 172 mJ |
| CPU hybrid | 81.19% | 1411.21 ms | see CSV |
| CUDA hybrid | 81.19% | 65.21 ms | 286 mJ |

The CUDA hybrid met all 10,899 measured replay deadlines. Module input energy includes CPU and GPU and is not directly comparable to RTX board energy.

[Platform results](results/) · [Shared protocol and raw evidence](../rtx5090/matched_study/cuda_study/README.md)

## Environment

From the current repository root on Jetson:

```bash
python -m venv --system-site-packages .venv-jetson
source .venv-jetson/bin/activate
python -m pip install -r experiments/jetson/requirements.txt
```

Use CUDA and TensorRT supplied by the compatible JetPack release, not generic workstation wheels. Install a JetPack-compatible NVIDIA PyTorch wheel separately for the optional PyTorch comparison. Build TensorRT engines on Jetson; reuse existing prepared scan archives instead of installing the raw Waymo SDK or training environment.

For exact benchmark reproduction, use the [pinned checkout](../README.md) and [original execution record](../rtx5090/matched_study/standard/commands.md). The reusable CUDA kernel can be built with `bash geometric/cuda/build.sh` on the Jetson.
