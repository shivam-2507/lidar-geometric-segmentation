# RTX 5090 experiments

Linux x86-64, NVIDIA RTX 5090, CUDA, TensorRT FP16.

| Method | Road IoU | p95 latency | GPU board energy/pair |
|---|---:|---:|---:|
| CPU geometry | 45.41% | 274.91 ms | unavailable |
| CUDA geometry | 45.41% | 5.65 ms | 267 mJ |
| C16-798 (B32) | 81.01% | 5.82 ms | 282 mJ |
| CPU hybrid | 81.19% | 279.38 ms | see CSV |
| CUDA hybrid | 81.19% | 6.17 ms | 309 mJ |

[Platform results](results/) · [Matched study](matched_study/cuda_study/README.md) · [Training history](history/docs/README.md)

## Environment

From the current repository root:

```bash
python -m venv .venv-rtx
source .venv-rtx/bin/activate
# Install an RTX-compatible CUDA-enabled PyTorch wheel first.
python -m pip install -r experiments/rtx5090/requirements.txt
```

Install matching TensorRT/CUDA separately. The [original execution record](matched_study/standard/commands.md) identifies the versions and commands. Only for raw Waymo conversion, use [requirements-waymo-py310.txt](requirements-waymo-py310.txt) in a separate Linux Python 3.10 environment.

For the exact benchmark, use the [pinned replay instructions](../README.md) and original checkout. The reusable CUDA kernel can be built with `bash geometric/cuda/build.sh`.
