# LiDAR ground and road segmentation

This repository includes a geometric ground classifier and a neural road classifier for Waymo LiDAR scans. The geometric classifier fits planes in voxels and groups neighboring ground regions. The C16-100 road model predicts road membership from each TOP LiDAR return independently.

- Review the [798-segment retrain and RTX 5090 benchmark](docs/project/TRAINING_798_SEGMENTS.md). C16-100 retained higher road IoU on both evaluation splits.
- Run the geometric classifier on a local Parquet file or work with calibrated point clouds in Colab. [Local launch instructions](AGENTS.md#launch-locally-macos--zsh) · [Colab setup](docs/HISTORICAL_OVERVIEW.md#work-in-vs-code)
- Set up neural inference and obtain the C16-100 checkpoint and ONNX export. [ML quickstart](docs/ML_QUICKSTART.md) · [Model download](docs/MODEL_DOWNLOAD.md)
- Compare the independent model with geometric–neural fusion and review measured RTX 5090 latency. Jetson Orin Nano latency remains unmeasured. [Results and reproduction guides](docs/README.md)

| Metric | [C16-100](https://huggingface.co/sh1vam10/waymo-road-c16-100) | [C16-798 · batch 729](https://huggingface.co/sh1vam10/waymo-road-c16-798) | [C16-798 · batch 32](https://huggingface.co/sh1vam10/waymo-road-c16-798-b32/tree/e14365a4eafecb803a1380acfa7911b40b30ee7c) | Batch 32 + voxel | Batch 32 + voxel (lower cutoff) | Batch 32 + paired voxel | Batch 32 + paired tile height |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training segments | 100 | 798 | 798 | 798 | 798 | 798 | 798 |
| Training examples | 3,200 | 25,536 | 25,536 | 25,536 | 25,536 | 25,536 | 25,536 |
| Training batch size | 4 | 729 | 32 | 32 | 32 | 32 | 32 |
| Best epoch / epochs run | 13 / 18 | 17 / 18 | 14 / 18 | 14 / 18 | 14 / 18 | 14 / 18 | 14 / 18 |
| Optimizer updates | 14,400 | 648 | 14,364 | 14,364 | 14,364 | 14,364 | 14,364 |
| Training wall time including validation | Unrecorded | 23m 42s | 21m 38s | 21m 38s | 21m 38s | 21m 38s | 21m 38s |
| Peak training GPU allocation (PyTorch) | Unrecorded | 29.48 GiB | 1.30 GiB | 1.30 GiB | 1.30 GiB | 1.30 GiB | 1.30 GiB |
| Road cutoff (return 1 / return 2) | 0.5 / 0.5 | 0.5 / 0.5 | 0.5 / 0.5 | 0.5 / 0.5 | 0.4 / 0.4 | 0.4 / 0.7 | 0.5 / 0.7 |
| **Validation (3 scenes) road IoU** | **77.18%** | **74.54%** | **80.37%** | **80.97%** | **80.52%** | **80.78%** | **80.78%** |
| **Held-out (2 previously evaluated scenes) road IoU** | **74.23%** | **73.21%** | **78.13%** | **78.25%** | **78.81%** | **78.75%** | **78.12%** |
| Held-out non-road IoU | 93.74% | 93.46% | 94.74% | 94.75% | 94.71% | 94.72% | 94.76% |
| Held-out mean IoU | 83.98% | 83.33% | 86.44% | 86.50% | 86.76% | 86.73% | 86.44% |
| Held-out precision | 92.39% | 91.66% | 94.61% | 94.18% | 91.52% | 91.81% | 94.94% |
| Held-out recall | 79.07% | 78.43% | 81.76% | 82.23% | 85.02% | 84.69% | 81.51% |
| Held-out F1 | 85.21% | 84.53% | 87.72% | 87.80% | 88.15% | 88.11% | 87.71% |
| Held-out accuracy | 94.69% | 94.45% | 95.58% | 95.58% | 95.58% | 95.58% | 95.59% |
| Held-out false-road rate | 1.56% | 1.71% | 1.12% | 1.22% | 1.89% | 1.81% | 1.04% |
| Held-out true positives / negatives | 821,848 / 4,270,266 | 815,181 / 4,263,859 | 849,840 / 4,289,625 | 854,712 / 4,285,145 | 883,717 / 4,256,120 | 880,317 / 4,259,509 | 847,189 / 4,292,871 |
| Held-out false positives / negatives | 67,737 / 217,551 | 74,144 / 224,218 | 48,378 / 189,559 | 52,858 / 184,687 | 81,883 / 155,682 | 78,494 / 159,082 | 45,132 / 192,210 |
| Held-out road IoU · scene 528924… | 77.08% | 76.33% | 81.48% | 81.52% | 82.56% | 82.40% | 81.39% |
| Held-out road IoU · scene 813343… | 71.39% | 70.09% | 74.67% | 74.94% | 75.09% | 75.12% | 74.75% |
| Held-out road IoU for return 1 | 75.09% | 74.10% | 78.97% | 79.09% | 79.67% | 79.67% | 79.05% |
| Held-out road IoU for return 2 | 15.71% | 5.72% | 21.84% | 21.64% | 25.34% | 7.50% | 7.54% |
| Held-out road IoU · 0–20 m | 77.65% | 76.42% | 80.63% | 80.75% | 80.74% | 80.71% | 80.67% |
| Held-out road IoU · 20–40 m | 60.86% | 60.87% | 68.33% | 68.39% | 71.33% | 71.09% | 68.09% |
| Held-out road IoU · 40–60 m | 48.97% | 47.46% | 58.23% | 58.27% | 62.70% | 62.33% | 57.98% |
| Held-out road IoU · 60+ m | 35.46% | 49.13% | 59.81% | 59.87% | 61.51% | 61.76% | 59.83% |
| RTX 5090 FP32 · Prepared pair to masks (p50 / p95 / p99 ms) | 3.35 / 3.99 / 4.16 | 3.33 / 3.97 / 4.10 | 3.33 / 3.99 / 4.12 | 219.30 / 275.90 / 291.16 | 220.60 / 276.85 / 292.70 | 221.76 / 280.28 / 295.60 | 8.10 / 9.69 / 9.88 |
| RTX 5090 FP32 · Warm archive to masks (p50 / p95 / p99 ms) | 5.65 / 6.77 / 6.98 | 5.63 / 6.73 / 6.87 | 5.63 / 6.75 / 6.90 | 221.89 / 278.86 / 294.08 | 222.87 / 279.90 / 295.60 | 224.21 / 283.21 / 298.56 | 10.40 / 12.49 / 12.73 |
| RTX 5090 FP32 · return 1 (p50 / p95 ms) | 2.54 / 2.98 | 2.53 / 2.97 | 2.53 / 2.98 | — | — | — | — |
| RTX 5090 FP32 · return 2 (p50 / p95 ms) | 0.81 / 1.03 | 0.81 / 1.03 | 0.81 / 1.03 | — | — | — | — |
| RTX 5090 FP32 · pairs/s including archive reads and checks (batch 1) | 171.57 | 172.39 | 172.10 | 4.25 | 4.23 | 4.20 | 93.27 |
| Peak inference GPU allocation (PyTorch) | 26.17 MiB | 26.17 MiB | 26.17 MiB | 26.17 MiB | 26.17 MiB | 26.17 MiB | 26.17 MiB |
| Peak inference GPU reservation (PyTorch) | 46.00 MiB | 46.00 MiB | 46.00 MiB | 46.00 MiB | 46.00 MiB | 46.00 MiB | 46.00 MiB |
| ONNX validation logits outside tolerance / 6,804,846 | 0 | 172 | 20 | — | — | — | — |
| ONNX changed decisions / 6,804,846 | 3 | 0 | 0 | — | — | — | — |
