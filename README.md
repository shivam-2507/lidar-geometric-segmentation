# LiDAR ground and road segmentation

This repository includes a geometric ground classifier and a neural road classifier for Waymo LiDAR scans. The geometric classifier fits planes in voxels and groups neighboring ground regions. The C16-100 road model predicts road membership from each TOP LiDAR return independently.

- Review the [798-segment retrain and RTX 5090 benchmark](docs/project/TRAINING_798_SEGMENTS.md). C16-100 retained higher road IoU on both evaluation splits.
- Run the geometric classifier on a local Parquet file or work with calibrated point clouds in Colab. [Local launch instructions](AGENTS.md#launch-locally-macos--zsh) · [Colab setup](docs/HISTORICAL_OVERVIEW.md#work-in-vs-code)
- Set up neural inference and obtain the C16-100 checkpoint and ONNX export. [ML quickstart](docs/ML_QUICKSTART.md) · [Model download](docs/MODEL_DOWNLOAD.md)
- Compare the independent model with geometric–neural fusion and review measured RTX 5090 latency. Jetson Orin Nano latency remains unmeasured. [Results and reproduction guides](docs/README.md)
