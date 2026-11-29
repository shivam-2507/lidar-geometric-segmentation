# Hybrid LiDAR road segmentation

A small range-image CNN estimates semantic road membership in Waymo TOP LiDAR scans. Voxel RANSAC, PCA and neighboring surface heights supply geometric evidence for each point. The paired predictor uses the dense first echo as spatial context for sparse second echoes while preserving each echo's coordinates and output order.

| Frozen method | Fresh-scene road IoU | Fresh-scene precision | Fresh R2 road IoU | RTX 5090 prepared-frame p95 |
|---|---:|---:|---:|---:|
| C16 alone | 60.84% | 89.28% | 1.54% | 4.09 ms |
| C16 + original geometric rule | 61.82% | 88.56% | 1.53% | 271.71 ms |
| C16 + tuned independent rule | 64.01% | 85.36% | 2.30% | 272.41 ms |
| **Validation-selected paired hybrid** | **64.03%** | 85.32% | **6.34%** | 270.63 ms |

The final evaluation covered two previously unused scenes, 32 timestamps, and 5,043,159 eligible points. The selected hybrid recovered a net 79,971 road points while adding 56,980 false-road calls. A simpler tuned rule reached 64.01% pooled IoU. Timing covers two batch-one CNN calls and all host processing from calibrated arrays through point masks, measured on validation under an 8 GiB CUDA allocator cap. Jetson Orin Nano deployment remains unverified. [Final report, comparisons and failure cases](docs/project/FINAL_REPORT.md)

![Road accuracy versus latency on the three validation scenes](docs/project/release/accuracy-latency.png)

## Run or study the project

- **Reproduce the results.** Use the expanded four-channel checkpoint and licensed Waymo data to replay the frozen methods, verify ONNX and generate point-cloud figures. The historical one-scene pilot is preserved as a separate comparison. [Reproduction guide](docs/project/REPRODUCE.md)
- **Understand the algorithms.** Follow an actual point from its beam coordinates through plane estimation, neural scoring and the final decision. [Mathematical walkthrough](docs/project/ALGORITHM_EXPLANATIONS.md) · [Engineering decisions](docs/project/ENGINEERING_DECISIONS.md) · [Interview questions and answers](docs/project/INTERVIEW_PREPARATION.md)
- **Inspect performance.** Compare indexed and reference connectivity, CPU stages, end-to-end GPU timings, peak host RSS and the allocator-cap experiment. [Workstation benchmarks](docs/project/PERFORMANCE.md)
- **Use the original geometric classifier.** The Colab notebook below runs the calibrated point-cloud demonstration. The road pipeline and its workstation replay run locally. [ML environment setup](docs/ML_QUICKSTART.md) · [Pilot hybrid study](docs/project/HYBRID_RESULTS.md)

## Work in VS Code

Open this repository folder and `notebooks/ground_segmentation_training.ipynb`.
The Google Colab, Microsoft Python, and Jupyter extensions are installed/recommended.

1. Right-click the local **src** folder in Explorer → **Upload to Colab** before running any setup cell. Verify `/content/src/colab_setup/install.py` exists. The installer and its requirements now travel with source.
2. Run **section 1** on the Colab server’s default Python 3 kernel, then switch this notebook to **Python 3.10 (Waymo SDK)** on that same server. Do not use Run All across this initial kernel switch.
3. Continue with **sections 2–4**: initialize source, list the official bucket, fetch the selected labeled training segment, convert calibrated XYZ, and validate both returns. Existing Drive files and cached components are reused. Section 5 optionally runs the existing geometric classifier without desktop windows; it does not train a model.
4. Edit Python files locally, save, then upload **src** again. Rerun the explicit module-reload cell to refresh modules; recreate model instances after changing their classes. Notebook cells themselves execute directly on the selected remote kernel.
5. Review the real-frame validation results for both LiDAR returns before future model work. Save future checkpoints to `CHECKPOINT_DIR` on Drive; `/content` is temporary.

**The local notebook is the development copy.** The [original Drive notebook](https://colab.research.google.com/drive/1ago0_FB8zGlS_GQTte0eGvXc-6aOZ72k) remains available but does not automatically mirror local edits. Use the Git-tracked notebook consistently to avoid divergent copies.

## Existing Colab data access

Data comes from the official [Waymo Perception v2.0.1 bucket](https://console.cloud.google.com/storage/browser/waymo_open_dataset_v_2_0_1), `gs://waymo_open_dataset_v_2_0_1`, using your Google credentials. Section 3 lists the bucket and pulls components using the Storage client. `SELECTED_SEGMENT` defaults to the previously validated labeled training segment; set it to another training segment or `None` to search up to 20 candidates. Only requested components download; temporary cache capacity is 4 GB. Existing Drive data is reused, not duplicated.

`src.data_parser.convert_waymo_frame()` uses the Waymo SDK for calibrated XYZ and aligned labels. The notebook supplies TOP pixel poses and vehicle pose for motion compensation. `load_frame()` remains a legacy approximate decoder for compatibility, not training geometry. The parser preserves original semantic IDs. The road and historical ground evaluations apply their own explicit policies downstream. The existing test segment has zero label rows; use training/validation splits. Keep segments separate between training and evaluation.

Official extension documentation: https://github.com/googlecolab/colab-vscode/wiki/User-Guide

## Waymo SDK Python 3.10 kernel

Open **section 1** of `notebooks/ground_segmentation_training.ipynb` in VS Code and select the existing **Colab server's default Python 3** kernel. Upload `src` first, then run the installer once per new server. It creates `/content/waymo-py310`, installs `src/colab_setup/requirements.txt` (the root `requirements-waymo-py310.txt` forwards to these same pins), checks dependencies and actual Waymo v2 LiDAR utility imports, then registers **Python 3.10 (Waymo SDK)**.

Switch `notebooks/ground_segmentation_training.ipynb` to **Select Kernel → Select Another Kernel → Colab → existing server → Python 3.10 (Waymo SDK)**. Refresh the list if necessary. This is a Linux venv on the remote server; selecting a local Mac venv will not run Waymo's Linux wheel. Drive mounts and ADC credentials initialized in section 1 are reused on the same server. Continue at section 2 after switching; its variables are initialized independently of the installer. On an already configured server, skip section 1. The old `model_setup.ipynb` and `setup_waymo_kernel.ipynb` have been consolidated into this notebook.

The SDK's exact JAX 0.4.13 dependency uses the official archived Linux wheel. No `--no-deps` workaround is used. The SDK is available as `v2` and `lidar_utils`; the training notebook explicitly calls `convert_waymo_frame()` after loading matching calibration and pose components.

The GCP/cache workflow is preserved from the original Chrome notebook linked above; the labeled-example cell now joins calibration and poses and converts with the SDK. Kernel setup overrides Colab’s global IPython class/extensions so the isolated Python 3.10 kernel can start, and verifies kernel startup before reporting success.

## Calibrated frame API

`matching_component_row(path, reference, keys)` reads exactly one matching flat v2 Parquet row using an Arrow filter; missing or duplicate matches raise `ValueError`. Join LiDAR, pixel poses and labels on segment, frame timestamp and laser name. Calibration uses segment and laser; vehicle pose uses segment and timestamp.

```python
from src.data_parser import convert_waymo_frame
sample = convert_waymo_frame(
    lidar_row, calibration_row,
    lidar_pose_row=lidar_pose_row, vehicle_pose_row=vehicle_pose_row,
    label_row=label_row, return_index=1,
)
points = sample['points']
semantic_labels = sample['semantic_labels']
labeled_mask = sample['labeled_mask']
# Future supervised inputs/targets must apply the same mask to both arrays.
labeled_points = points[labeled_mask]
labeled_semantics = semantic_labels[labeled_mask]
```

XYZ is in meters in the vehicle frame. With both poses, per-pixel acquisition poses transform points through world coordinates into the vehicle frame at the frame timestamp. Without poses, geometry is calibrated but not motion compensated; supplying only one pose raises `ValueError`. TOP pixel poses from return 1 apply to both returns. Call separately with `return_index=2` for the second return: it has its own ranges, labels and valid mask. The notebook keeps return 1 as `sample` and validates both returns without combining them.

The result includes `points` (N×3), `intensity`, `elongation`, `pixel_indices` (N×2 row/column), `valid_mask` (H×W), `semantic_labels`, `instance_labels`, `labeled_mask` (N), and `motion_compensated`. Every point array follows the SDK's row-major `range > 0` order. Labels are gathered from the same return and pixels: channel 0 is instance ID, channel 1 is semantic ID. No NLZ filter or binary ground mapping is applied. When no label row is supplied, all three label fields are `None`. Missing returns, mismatched component keys, incompatible label/pose dimensions, nonfinite XYZ, and inconsistent point counts are rejected.

The notebook's validation cell checks both real returns against the SDK Cartesian range image, finite XYZ, features, pixel indices, semantic/instance ordering, and unlabeled masking. It also checks mismatched component keys, incomplete pose pairs and malformed labels. This is a single-frame integration check, not a dataset-wide quality assessment or an ML training run.

SDK conversion reference: [Waymo LiDAR utilities](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/v2/perception/utils/lidar_utils.py).

## Notebook helpers

The notebook is a short workflow; implementation lives in `src/colab_setup/`:

- `install.py`: SDK installation, Drive/GCP authentication and kernel registration/boot check.
- `requirements.txt`: canonical pinned Colab dependencies.
- `runtime.py`: kernel checks, runtime paths and source reloading.
- `data.py`: bucket listing, bounded cache and calibrated labeled-frame loading.
- `validation.py`: both-return geometry/label checks and invalid-input rejection checks.

Importing these helpers does not install packages or download data. The notebook calls them explicitly. `runtime` holds paths, `data` exposes component access, and `frame` holds matched rows plus `frame.sample`. The convenient `points`, `semantic_labels`, `labeled_mask` and `CHECKPOINT_DIR` variables remain available. Re-upload source and rerun the reload and downstream cells after edits.
