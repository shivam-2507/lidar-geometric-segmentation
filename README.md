# LiDAR ground segmentation

Geometric ground segmentation with voxelization, RANSAC plane fitting, and connected regions. The project does not yet include a learned model or training loop.

## Work in VS Code

Open this repository folder and `notebooks/ground_segmentation_training.ipynb`.
The Google Colab, Microsoft Python, and Jupyter extensions are installed/recommended.

1. Run `notebooks/setup_waymo_kernel.ipynb` on the existing Colab server’s default Python 3 kernel (see below). Then select **Python 3.10 (Waymo SDK)** for the training notebook on that same server. CPU is enough for the setup checks.
2. Right-click the local **src** folder in Explorer → **Upload to Colab**. The runtime should contain `/content/src/data_parser.py`. Colab's Contents view shows remote files.
3. Run the notebook top to bottom. It reuses the installer’s Drive/GCP authentication, lists official Waymo training/validation segments, reuses your existing Drive sample, and loads one matching labeled training frame.
4. Edit Python files locally, save, then upload **src** again. Rerun the explicit module-reload cell to refresh modules; recreate model instances after changing their classes. Notebook cells themselves execute directly on the selected remote kernel.
5. Review the real-frame validation results for both LiDAR returns before future model work. Save future checkpoints to `CHECKPOINT_DIR` on Drive; `/content` is temporary.

**The local notebook is the development copy.** The [original Drive notebook](https://colab.research.google.com/drive/1ago0_FB8zGlS_GQTte0eGvXc-6aOZ72k) remains available but does not automatically mirror local edits. Use the Git-tracked notebook consistently to avoid divergent copies.

## Commit and push

Use VS Code **Source Control**: review changes → stage the intended files → enter a commit message → Commit → Push (or Sync Changes).

Equivalent terminal commands from this folder:

```sh
git status
git add src notebooks/ground_segmentation_training.ipynb README.md
git commit -m "Describe your change"
git push
```

The existing `origin` is `https://github.com/shivam-2507/lidar-geometric-segmentation.git`.
Clear notebook outputs before committing (notebook toolbar → Clear All Outputs) so data and transient authentication output do not enter Git. Dataset files, checkpoints, local environments and `.env` files are ignored.

## Data access and remaining ML work

Data comes from the official Waymo Perception v2.0.1 bucket, `gs://waymo_open_dataset_v_2_0_1`, using your Google credentials. Only requested components download; temporary cache capacity is 4 GB. Existing Drive data is reused, not duplicated.

`src.data_parser.convert_waymo_frame()` uses the Waymo SDK for calibrated XYZ and aligned labels. The notebook supplies TOP pixel poses and vehicle pose for motion compensation. `load_frame()` remains a legacy approximate decoder for compatibility, not training geometry. A ground-class mapping is still deliberately undefined; semantic ID 0 means unlabeled and must be excluded from supervised targets. The existing test segment has zero label rows; use training/validation splits. Keep segments separate between training and evaluation.

Official extension documentation: https://github.com/googlecolab/colab-vscode/wiki/User-Guide

## Waymo SDK Python 3.10 kernel

Open `notebooks/setup_waymo_kernel.ipynb` in VS Code and select the existing **Colab server's default Python 3** kernel. Run the installer once per new server. It creates `/content/waymo-py310`, installs `requirements-waymo-py310.txt` (embedded in the notebook for remote bootstrapping), checks dependencies and actual Waymo v2 LiDAR utility imports, then registers **Python 3.10 (Waymo SDK)**.

Switch `notebooks/ground_segmentation_training.ipynb` to **Select Kernel → Select Another Kernel → Colab → existing server → Python 3.10 (Waymo SDK)**. Refresh the list if necessary. This is a Linux venv on the remote server; selecting a local Mac venv will not run Waymo's Linux wheel. Drive mounts and ADC credentials initialized by the installer are reused on the same server.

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
