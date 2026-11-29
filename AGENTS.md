# Repository guidance

## Scope and current behavior

- The geometric ground classifier uses voxelization, RANSAC plane fitting and connected ground regions. The road pipeline also includes training, inference and geometric–neural fusion. Independent C16-100 is the latency-first research candidate. See [current results and reproduction guides](docs/README.md).
- Preserve existing user edits. Keep `notebooks/segmentation_training.ipynb` deleted unless explicitly asked to restore it.
- The user runs all full neural-network training jobs. Do not launch training, sweeps or background retraining. Keep semantic class mappings fixed and download additional datasets only when explicitly requested.

## Deployment goal: fast inference on NVIDIA Jetson Orin Nano

- The eventual ML pipeline should prioritize the lowest practical end-to-end inference latency on an NVIDIA Jetson Orin Nano while meeting an explicitly agreed accuracy requirement. Consider this deployment goal whenever choosing representations, dependencies, model operations, and runtime code.
- Measure preprocessing, model execution, and postprocessing together, not just model forward time. Benchmark batch size 1 on the target Jetson and report median/p95 latency, peak memory, and sustained performance with the power mode and software versions recorded. Do not promise FPS from desktop measurements or hardware specifications.
- C16-100 uses a compact 2D segmentation CNN over a fixed-size Waymo TOP range image. Investigate whether the deployment sensor supplies compatible organized scans. Prefer a small feature set and standard TensorRT-compatible operations; preserve pixel/point correspondence. Target-device measurements are still required to choose a deployment architecture.
- Plan to train off-device, export through ONNX, and build/benchmark TensorRT on the Jetson using its compatible JetPack/TensorRT versions. Validate export and target-device latency early, before investing in full training. Start with FP16; consider INT8 only after measuring its latency and accuracy with representative data.
- Minimize CPU/GPU transfers, repeated allocations, and Python per-point/per-voxel work in the inference path. Reuse buffers where practical. Keep the geometric classifier as a comparison baseline and profile it before deciding which stages need replacement or optimization.
- The deployment LiDAR, Orin Nano memory variant, power budget, required scan rate/latency, and acceptable accuracy are not yet specified. Confirm these before committing to sensor-specific inputs or performance targets. Waymo training data does not establish performance on the deployment sensor.
- Resolve road versus ground segmentation before training or scoring: the current `src/ml/targets.py` implements a road/non-road policy, which is not automatically a ground or traversability policy. Do not silently change semantic mappings.
- This goal guides future authorized work; it does not by itself authorize model training, dataset downloads, or replacing the existing geometric pipeline.

## Running the geometric classifier

Use `notebooks/ground_segmentation_training.ipynb` on the existing Colab server with **Python 3.10 (Waymo SDK)**. Upload the full `src` folder before setup. On a new server, run section 1 on the default Colab kernel to install the SDK and authenticate, then switch this same notebook to the Waymo kernel and run sections 2–4 (source setup, reload, data loading and validation). Do not use Run All across the initial kernel switch. Section 5 contains an optional geometric classifier cell. Then run this in a new code cell:

```python
from src.voxelizer import voxel_classification
from src.region_growing import VoxelUF

classifications = voxel_classification(
    points, voxel_size=0.5, iterations=100,
    distance_threshold=0.1, angle_threshold=10,
)
segment_ids = VoxelUF().group_voxels(classifications)
ground_count = sum(v['is_ground'] for v in classifications.values())
print('Voxels:', len(classifications))
print('Ground voxels:', ground_count)
print('Ground regions:', len(set(segment_ids.values())))
```

`points` is the calibrated, motion-compensated return-1 point cloud. Classification returns a dictionary keyed by voxel coordinates, not a per-point semantic prediction. Its ground flag is a plane-orientation heuristic; horizontal roofs or other surfaces can also qualify. RANSAC is stochastic. Duplicate/collinear samples are skipped, and voxels without a valid plane are classified as non-ground (normal/centroid are None); this fallback does not establish that they contain obstacles. Do not claim semantic accuracy from successful execution alone.

### Launch locally (macOS / zsh)

Create and activate a local environment, then install the classifier dependencies:

```sh
cd ~/Desktop/lidar-geometric-segmentation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`src.main` imports Matplotlib and Open3D only when visualization is enabled. Local requirements constrain NumPy to below 2 for compatibility with Open3D 0.18; mixing that Open3D release with NumPy 2 can cause native segmentation faults during geometry coloring. After updating requirements, rerun the install command in an existing venv. This local geometric demonstration does not require the Waymo SDK environment.

Set the path to an existing local Waymo v2 **LiDAR component** Parquet file (replace the example path; do not point to a segmentation-label file):

```sh
export LIDAR_PARQUET_PATH="/absolute/path/to/lidar.parquet"
```

Run with interactive Open3D windows:

```sh
DISABLE_VISUALIZATION=0 python -m src.main
```

Or run with terminal output only:

```sh
DISABLE_VISUALIZATION=1 python -m src.main
```

On subsequent terminal sessions, run `cd ~/Desktop/lidar-geometric-segmentation`, `source .venv/bin/activate`, and set `LIDAR_PARQUET_PATH` again before launching. Use `deactivate` when finished.

The local entry point classifies zero-based row 5 and prints voxel and region counts. Its legacy `load_frame()` reads the Parquet file into memory and uses approximate sensor angles; this is not the calibrated Waymo path. Use the Colab notebook above for calibrated, motion-compensated XYZ. Avoid desktop visualization on the Colab CPU server.

## Remote development

- Remote venv: `/content/waymo-py310`; Waymo SDK 1.6.7 and TensorFlow 2.13. Use section 1 of `notebooks/ground_segmentation_training.ipynb` to recreate it on a new runtime, then switch the same notebook to the registered Waymo kernel and continue at section 2. Keep the notebook concise: installation, runtime, data-access and validation logic lives in `src/colab_setup/`; the notebook calls those helpers. Canonical SDK pins are `src/colab_setup/requirements.txt`; the root `requirements-waymo-py310.txt` forwards to them.
- Local source edits do not automatically reach Colab. Upload the local `src` folder using VS Code's **Upload to Colab**, verify `/content/src/data_parser.py`, and rerun the notebook's module-reload cell.
- Keep source in Python files. Do not commit embedded source-sync snippets or `Path(...).write_text(...)` copies of modules in notebooks.
- The Git-tracked notebook is a separate development copy from the original Drive notebook linked in the [Colab guide](docs/HISTORICAL_OVERVIEW.md#work-in-vs-code). Do not overwrite the Drive notebook as part of ordinary repository edits.

## Waymo geometry and labels

- Use `convert_waymo_frame()` for calibrated geometry. Keep `load_frame()` as a legacy compatibility API.
- Join LiDAR, segmentation labels and pixel poses on segment, frame timestamp and laser name. Calibration joins on segment and laser; vehicle pose joins on segment and timestamp. Use `matching_component_row()` for unique filtered component lookups.
- Motion compensation requires both TOP pixel poses and vehicle pose. XYZ is in meters in the vehicle frame at the frame timestamp. TOP return-1 pixel poses apply to both returns.
- Each return uses its own range image, labels and `range > 0` mask. Point arrays and semantic/instance labels must share row-major valid-pixel order.
- Semantic ID 0 means unlabeled, not non-ground. Preserve original semantic IDs. For future supervised targets or evaluation, apply the same `labeled_mask` to points and labels; define a ground-class policy explicitly before scoring binary predictions. Geometric inference itself does not require labels.

## Data and storage

- Official bucket: `waymo_open_dataset_v_2_0_1`.
- Drive base: `/content/drive/MyDrive/geometric-segmentation-lidar`.
- Temporary cache: `/content/waymo_gcp_cache`, capped at 4 GB by the notebook helper.
- Reuse existing Drive data and cached components. Preserve the working GCP authentication, listing, on-demand download, checksum and cache-limit workflow. No bulk downloads or duplicate datasets in Drive.
- Keep training and evaluation segments separate. Dataset files, credentials, environments and checkpoints stay out of Git.

## Validation and delivery

- After parser changes, upload current source and run the notebook's real-frame validation on the Waymo kernel. Check both returns, finite XYZ, point counts, feature/label ordering, unlabeled masking, mismatched keys, incomplete pose pairs and label dimensions. Report actual results and distinguish single-frame checks from dataset-wide validation.
- When modifying classification behavior, use focused geometric cases, including sparse and degenerate inputs where relevant. Do not introduce model training as a test.
- Before committing, clear notebook outputs and execution counts, remove temporary sync/debug code, check Python/notebook syntax and run `git diff --check`.
- Stage only relevant changes. Commit and push when requested; the existing destination is `origin/main`. Never force-push or discard unrelated edits.
