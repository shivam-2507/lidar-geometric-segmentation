# LiDAR ground segmentation

Geometric ground segmentation with voxelization, RANSAC plane fitting, and connected regions. The project does not yet include a learned model or training loop.

## Work in VS Code

Open this repository folder and `notebooks/ground_segmentation_training.ipynb`.
The Google Colab, Microsoft Python, and Jupyter extensions are installed/recommended.

1. Choose **Select Kernel → Colab → Auto Connect**, then sign into your Google account. Select a GPU server later when your model needs one; CPU is enough for the setup checks.
2. Right-click the local **src** folder in Explorer → **Upload to Colab**. The runtime should contain `/content/src/data_parser.py`. Colab's Contents view shows remote files.
3. Run the notebook top to bottom. It authenticates Google Drive/GCP, installs dependencies, lists official Waymo training/validation segments, reuses your existing Drive sample, and loads one matching labeled training frame.
4. Edit Python files locally, save, then upload **src** again. Rerun the explicit module-reload cell to refresh modules; recreate model instances after changing their classes. Notebook cells themselves execute directly on the selected remote kernel.
5. Add your model/training cells. Save checkpoints to `CHECKPOINT_DIR` on Drive; `/content` is temporary.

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

The original parser uses approximate beam angles. Accurate training needs calibrated XYZ, point/label alignment, a defined ground-class mapping, and exclusion of unlabeled points. The existing test segment has zero label rows; use training/validation splits. Keep segments separate between training and evaluation.

Official extension documentation: https://github.com/googlecolab/colab-vscode/wiki/User-Guide
