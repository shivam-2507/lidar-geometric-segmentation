"""Initialize the selected Waymo runtime and refresh uploaded source."""

def initialize_runtime():
    # Use the Python 3.10 venv; Drive/auth were initialized in section 1.
    import sys
    from pathlib import Path
    assert sys.version_info[:2] == (3, 10) and Path(sys.prefix) == Path('/content/waymo-py310'), 'Stop here: select Python 3.10 (Waymo SDK) on the same Colab server, then rerun this cell.'
    assert Path('/content/drive/MyDrive').exists(), 'Run section 1 on this Colab server first.'
    import tensorflow as tf
    from waymo_open_dataset import v2
    from waymo_open_dataset.v2.perception.utils import lidar_utils
    print('Waymo SDK ready; TensorFlow', tf.__version__)
    BASE = Path('/content/drive/MyDrive/geometric-segmentation-lidar')
    DATA = BASE/'data'
    # Use the current source uploaded from VS Code, never a stale Drive snapshot.
    PROJECT = next((p for p in (Path('/content'), Path('/content/lidar-geometric-segmentation')) if (p/'geometric/data_parser.py').exists()), None)
    assert PROJECT is not None, 'Upload the geometric, learned, hybrid and scripts directories to Colab, then rerun setup.'
    if str(PROJECT) not in sys.path: sys.path.insert(0, str(PROJECT))
    CACHE = Path('/content/waymo_gcp_cache')
    CACHE.mkdir(exist_ok=True)
    CHECKPOINT_DIR = BASE/'models'
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    print('Training kernel:', sys.version)
    print('Project:', PROJECT)
    print('Existing Drive data:', DATA)
    print('Temporary data cache:', CACHE)

    from types import SimpleNamespace
    return SimpleNamespace(project=PROJECT, data=DATA, cache=CACHE, checkpoint_dir=CHECKPOINT_DIR)

def reload_project_modules():
    # After editing/uploading the project, rerun this cell to refresh imported modules.
    # Explicit reload also works with Colab kernels whose autoreload uses removed APIs.
    import importlib
    import sys
    for name in ('geometric.plane_fit', 'geometric.data_parser', 'geometric.voxelizer', 'geometric.region_growing', 'geometric.visuals', 'geometric.main', 'scripts.colab_setup.data', 'scripts.colab_setup.validation'):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    print('Project modules refreshed. Rerun cells that create model instances after changes.')
