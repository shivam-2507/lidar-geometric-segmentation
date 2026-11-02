import numpy as np
import pandas as pd


def load_frame(parquet_path, frame_index):
    """Legacy approximate XYZ decoder; use convert_waymo_frame for calibrated training."""

    df = pd.read_parquet(parquet_path)
    row = df.iloc[frame_index]

    values = np.array(row["[LiDARComponent].range_image_return1.values"])
    shape = row["[LiDARComponent].range_image_return1.shape"]
    range_image = values.reshape(shape)

    range_m = range_image[..., 0]

    valid_mask = range_m > 0

    height, width = shape[0], shape[1]

    azimuth = np.linspace(0, 2 * np.pi, width)

    inclination_min = -0.3001  # approx rads for Waymo top LiDAR
    inclination_max = 0.0430
    inclination = np.linspace(inclination_min, inclination_max, height)

    # Create 2D angle grids
    azimuth_grid, inclination_grid = np.meshgrid(azimuth, inclination)

    x_sensor = range_m * np.cos(inclination_grid) * np.cos(azimuth_grid)
    y_sensor = range_m * np.cos(inclination_grid) * np.sin(azimuth_grid)
    z_sensor = range_m * np.sin(inclination_grid)

    points_xyz_sensor = np.stack(
        [x_sensor[valid_mask], y_sensor[valid_mask], z_sensor[valid_mask]], axis=-1
    )

    print("Extracted points shape:", points_xyz_sensor.shape)

    return points_xyz_sensor




def visualize_points(points):
    """Open3D visuals for a generated set of points, mainly a debug tool"""
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    # Open3D exposes this function dynamically, so use getattr for static analyzers.
    draw_geometries = getattr(o3d.visualization, "draw_geometries")
    draw_geometries([pcd])

SEGMENT_KEY = 'key.segment_context_name'
FRAME_KEYS = (SEGMENT_KEY, 'key.frame_timestamp_micros', 'key.laser_name')


def matching_component_row(parquet_path, reference, keys):
    """Read one matching component without expanding a whole segment in RAM."""
    import pyarrow.dataset as ds
    dataset = ds.dataset(str(parquet_path), format='parquet')
    expression = None
    for key in keys:
        condition = ds.field(key) == reference[key]
        expression = condition if expression is None else expression & condition
    rows = dataset.scanner(filter=expression, batch_size=1).to_batches()
    match = None
    for batch in rows:
        for row in batch.to_pylist():
            if match is not None:
                raise ValueError(f'Multiple component rows match {keys}')
            match = row
    if match is None:
        raise ValueError(f'No component row matches {keys}')
    return match


def _check_keys(reference, row, keys, name):
    for key in keys:
        if key not in reference or key not in row or row[key] != reference[key]:
            raise ValueError(f'{name} does not match LiDAR on {key}')


def convert_waymo_frame(lidar_row, calibration_row, *, lidar_pose_row=None,
                        vehicle_pose_row=None, label_row=None, return_index=1):
    """Calibrated XYZ in vehicle coordinates, with optional ego-motion correction.

    Inputs are flat Waymo v2 Parquet row dictionaries. Supply BOTH pose rows
    for motion correction (available for TOP LiDAR). Labels remain Waymo class
    IDs: class 0 is unlabeled, not non-ground. No binary ground mapping is assumed.
    XYZ is in meters in the vehicle frame; paired poses transform each pixel
    through world coordinates back to the vehicle frame at the frame timestamp.
    Return 1 or 2 uses the same TOP pixel poses, but its own range/label mask.
    Output arrays share row-major range > 0 pixel order (no NLZ filtering).
    """
    from waymo_open_dataset import v2
    from waymo_open_dataset.v2.perception.utils import lidar_utils
    if return_index not in (1, 2):
        raise ValueError('return_index must be 1 or 2')
    _check_keys(lidar_row, calibration_row, (SEGMENT_KEY, 'key.laser_name'), 'Calibration')
    if (lidar_pose_row is None) != (vehicle_pose_row is None):
        raise ValueError('Supply both LiDAR pixel poses and vehicle pose, or neither')
    pixel_pose = frame_pose = None
    if lidar_pose_row is not None:
        _check_keys(lidar_row, lidar_pose_row, FRAME_KEYS, 'LiDAR pose')
        _check_keys(lidar_row, vehicle_pose_row, FRAME_KEYS[:2], 'Vehicle pose')
        pixel_pose = v2.LiDARPoseComponent.from_dict(lidar_pose_row).range_image_return1
        frame_pose = v2.VehiclePoseComponent.from_dict(vehicle_pose_row)
    lidar = v2.LiDARComponent.from_dict(lidar_row)
    calibration = v2.LiDARCalibrationComponent.from_dict(calibration_row)
    range_image = getattr(lidar, f'range_image_return{return_index}')
    if range_image is None:
        raise ValueError(f'LiDAR return {return_index} is unavailable')
    ranges = range_image.tensor.numpy()
    if pixel_pose is not None and tuple(pixel_pose.tensor.shape) != (*ranges.shape[:2], 6):
        raise ValueError('Pixel pose shape does not match LiDAR')
    valid = ranges[..., 0] > 0
    points = lidar_utils.convert_range_image_to_point_cloud(
        range_image, calibration, pixel_pose=pixel_pose, frame_pose=frame_pose
    ).numpy()
    if points.shape != (int(valid.sum()), 3):
        raise ValueError('SDK point count does not match valid range pixels')
    result = {
        'points': points,
        'intensity': ranges[..., 1][valid],
        'elongation': ranges[..., 2][valid],
        'pixel_indices': np.argwhere(valid),
        'valid_mask': valid,
        'semantic_labels': None,
        'instance_labels': None,
        'labeled_mask': None,
        'motion_compensated': pixel_pose is not None,
    }
    if label_row is not None:
        _check_keys(lidar_row, label_row, FRAME_KEYS, 'Segmentation labels')
        labels = v2.LiDARSegmentationLabelComponent.from_dict(label_row)
        label_return = getattr(labels, f'range_image_return{return_index}')
        if label_return is None:
            raise ValueError(f'Segmentation return {return_index} is unavailable')
        label_image = label_return.tensor.numpy()
        if label_image.shape != (*valid.shape, 2):
            raise ValueError('Label range image shape does not match LiDAR')
        result['instance_labels'] = label_image[..., 0][valid]
        result['semantic_labels'] = label_image[..., 1][valid]
        result['labeled_mask'] = result['semantic_labels'] != 0
    if not np.isfinite(points).all():
        raise ValueError('SDK conversion produced nonfinite XYZ coordinates')
    return result
