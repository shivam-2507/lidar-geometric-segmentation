import numpy as np
import pandas as pd
import open3d as o3d


def load_frame(parquet_path, frame_index):
    """Decoding logic for a singular frame"""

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
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    # Open3D exposes this function dynamically, so use getattr for static analyzers.
    draw_geometries = getattr(o3d.visualization, "draw_geometries")
    draw_geometries([pcd])





# path = "/Users/shivamwalia/Documents/Projects/lidar processor/geometric-segmentation-lidar/data/testing-lidar-17792628511034220885_2360_000_2380_000.parquet"


# frame_zero = load_frame(path, 0)
# visualize_points(frame_zero)
