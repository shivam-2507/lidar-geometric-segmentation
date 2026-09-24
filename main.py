"""Main script for voxelizing and classifying point cloud data."""
import open3d as o3d
import numpy as np

from data.data_parser import load_frame
from src.voxelizer import voxel_classification

DATA_PATH = "/Users/shivamwalia/Documents/" \
    "Projects/lidar processor/geometric-segmentation-lidar/" \
    "data/" \
    "testing-lidar-17792628511034220885_2360_000_2380_000.parquet"


def visualize_voxel(classifications):
    """visualize with open3d"""
    ground_voxels = []
    non_ground_voxels = []
    for voxel, data in classifications.items():
        voxel_center = (np.array(voxel) + 0.5) * \
            0.5  # Assuming voxel size is 0.5
        if data['is_ground']:
            ground_voxels.append(voxel_center)
        else:
            non_ground_voxels.append(voxel_center)

    ground_voxels = np.array(ground_voxels)
    ground_pcd = o3d.geometry.PointCloud()
    ground_pcd.points = o3d.utility.Vector3dVector(ground_voxels)
    ground_pcd.paint_uniform_color([0, 1, 0])

    non_ground_voxels = np.array(non_ground_voxels)
    non_ground_pcd = o3d.geometry.PointCloud()
    non_ground_pcd.points = o3d.utility.Vector3dVector(non_ground_voxels)
    non_ground_pcd.paint_uniform_color([1, 0, 0])

    draw_geometries = getattr(o3d.visualization, "draw_geometries")
    draw_geometries([ground_pcd, non_ground_pcd])


def main():
    """main function to load frame"""
    points = load_frame(DATA_PATH, 0)
    voxel_size = 0.5
    iterations = 100
    classifications = voxel_classification(
        points,
        voxel_size,
        iterations
    )

    ground_count = sum(1 for v in classifications.values() if v['is_ground'])
    total_count = len(classifications)

    print(f"Total voxels: {total_count}")
    print(f"Ground voxels: {ground_count}")
    print(f"Non-ground voxels: {total_count - ground_count}")

    visualize_voxel(classifications)


if __name__ == "__main__":
    main()
