"""Voxelization and plane classification for point cloud data."""
import numpy as np
# import time

from geometric.plane_fit import ransac_cov


def voxelize(points, voxel_size):
    """"figure out the voxel coordinates of the points"""
    voxel_coords = np.floor(points/voxel_size).astype(int)
    return voxel_coords


def group_voxel(voxel_coords, points):
    """place points into voxel"""
    unique_voxels = np.unique(voxel_coords, axis=0)

    for voxel in unique_voxels:
        mask = np.all(voxel_coords == voxel, axis=1)
        voxel_points = points[mask]
        print(f"Voxel {voxel} has {len(voxel_points)} points")


def plane_classification(voxel_points, iterations, distance_threshold=0.1, angle_threshold=10):
    """Classify by normal angle; sparse/degenerate voxels are not ground."""
    if len(voxel_points) < 3:
        return False, None, None, []

    centroid, normal, inlier_points = ransac_cov(
        voxel_points, iterations, distance_threshold)

    if normal is None:
        return False, None, None, []

    dot = np.clip(np.abs(normal[2]), 0.0, 1.0)
    angle = np.arccos(dot) * 180 / np.pi

    return angle < angle_threshold, centroid, normal, inlier_points


def voxel_classification(
    points,
    voxel_size,
    iterations,
    distance_threshold=0.1,
    angle_threshold=10,
):
    """classify each voxel as ground or non-ground"""
    voxel_coords = voxelize(points, voxel_size)
    unique_voxels = np.unique(voxel_coords, axis=0)

    classifications = {}

    # start_time = time.perf_counter()
    for voxel in unique_voxels:
        mask = np.all(voxel_coords == voxel, axis=1)
        voxel_points = points[mask]

        is_ground, centroid, normal, inliers = plane_classification(
            voxel_points, iterations, distance_threshold, angle_threshold)

        classifications[tuple(voxel)] = {
            'is_ground': is_ground,
            'centroid': centroid,
            'normal': normal,
            'inlier_count': len(inliers)
        }

    # end_time = time.perf_counter()
    # print(f"Voxel classification time: {end_time - start_time:.2f} seconds")

    return classifications
