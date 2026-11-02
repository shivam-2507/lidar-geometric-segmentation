# from data_parser import load_frame, visualize_points
# the idea behind this is that if the plane generated is basically (0,0,1) then it is ground, if not
# is some other object, this will be fit to a model later

import math
import numpy as np


def calc_plane(points1, points2, points3):
    """
    Unit plane normal from three points, or None for degenerate samples.
    """

    # determine the normal vector of the plane
    v1 = points2 - points1
    v2 = points3 - points1

    normal = np.cross(v1, v2)

    norm = np.linalg.norm(normal)
    scale = np.linalg.norm(v1) * np.linalg.norm(v2)
    # Duplicate/collinear samples do not define a plane. Use a relative
    # tolerance so the test does not depend on the coordinate units.
    if not np.isfinite(norm) or not np.isfinite(scale) or norm <= 1e-10 * scale:
        return None
    normal = normal / norm

    return normal


def plane_fit(points):
    """
    Calculate the best fit plane for a set of 3D points using covariance and eigen decomp

    Args:
        points: A numpy array of shape (N, 3) representing the 3D points. 
            - points = [[x1, y1, z1],
                        [x2, y2, z2],
                        ...
                        [xN, yN, zN]]

    Returns:
        centroid: centriod of the points
        normal vector: normal vector of the plane fit to the points
        Returns (None, None) for insufficient, nonfinite or collinear points.
    """

    if len(points) < 3 or not np.isfinite(points).all():
        return None, None
    centroid = points.mean(axis=0)
    centered = points - centroid

    cov = np.cov(centered.T)

    eigenvalues, eigenvec = np.linalg.eigh(cov)
    # A point or a line has no unique plane normal.
    if eigenvalues[-1] <= 0 or eigenvalues[1] <= 1e-12 * eigenvalues[-1]:
        return None, None

    # print("eigenvals:", _) # eigen value is a dead variable without this
    # print("eigen vector \n", eigenvec)

    normal = eigenvec[:, 0]
    normal = normal/np.linalg.norm(normal)

    return centroid, normal


def compute_iterations(probability, sample_size, confidence):
    """
    Computes number of iterations for RANSAC needed
    """

    iterations = math.log(1 - probability) / \
        math.log(1 - (1 - confidence) ** sample_size)

    return iterations


def ransac_plane_fit(points, iterations, distance_threshold):
    """
    RANdom SAmple Consensus for plane fitting in 3D space.
    Function randomly selects 3 points from input then iterates to find 
    the best fit plane and inlier points
    """
    n_points = len(points)
    best_inlier_count = 0
    best_inlier_indices = []
    best_normal = None

    if n_points < 3 or not np.isfinite(points).all():
        return best_normal, best_inlier_indices

    for i in range(iterations):
        sample_index = np.random.choice(n_points, size=3, replace=False)
        p1, p2, p3 = points[sample_index]

        normal = calc_plane(p1, p2, p3)
        if normal is None:
            continue

        distance = np.abs(np.dot(points - p1, normal))

        inlier_indices = np.where(distance < distance_threshold)[0]
        inlier_count = len(inlier_indices)

        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_inlier_indices = inlier_indices
            best_normal = normal

    return best_normal, best_inlier_indices


def ransac_cov(points, iterations, distance_threshold):
    """takes inlier points, then uses covariance to find the best fit plane"""
    normal, inliers_indices = ransac_plane_fit(
        points, iterations, distance_threshold)

    if normal is None or len(inliers_indices) < 3:
        return None, None, points[:0]
    inlier_points = points[inliers_indices]
    centroid, refined_normal = plane_fit(inlier_points)
    if refined_normal is None:
        return None, None, points[:0]

    return centroid, refined_normal, inlier_points

# ------------ TEST CASES ------------

# # test case 1
# # points_1 = np.array([
# #     (0, 0, 0),
# #     (1, 0, 0),
# #     (0, 1, 0),
# #     (1, 1, 0),
# #     (0.5, 0.5, 0)
# # ])
# # plane_fit(points_1)


# # test case 2
# np.random.seed(0)
# n_points = 300

# x = np.random.uniform(-5, 5, n_points)
# y = np.random.uniform(-5, 5, n_points)
# z = np.random.normal(0, 0.02, n_points)
# points = np.column_stack([x, y, z])
# centroid, normal = plane_fit(points)
# print("Centroid (w/o outliers):\n", centroid)
# print("Normal (w/o outliers):\n", normal)
# outliers = np.random.uniform(-100, 100, (10, 3))
# points = np.append(points, outliers, axis=0)


# # # print(points)

# centroid, normal = plane_fit(points)
# print("Centroid:\n", centroid)
# print("Normal:\n", normal)

# centroid, normal, inlier_points = ransac_cov(
#     points, iterations=100, distance_threshold=0.1)
# print("RANSAC centroid:", centroid)
# print("RANSAC normal:", normal)
# print("Inlier count:", len(inlier_points))
# # test case 3
# # z_sloped = 0.2*x + np.random.normal(0, 0.02, n_points)
# # points_sloped = np.column_stack([x, y, z_sloped])

# # centroid, normal = plane_fit(points_sloped)
# # print("Centroid:\n", centroid)
# # print("Normal:\n", normal)
