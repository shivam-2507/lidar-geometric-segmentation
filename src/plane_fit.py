# from data_parser import load_frame, visualize_points
# the idea behind this is that if the plane generated is basically (0,0,1) then it is ground, if not
# is some other object, this will be fit to a model later

import math
import numpy as np


def calc_plane(points1, points2, points3):
    """
    input of 3d points, output the plane equation, this calculation
    for 
    """

    # determine the normal vector of the plane
    v1 = points2 - points1
    v2 = points3 - points1

    normal = np.cross(v1, v2)

    normal = normal / np.linalg.norm(normal)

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
    """

    centroid = points.mean(axis=0)
    centered = points - centroid

    cov = np.cov(centered.T)

    eigvals, eigenvec = np.linalg.eigh(cov)

    print("eigenvals:", eigvals)
    print("eigen vector \n", eigenvec)

    normal = eigenvec[:, 0]
    normal = normal/np.linalg.norm(normal)

    return centroid, normal

# test case 1
# points_1 = np.array([
#     (0, 0, 0),
#     (1, 0, 0),
#     (0, 1, 0),
#     (1, 1, 0),
#     (0.5, 0.5, 0)
# ])
# plane_fit(points_1)


# test case 2
np.random.seed(0)
n_points = 300

x = np.random.uniform(-5, 5, n_points)
y = np.random.uniform(-5, 5, n_points)
z = np.random.normal(0, 0.02, n_points)
points = np.column_stack([x, y, z])
outliers = np.random.uniform(-100, 100, (10, 3))
points = np.append(points, outliers, axis=0)


# # print(points)

centroid, normal = plane_fit(points)
print("Centroid:\n", centroid)
print("Normal:\n", normal)

# test case 3
# z_sloped = 0.2*x + np.random.normal(0, 0.02, n_points)
# points_sloped = np.column_stack([x, y, z_sloped])

# centroid, normal = plane_fit(points_sloped)
# print("Centroid:\n", centroid)
# print("Normal:\n", normal)
