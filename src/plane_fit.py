# from data_parser import load_frame, visualize_points

import math
import numpy as np


def calc_plane(points1, points2, points3):
    """
    input of 3d points, output the plane equation
    """

    # determine the normal vector of the plane
    v1 = points2 - points1
    v2 = points3 - points1

    normal = np.cross(v1, v2)

    normal = normal / np.linalg.norm(normal)

    return normal

    # calc vectors be


set1 = np.array([0, 0, 0])
set2 = np.array([1, 0, 0])
set3 = np.array([0, 1, 0])

result = calc_plane(set1, set2, set3)
print("Normal vector of the plane:", result)
