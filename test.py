import matplotlib.pyplot as plt
import numpy as np


def ransac_plane_fit(points, iterations, distance_threshold):
    n_points = len(points)
    best_inlier_count = 0
    best_inlier_indices = []
    best_normal = None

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


def visualize_ransac_results(points, inlier_indices, normal, centroid=None):
    """
    Plots the point cloud with RANSAC ground inliers in green, 
    outliers in red, and the estimated plane normal as a blue arrow.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Create a boolean mask for inliers
    is_inlier = np.zeros(len(points), dtype=bool)
    is_inlier[inlier_indices] = True

    inliers = points[is_inlier]
    outliers = points[~is_inlier]

    # 1. Plot Inliers (Ground) in Green
    ax.scatter(inliers[:, 0], inliers[:, 1], inliers[:, 2],
               c='green', s=10, alpha=0.6, label=f'Inliers / Ground ({len(inliers)})')

    # 2. Plot Outliers (Non-Ground) in Red
    ax.scatter(outliers[:, 0], outliers[:, 1], outliers[:, 2],
               c='red', s=20, alpha=0.8, label=f'Outliers / Objects ({len(outliers)})')

    # 3. Plot Surface Normal Vector starting at the centroid
    if centroid is None:
        centroid = inliers.mean(axis=0)

    # Ensure normal points upward for visualization
    if normal[2] < 0:
        normal = -normal

    ax.quiver(
        centroid[0], centroid[1], centroid[2],
        normal[0], normal[1], normal[2] * 2,  # Scale for visibility
        color='blue', length=3.0, arrow_length_ratio=0.2, linewidth=3, label="Normal Vector"
    )

    ax.set_title("RANSAC Ground Plane Segmentation")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend()
    plt.show()


# --- Example Usage ---
normal, inlier_indices = ransac_plane_fit(
    points, iterations=100, distance_threshold=0.1)
visualize_ransac_results(points, inlier_indices, normal)
