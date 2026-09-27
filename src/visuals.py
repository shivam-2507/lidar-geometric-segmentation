import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt


def visualize_segments_open3d(segment_ids, voxel_size=0.1):
    """
    Color each voxel segment a unique random color using Open3D.
    """
    # 1. Get unique segment IDs and assign a unique RGB color to each
    unique_segments = list(set(segment_ids.values()))

    # Generate distinct colors using a Matplotlib colormap
    cmap = plt.get_cmap("tab20")
    color_map = {
        seg_id: cmap(i % 20)[:3]  # Extract RGB values (0 to 1)
        for i, seg_id in enumerate(unique_segments)
    }

    # 2. Extract voxel coordinates and assigned colors
    voxels = np.array(list(segment_ids.keys()))
    colors = np.array([color_map[seg_id] for seg_id in segment_ids.values()])

    # 3. Create a Point Cloud representation (or VoxelGrid)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(voxels * voxel_size)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Convert point cloud to voxel grid for proper 3D rendering
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
        pcd, voxel_size=voxel_size)

    # 4. Render interactive window
    draw_geometries = getattr(o3d.visualization, "draw_geometries")
    draw_geometries([voxel_grid])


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
