"""Main script for voxelizing and classifying point cloud data."""
import os
from collections import Counter
from pathlib import Path

from geometric.data_parser import load_frame
from geometric.voxelizer import voxel_classification
from geometric.region_growing import VoxelUF

DATA_PATH = os.environ.get(
    "LIDAR_PARQUET_PATH",
    str(
        Path(__file__).resolve().parents[1]
        / "data"
        / "testing_lidar_17792628511034220885_2360_000_2380_000.parquet"
    ),
)


def main():
    """main function to load frame"""
    points = load_frame(DATA_PATH, 5)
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

    uf = VoxelUF()
    segment_ids = uf.group_voxels(classifications)
    unique_segments = len(set(segment_ids.values()))

    print(f"Found {unique_segments} ground segments")

    segment_counts = Counter(segment_ids.values())
    for segment_id, count in segment_counts.most_common(5):
        print(f"Segment {segment_id}: {count} voxels")

    if os.environ.get("DISABLE_VISUALIZATION", "0") != "1":
        from geometric.visuals import visualize_segments_open3d, visualize_voxel

        visualize_voxel(classifications)
        visualize_segments_open3d(segment_ids, voxel_size=voxel_size)


if __name__ == "__main__":
    main()
