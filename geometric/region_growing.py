"""Group Ground Regions Together Using Union-Find"""
import numpy as np


class VoxelUF:
    """Union-Find to group voxels based on connectivity"""

    def __init__(self):
        self.parent = {}

    def find(self, voxel):
        """find the root of the voxel"""
        if voxel not in self.parent:
            self.parent[voxel] = voxel
        if self.parent[voxel] != voxel:
            self.parent[voxel] = self.find(self.parent[voxel])
        return self.parent[voxel]

    def union(self, voxel1, voxel2):
        """join 2 voxels together"""
        root1 = self.find(voxel1)
        root2 = self.find(voxel2)
        if root1 != root2:
            self.parent[root2] = root1

    def group_voxels(self, classifications):
        """Group ground voxels, preserving the original representative IDs."""
        from geometric.optimized_regions import indexed_regions

        # Incremental callers can have existing unions outside this input.
        if not self.parent and len(classifications) >= 64:
            cells = [key for key, value in classifications.items() if value['is_ground']]
            result = indexed_regions(cells)
            if result is not None:
                self.parent.update(result)
                return result
        return self.group_voxels_reference(classifications)

    def group_voxels_reference(self, classifications):
        """group voxels based on connectivity with larger search radius"""

        ground_voxels = [v for v, data in classifications.items()
                         if data['is_ground']]

        # Check neighbors within a radius (e.g., ±2 instead of ±1)
        radius = 2
        directions = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    if dx != 0 or dy != 0 or dz != 0:
                        directions.append((dx, dy, dz))

        for voxel in ground_voxels:
            for dx, dy, dz in directions:
                neighbor = (voxel[0] + dx, voxel[1] + dy, voxel[2] + dz)
                if neighbor in classifications and classifications[neighbor]['is_ground']:
                    self.union(voxel, neighbor)

        segment_ids = {}
        for voxel in ground_voxels:
            root = self.find(voxel)
            segment_ids[voxel] = root

        return segment_ids
