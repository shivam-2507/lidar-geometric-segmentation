"""Point-order, mathematical and missing-evidence checks for fusion geometry."""
import unittest

import numpy as np

from src.hybrid.geometry import geometry_features


def patch(x, y, z, slope=0.0):
    dx, dy = np.meshgrid([0.02, 0.1, 0.18], [0.02, 0.1, 0.18])
    px = x + dx.ravel()
    return np.column_stack((px, y + dy.ravel(), z + slope * px))


class GeometryFeaturesTest(unittest.TestCase):
    def test_ransac_pca_alignment_residual_and_negative_cells(self):
        grid = np.linspace(0.04, 0.4, 6)
        dx, dy = np.meshgrid(grid, grid)
        floor = np.column_stack((dx.ravel() - 0.5, dy.ravel(), np.full(dx.size, 0.05)))
        outlier = [[-0.25, 0.25, 0.40]]
        wall = patch(1.0, 1.0, 0.18)[:, [2, 0, 1]]
        xyz = np.vstack((floor, outlier, wall, floor[:1]))
        a = geometry_features(xyz, distance_threshold=0.015)
        idx = len(floor)
        self.assertAlmostEqual(a['inlier_fraction'][idx], (len(floor) + 1) / (len(floor) + 2))
        self.assertAlmostEqual(a['plane_distance_m'][idx], 0.35)
        np.testing.assert_allclose(a['normal'][idx], [0, 0, 1], atol=1e-6)
        np.testing.assert_allclose(a['normal'][idx + 1], [1, 0, 0], atol=1e-6)
        self.assertTrue(a['ground_flag'][idx])  # inherits its voxel's flag
        self.assertFalse(a['ground_flag'][idx + 1])
        self.assertEqual(a['point_count'][0], len(floor) + 2)
        self.assertAlmostEqual(a['slope_deg'][idx + 1], 90.0)
        self.assertAlmostEqual(a['surface_variation'][idx], 0.0)
        self.assertGreater(a['geometry_confidence'][idx], 0.8)
        np.testing.assert_equal(a['plane_distance_m'][0], a['plane_distance_m'][-1])
        original_ids = np.random.default_rng(91).permutation(len(xyz))
        b = geometry_features(xyz[original_ids], distance_threshold=0.015)
        for name, values in a.items():
            np.testing.assert_equal(b[name], values[original_ids])

    def test_sparse_collinear_duplicates_and_empty(self):
        xyz = np.array([[0, 0, 0], [0.01, 0.01, 0.01], [0.1, 0.1, 0.1],
                        [1, 0, 0], [1, 0, 0], [1, 0, 0], [-1, 0, 0]])
        evidence = geometry_features(xyz)
        for key in ('fit_valid', 'ground_flag', 'has_region', 'height_valid',
                    'geometry_confidence', 'region_size'):
            self.assertFalse(evidence[key].any(), key)
        for key in ('normal', 'slope_deg', 'surface_variation', 'inlier_fraction',
                    'plane_distance_m', 'height_residual_m'):
            self.assertTrue(np.isnan(evidence[key]).all(), key)
        self.assertEqual(evidence['point_count'][-1], 1)
        empty = geometry_features(np.empty((0, 3)))
        for key, values in evidence.items():
            self.assertEqual(empty[key].shape, (0, *values.shape[1:]))

    def test_neighbor_reference_corrects_for_incline_and_excludes_query_tile(self):
        anchors = [patch(x, y, 0.2, slope=0.05)
                   for x, y in ((-1.6, 0.25), (0.25, -1.6), (2.25, 0.25))]
        raised = patch(0.25, 0.25, 1.2, slope=0.05)
        ev = geometry_features(np.vstack([*anchors, raised]))
        self.assertTrue(ev['ground_flag'][-len(raised):].all())
        self.assertTrue(ev['height_valid'][-len(raised):].all())
        np.testing.assert_allclose(ev['height_residual_m'][-len(raised):], 1.0, atol=1e-6)
        isolated = geometry_features(np.vstack([*anchors[:2], raised]))
        self.assertFalse(isolated['height_valid'][-len(raised):].any())

    def test_region_support_counts_distinct_radius_two_voxels(self):
        xyz = np.vstack((patch(-0.5, -0.5, 0.1), patch(0.5, 0.5, 0.1),
                         patch(2.0, 2.0, 0.1)))
        ev = geometry_features(xyz)
        np.testing.assert_array_equal(ev['region_size'], np.repeat([2, 2, 1], 9))
        self.assertTrue(ev['has_region'].all())

    def test_rejects_invalid_parameters_and_nonfinite_points(self):
        xyz = patch(0, 0, 0)
        for args in ({'iterations': 0}, {'distance_threshold': np.nan}, {'voxel_size': 0},
                     {'angle_threshold': 91}):
            with self.assertRaises(ValueError):
                geometry_features(xyz, **args)
        with self.assertRaises(ValueError):
            geometry_features([[np.nan, 0, 0]])


if __name__ == '__main__':
    unittest.main()
