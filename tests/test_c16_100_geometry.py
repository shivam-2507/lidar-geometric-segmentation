"""The packed-address optimization preserves historical grouping and all RNG inputs."""
import unittest

import numpy as np

from src.hybrid import c16_100_geometry, geometry


class ExactIndexTests(unittest.TestCase):
    def test_numpy_row_order_first_inverse_and_counts(self):
        edge = np.iinfo(np.int64)
        for grid in (np.array([[1, -1], [-1, 2], [1, -1]], np.int8),
                     np.array([[0, 0, -2], [0, 2, 0], [-2, 0, 0], [0, 2, 0]]),
                     np.array([[edge.min, 0], [edge.max, 8], [edge.min, 0]], np.int64),
                     np.empty((0, 3), np.int64)):
            for option in ('return_index', 'return_counts', 'return_inverse'):
                opts = {option: True, 'axis': 0}
                expected = np.unique(grid, **opts)
                actual = c16_100_geometry.unique_grid_rows(grid, **opts)
                for observed, wanted in zip(actual, expected):
                    np.testing.assert_array_equal(observed, wanted)

    def test_repeated_degenerate_points_and_sparse_empty_returns(self):
        partial = np.array([[0, 0, 0], [0, 0, 0], [0, 0.1, 0], [0.1, 0, 0], [-1, 2, 1]])
        for points in (partial, partial[::-1], np.empty((0, 3))):
            expected = geometry.geometry_features(points, seed=42, iterations=32)
            observed = c16_100_geometry.geometry_features(points, seed=42, iterations=32)
            self.assertEqual(set(expected), set(observed))
            for field in expected:
                np.testing.assert_array_equal(observed[field], expected[field])


if __name__ == '__main__':
    unittest.main()
