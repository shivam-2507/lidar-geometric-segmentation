"""Small, deterministic equivalence checks for C16-100 runtime optimizations."""
import json
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from hybrid.c16_100_context import predict_candidate_reuse
from hybrid.c16_100_diagnostics import predict_candidate_pair
from hybrid.c16_100_geometry import unique_grid_rows
from hybrid.paired_return import read_spec
from learned.config import ModelConfig


SPECS = Path(__file__).resolve().parents[1] / 'experiments/rtx5090/configs/hybrid/c16-100'


class PackedRowTests(unittest.TestCase):
    def assert_matches_numpy(self, rows, axis, options):
        # Preserve the exact first-occurrence indices, lexicographic order, inverse
        # ordering, counts, shape, and dtype required by the RANSAC pipeline.
        original = rows.copy()
        expected = np.unique(rows, axis=axis, **options)
        actual = unique_grid_rows(rows, axis=axis, **options)
        if isinstance(expected, tuple):
            self.assertIsInstance(actual, tuple)
            self.assertEqual(len(actual), len(expected))
            arrays = zip(actual, expected)
        else:
            arrays = [(actual, expected)]
        for result, reference in arrays:
            np.testing.assert_array_equal(result, reference, strict=True)
        np.testing.assert_array_equal(rows, original)

    def test_single_column_and_constant_rows_with_all_output_options(self):
        cases = [
            np.array([[0], [-3], [4], [-3], [-2]], np.int64),
            np.array([[5, -1], [5, -1], [5, -1]], np.int8),
        ]
        options = ('return_index', 'return_inverse', 'return_counts')
        for rows in cases:
            for flags in product((False, True), repeat=len(options)):
                with self.subTest(shape=rows.shape, flags=flags):
                    self.assert_matches_numpy(rows, 0, dict(zip(options, flags)))

    def test_empty_unsupported_and_overflow_use_numpy_fallback(self):
        limits = np.iinfo(np.int64)
        cases = [(np.empty((0, 3), np.int32), 0), (np.empty((3, 0), np.int32), 0),
                 (np.array([3, -2, 3], np.int64), 0), (np.array([[.5, .25], [.5, .25]]), 0),
                 (np.array([[2], [3], [2]], np.uint16), 0),
                 (np.array([[0, 3], [1, 2]], np.int32), None),
                 (np.array([[limits.min], [limits.max], [limits.min]], np.int64), 0),
                 (np.array([[0, 0], [2**32, 2**31], [0, 0]], np.int64), 0)]
        options = dict(return_index=True, return_inverse=True, return_counts=True)
        for rows, axis in cases:
            with self.subTest(shape=rows.shape, dtype=rows.dtype, axis=axis):
                self.assert_matches_numpy(rows, axis, options)
                with patch('numpy.unique', wraps=np.unique) as spy:
                    unique_grid_rows(rows, axis=axis, **options)
                self.assertIs(spy.call_args.args[0], rows)
                self.assertEqual(spy.call_args.kwargs['axis'], axis)


class SynchronousRunner:
    """Include global occupancy and XYZ so stale pixels alter the result."""
    def __init__(self):
        self.config = ModelConfig(4, 8, xyz_scale=2.)
        self.input_buffer = np.full((4, 4, 8), 71., dtype=np.float32)
        self.calls = 0

    def infer(self):
        self.calls += 1
        x, y, z, valid = self.input_buffer
        return (x - .5 * y + z + .25 * np.sum(x + valid))[None, None]


def sample(ret, pixels, points, timestamp):
    return dict(segment='scan', timestamp=timestamp, laser=1, return_index=ret,
                motion_compensated=True, shape=np.array([4, 8]),
                pixel_indices=np.asarray(pixels, dtype=np.int32).reshape(-1, 2),
                points=np.asarray(points, dtype=np.float32).reshape(-1, 3))


class ContextReuseTests(unittest.TestCase):
    def test_reference_agrees_for_shared_pixel_new_pixel_empty_and_next_frame(self):
        pairs = [
            (sample(1, [[0, 1], [3, 2]], [[1, 1, 2], [2, 3, 4]], 10),
             sample(2, [[0, 1], [1, 4]], [[30, 0, 1], [2, -3, 0]], 10)),
            (sample(1, [[1, 1]], [[-2, 3, 6]], 11), sample(2, [], [], 11)),
            (sample(1, [], [], 12), sample(2, [[2, 0]], [[4, 2, 0]], 12)),
        ]
        for method in ('tile_suppression', 'context_calibrated'):
            spec = json.loads((SPECS / (method + '.json')).read_text())
            native, optimized = SynchronousRunner(), SynchronousRunner()
            for first, second in pairs:
                with self.subTest(method=method, timestamp=first['timestamp']):
                    before = [s['points'].copy() for s in (first, second)]
                    ref = predict_candidate_pair(native, first, second, spec)
                    result = predict_candidate_reuse(optimized, first, second, spec)
                    for a, b in zip(result, ref):
                        np.testing.assert_array_equal(a, b, strict=True)
                    for s, xyz in zip((first, second), before):
                        np.testing.assert_array_equal(s['points'], xyz)
                    np.testing.assert_array_equal(native.input_buffer, optimized.input_buffer)
            self.assertEqual(native.calls, 2 * len(pairs))
            self.assertEqual(optimized.calls, native.calls)

    def test_historical_spec_loader_rejects_tile_method(self):
        path = SPECS / 'tile_suppression.json'
        spec = json.loads(path.read_text())
        with patch('hybrid.paired_return.digest', return_value=spec['checkpoint_sha256']):
            with self.assertRaises(ValueError):
                read_spec(path, 'checkpoint')
            path = SPECS / 'context_calibrated.json'
            self.assertEqual(read_spec(path, 'checkpoint')['method'], 'context_calibrated')
