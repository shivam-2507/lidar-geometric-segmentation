import unittest
from unittest.mock import patch

import numpy as np

from src.hybrid.paired_return import close_echo_logits, context_logits, predict_pair
from src.ml.config import ModelConfig


class OccupancyRunner:
    """A local readout exposing XYZ and total occupied context for a tiny grid."""
    def __init__(self):
        self.config = ModelConfig(4, 5, xyz_scale=1.0)
        self.input_buffer = np.empty((4, 4, 5), np.float32)

    def infer(self):
        return (self.input_buffer[0] + self.input_buffer[3].sum())[None, None]


def scan(ret, columns, xs):
    n = len(xs)
    return dict(segment='abc', timestamp=1, laser=1, motion_compensated=True,
                shape=np.array([4, 5]), return_index=ret,
                pixel_indices=np.column_stack((np.zeros(n, int), columns)).astype(int),
                points=np.column_stack((xs, np.zeros(n), np.zeros(n))).astype(np.float32))


class PairedReturnTests(unittest.TestCase):
    def setUp(self):
        self.runner = OccupancyRunner()
        self.first = scan(1, [0, 1, 3], [3, 6, 10])
        self.second = scan(2, [0, 2, 3], [4, 8, 17])

    def test_second_owns_duplicate_pixels_and_output_order(self):
        spec = dict(second_input='context', weights=[0, 0], geometry={})
        with patch('src.hybrid.paired_return.geometry_features', side_effect=AssertionError):
            a, b = predict_pair(self.runner, self.first, self.second, spec)
        np.testing.assert_array_equal(a, [6, 9, 13])
        np.testing.assert_array_equal(b, [8, 12, 21])
        np.testing.assert_array_equal(self.runner.input_buffer[0, 0], [4, 6, 8, 17, 0])

    def test_close_control_requires_same_beam_and_inclusive_one_meter_gate(self):
        a = np.array([3., 4., 5.])
        b = np.array([8., 7., 9.])
        np.testing.assert_array_equal(close_echo_logits(self.first, self.second, a, b), [3, 7, 9])
        np.testing.assert_array_equal(b, [8, 7, 9])

    def test_pair_identity_and_invalid_layout(self):
        for change in (dict(timestamp=2), dict(segment='other'), dict(return_index=1),
                       dict(shape=[5, 4]), dict(pixel_indices=np.array([[0, 3], [0, 2], [0, 1]]))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                context_logits(self.runner, self.first, {**self.second, **change})

    def test_empty_echo_does_not_create_output_points(self):
        empty = scan(2, [], [])
        self.assertEqual(context_logits(self.runner, self.first, empty).shape, (0,))

    def test_checkpoint_feature_contract(self):
        for empty in ([], ()):
            config = ModelConfig.from_dict(dict(height=4, width=5, extra_features=empty, z_scale=None))
            self.assertEqual(config, self.runner.config.__class__(4, 5))
        for incompatible in (dict(extra_features=['range']), dict(z_scale=5.0)):
            with self.assertRaises(ValueError):
                ModelConfig.from_dict(dict(height=4, width=5, **incompatible))
