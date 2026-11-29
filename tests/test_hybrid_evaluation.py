"""Verify validation threshold sweeps agree with deployed inclusive decisions."""
import unittest

import numpy as np

from src.hybrid.evaluation import THRESHOLDS, sweep_counts
from src.hybrid.experiment import grid_cutoffs
from src.hybrid.fusion import decisions
from src.ml.metrics import BinaryMetrics


class EvaluationTests(unittest.TestCase):
    def test_grid_matches_direct_decisions_even_at_rounding_boundary(self):
        cuts = grid_cutoffs(THRESHOLDS, np.float32)
        scores = np.concatenate([np.nextafter(cuts, -np.inf), cuts,
                                 np.nextafter(cuts, np.inf)])
        target = np.resize(np.array([0, -1, 1]), scores.size)
        counts = sweep_counts(scores, target, cuts)
        for threshold, count in zip(THRESHOLDS, counts):
            direct = BinaryMetrics()
            direct.update(decisions(scores, threshold), target)
            np.testing.assert_array_equal(count, direct.counts.ravel())

    def test_cohort_hash_is_path_independent_and_detects_return_substitution(self):
        from src.hybrid.evaluation import cohort_digest
        row = dict(segment='A', timestamp=1, laser=1, return_index=2, sha256='x',
                   split='val', valid_points=7, path='before/scan.npz')
        self.assertEqual(cohort_digest([row]), cohort_digest([dict(row, path='after/scan.npz')]))
        for change in ({'return_index': 1}, {'sha256': 'y'}, {'split': 'test'}, {'valid_points': 8}):
            self.assertNotEqual(cohort_digest([row]), cohort_digest([dict(row, **change)]))
