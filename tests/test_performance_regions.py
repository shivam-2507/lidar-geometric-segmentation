"""Regression checks against the original public voxel root IDs and state."""
import unittest

import numpy as np

from geometric.region_growing import VoxelUF
from geometric.optimized_regions import indexed_regions


class RegionOptimizations(unittest.TestCase):
    def test_optimized_radius_two_exact_roots_and_incremental_calls(self):
        rng = np.random.default_rng(42)
        for _ in range(8):
            points = rng.integers((-18, -15, -4), (19, 16, 5), size=(900, 3))
            groups = {tuple(k.tolist()): {'is_ground': rng.random() > .15} for k in points}
            fast, reference = VoxelUF(), VoxelUF()
            assert fast.group_voxels(groups) == reference.group_voxels_reference(groups)
            assert fast.parent == reference.parent
            update = {(0, 0, 0): {'is_ground': True}, (0, 0, 1): {'is_ground': True}}
            assert fast.group_voxels(update) == reference.group_voxels_reference(update)


    def test_radius_two_diagonals_gaps_boundaries_and_sparse_extremes(self):
        cells = [(2, 2, 2), (0, 0, 0), (-2, -2, -2), (5, 2, 2), (5, 2, 5)]
        groups = {k: {'is_ground': True} for k in cells}
        assert indexed_regions(cells) == VoxelUF().group_voxels_reference(groups)
        assert indexed_regions([]) == {}
        assert indexed_regions([(2**60, 0, 0), (-2**60, 0, 0)]) is None
        assert indexed_regions([(1.5, 2., 3.)]) is None


class ReplayCohort(unittest.TestCase):
    def test_relocated_replay_keeps_complete_input_population(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from hybrid.performance import validation_rows

        cohort = Path('experiments/rtx5090/configs/hybrid/retrained-evaluation-cohort.json')
        ledger = Path('experiments/rtx5090/configs/hybrid/release-archives.json')
        self.assertEqual(len(validation_rows(cohort, 'other', ledger)), 96)
        with self.assertRaises(ValueError):
            validation_rows(cohort, 'other')
        with TemporaryDirectory() as tmp:
            rows = json.loads(cohort.read_text())
            rows[0]['sha256'] = 'changed'
            path = Path(tmp) / 'manifest.json'
            path.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                validation_rows(path, 'other', ledger)


class ReplayWindows(unittest.TestCase):
    def test_first_and_last_windows_use_completion_time(self):
        from hybrid.performance import window_summary

        result = window_summary([10, 20, 50, 90, 100], [1, 30, 60, 90, 120], 120)
        self.assertEqual(result['first']['frames'], 2)
        self.assertEqual(result['first']['archive_to_masks']['p50_ms'], 15)
        self.assertEqual(result['last']['frames'], 1)
        self.assertEqual(result['last']['archive_to_masks']['p95_ms'], 100)
        empty = window_summary([40], [40], 40)
        self.assertIsNone(empty['first']['archive_to_masks'])
