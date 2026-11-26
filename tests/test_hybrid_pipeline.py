"""Integration contracts for the public hybrid predictor and offline evidence joins."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.hybrid.cache import read_record
from src.hybrid.cohort import check_archive, read_cohort
from src.hybrid.predict import IDENTITY, digest, load_inputs, predict
from src.ml.config import ModelConfig
from src.ml.preprocessing import point_predictions


class FixedRunner:
    def __init__(self):
        self.config = ModelConfig(4, 4)
        self.input_buffer = np.empty((4, 4, 4), np.float32)
        self.dense = (np.arange(16, dtype=np.float32) - 5).reshape(1, 1, 4, 4)

    def infer(self):
        return self.dense


def scan():
    return {
        'points': np.array([[0.02, 0.02, 0.1], [0.25, 0.2, 0.1], [0.04, 0.4, 0.1]], np.float32),
        'pixel_indices': np.array([[0, 3], [1, 1], [3, 1]], np.int32),
        'shape': np.array([4, 4]),
        'segment': np.array('test-segment'),
        'timestamp': np.int64(123),
        'laser': np.int64(1),
        'return_index': np.int64(2),
        'motion_compensated': np.bool_(True),
    }


class PredictorContract(unittest.TestCase):
    def test_disabled_skips_geometry_and_exactly_preserves_ml(self):
        runner, sample = FixedRunner(), scan()
        existing = point_predictions(runner.dense, sample, runner.config)
        with patch('src.hybrid.predict.geometry_features', side_effect=AssertionError):
            for kwargs in ({}, {'method': 'rule', 'weight': 0}):
                result = predict(runner, sample, **kwargs)
                self.assertFalse(result['geometry_executed'])
                self.assertTrue(result['decision_valid'].all())
                self.assertEqual(tuple(result[k] for k in IDENTITY), ('test-segment', 123, 1, 2))
                np.testing.assert_array_equal(result['pixel_indices'], sample['pixel_indices'])
                np.testing.assert_array_equal(result['road_logit'], [-2, 0, 8])
                np.testing.assert_array_equal(result['road_prediction'], existing)
                np.testing.assert_array_equal(result['fused_logit'], result['road_logit'])
        r, c = sample['pixel_indices'].T
        np.testing.assert_allclose(runner.input_buffer[:3, r, c].T, sample['points'] / runner.config.xyz_scale)
        self.assertEqual(runner.input_buffer[3].sum(), len(r))

    def test_rule_uses_same_xyz_and_accepts_label_free_archives(self):
        runner, sample = FixedRunner(), scan()
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / 'return.npz'
            np.savez(archive, **sample, semantic_labels=np.array([18, 19, 0]))
            first = load_inputs(archive)
            self.assertNotIn('semantic_labels', first)
            np.savez(archive, **sample)
            second = load_inputs(archive)
        a = predict(runner, first, method='binary')
        b = predict(runner, second, method='binary')
        self.assertTrue(a['geometry_executed'])
        self.assertTrue(a['geometric_evidence_valid'].all())
        np.testing.assert_allclose(a['fused_logit'], a['road_logit'] + 1.0)
        np.testing.assert_array_equal(b['fused_logit'], a['fused_logit'])

    def test_rejects_wrong_calibration_identity_and_non_row_major_pixels(self):
        runner = FixedRunner()
        for field, value in [('laser', 2), ('return_index', 3), ('motion_compensated', False)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                predict(runner, {**scan(), field: value})
        for dtype in (np.int32, np.uint32):
            sample = scan()
            sample['pixel_indices'] = sample['pixel_indices'][::-1].astype(dtype)
            with self.subTest(dtype=dtype), self.assertRaises(ValueError):
                predict(runner, sample)

    def test_invalid_dense_layout_and_nonfinite_valid_logits(self):
        runner = FixedRunner()
        runner.dense = runner.dense.reshape((1, 4, 4))
        with self.assertRaises(ValueError):
            predict(runner, scan())
        runner = FixedRunner()
        runner.dense[0, 0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            predict(runner, scan())


class ExperimentContract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.checkpoint = self.dir / 'model.bin'
        self.checkpoint.write_bytes(b'known model')
        self.manifest = self.dir / 'manifest.json'
        self.ledger = self.dir / 'ledger.json'
        self.rows = [dict(path=f'{group}.npz', segment=group, split=split,
                          timestamp=123, laser=1, return_index=2)
                     for group, split in [('fit', 'train'), ('development', 'val'), ('final', 'test')]]
        self.manifest.write_text(json.dumps(self.rows))
        self.roles = dict(manifest_sha256=digest(self.manifest), checkpoint_sha256=digest(self.checkpoint),
                          base_training_segments=['base-train'], base_selection_segments=['base-val'],
                          fit=['fit'], val=['development'], test=['final'])

    def read(self, **changes):
        self.ledger.write_text(json.dumps({**self.roles, **changes}))
        return read_cohort(self.manifest, self.checkpoint, self.ledger)

    def test_segment_roles_verified_before_accessing_payloads(self):
        _, groups = self.read()
        self.assertEqual([r['segment'] for r in groups['test']], ['final'])
        for overrides in [dict(base_training_segments=['fit']), dict(base_selection_segments=['fit']),
                          dict(base_selection_segments=['final']), dict(test=['development']),
                          dict(val=[]), dict(val=['unknown']), dict(fit=['development'], val=['fit']),
                          dict(manifest_sha256='stale'), dict(checkpoint_sha256='stale')]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.read(**overrides)

    def test_reject_duplicate_scan_with_distinct_paths(self):
        self.rows.append({**self.rows[0], 'path': 'renamed.npz'})
        self.manifest.write_text(json.dumps(self.rows))
        with self.assertRaises(ValueError):
            self.read(manifest_sha256=digest(self.manifest))

    def test_sidecar_identity_digest_and_order_verified_at_read(self):
        sample = scan()
        ids = {k: np.asarray(sample[k]).item() for k in IDENTITY}
        src = self.dir / 'source.npz'
        labels = np.array([0, 18, 4], np.int32)
        np.savez(src, **sample, semantic_labels=labels)
        row = dict(**ids, sha256=digest(src), path=str(src), valid_points=3)
        file = self.dir / (row['sha256'] + '.npz')
        meta = dict(**ids, archive_sha256=row['sha256'], pixel_indices=sample['pixel_indices'],
                    road_logit=np.array([-1, 0, 1], np.float32), fit_valid=np.ones(3, bool))
        np.savez(file, **meta)
        logits, geom, truth = read_record(self.dir, row)
        np.testing.assert_array_equal(logits, meta['road_logit'])
        np.testing.assert_array_equal(geom['fit_valid'], meta['fit_valid'])
        np.testing.assert_array_equal(truth, labels)
        with self.assertRaises(ValueError):
            check_archive({**row, 'return_index': 1}, sample)
        for change in (dict(return_index=1), dict(archive_sha256='other'),
                       dict(pixel_indices=sample['pixel_indices'][::-1]), dict(road_logit=np.ones(2))):
            np.savez(file, **{**meta, **change})
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                read_record(self.dir, row)
        np.savez(file, **meta)
        np.savez(src, **sample, semantic_labels=labels[::-1])
        with self.assertRaises(ValueError):
            read_record(self.dir, row)


if __name__ == '__main__':
    unittest.main()
