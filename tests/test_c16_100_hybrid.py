"""Point-aligned regression cases for the C16-100 frozen comparison."""
import unittest

import numpy as np

from hybrid.c16_100_frozen import MethodMetrics, frozen_predictions, transfer_specs, historical_operating_points
from hybrid.fusion import decisions, rule_evidence
from hybrid.geometry import geometry_features
from hybrid.paired_return import context_logits, predict_pair
from hybrid.predict import point_logits, predict
from learned.config import ModelConfig
from learned.targets import build_road_targets


class GridRunner:
    """Expose order, coordinates and context via a deterministic dense readout."""

    def __init__(self):
        self.config = ModelConfig(4, 8, xyz_scale=1.0)
        self.input_buffer = np.empty((4, 4, 8), dtype=np.float32)

    def infer(self):
        x, _, z, valid = self.input_buffer
        return (x - z + .5 * (valid.mean() - .3))[None, None]


def scans():
    # A small tilted plane, then a shared beam with a very different R2 hit.
    y, x = np.mgrid[:3, :3]
    xyz = np.column_stack((x.ravel() * .1, y.ravel() * .1, x.ravel() * .02))
    keys = dict(shape=np.array([4, 8]), segment='case', timestamp=1, laser=1, motion_compensated=True)
    first = dict(**keys, return_index=1, points=xyz.astype(np.float32),
                 pixel_indices=np.column_stack(np.unravel_index(np.arange(9), (4, 8))))
    second = dict(**keys, return_index=2, points=np.array([[1, 2, 3], [-.25, 0, 0]], np.float32),
                  pixel_indices=np.array([[0, 1], [3, 2]]))
    return first, second


class FrozenHybridTests(unittest.TestCase):
    def test_relocated_source_does_not_claim_frozen_replay(self):
        with self.assertRaisesRegex(ValueError, 'Historical inference source changed'):
            transfer_specs()

    def test_replay_agrees_with_original_public_entry_points(self):
        methods, params = historical_operating_points()
        first, second = scans()
        runner = GridRunner()
        context = context_logits(runner, first, second)
        self.assertEqual(context.shape, (len(second['points']),))
        r, c = second['pixel_indices'].T
        np.testing.assert_array_equal(runner.input_buffer[:3, r, c].T, second['points'])
        for ret, sample in enumerate((first, second), 1):
            ml = point_logits(runner, sample)
            geo = geometry_features(sample['points'], **params)
            q = rule_evidence(geo)
            np.testing.assert_array_equal(q[~geo['fit_valid']], 0)
            mask = frozen_predictions(methods, ret, ml, context if ret == 2 else ml, q)
            for name in ('ml', 'original', 'independent', 'paired'):
                spec = methods[name]
                if name == 'original':
                    public = predict(runner, sample, 'rule', spec['thresholds'][ret-1],
                                     spec['weights'][ret-1], geometry_params=params)['road_prediction']
                else:
                    paired = predict_pair(runner, first, second, dict(spec, geometry=params))
                    public = decisions(paired[ret-1], spec['thresholds'][ret-1])
                np.testing.assert_array_equal(mask[name], public)

    def test_turnover_confusion_counts_and_ignored_supervision(self):
        # Each of the four transitions once, two unchanged predictions, two ignored flips.
        labels = np.array([18, 22, 17, 19, 18, 22, 0, 20])
        base = np.array([0, 0, 1, 1, 1, 0, 1, 0], dtype=np.uint8)
        pred = np.array([1, 1, 0, 0, 1, 0, 0, 1], dtype=np.uint8)
        target, _ = build_road_targets(labels)
        agg = MethodMetrics()
        bins = np.arange(8) % 4
        for half, (segment, ret) in enumerate([('A', 1), ('B', 2)]):
            subset = slice(half * 4, (half + 1) * 4)
            agg.update(pred[subset], base[subset], target[subset], segment, ret, bins[subset])
        report = agg.report()
        pooled = report['metrics']
        self.assertEqual([pooled[k] for k in ('tp', 'fp', 'fn', 'tn')], [2, 1, 1, 2])
        self.assertEqual(list(pooled['changes_vs_ml'].values()), [1, 1, 1, 1])
        self.assertAlmostEqual(pooled['f1'], 2/3)
        self.assertAlmostEqual(pooled['false_positive_rate'], 1/3)
        for group in ('by_distance', 'by_segment', 'by_return'):
            for key in ('tp', 'fp', 'fn', 'tn'):
                self.assertEqual(sum(s[key] for s in report[group].values()), pooled[key])

    def test_frozen_operating_points_and_inclusive_zero_logit(self):
        methods, _ = historical_operating_points()
        score = np.array([0., -1e-10, -1e4, 1e4], dtype=np.float32)
        result = frozen_predictions(methods, 2, score, -score, np.zeros_like(score))
        np.testing.assert_array_equal(result['ml'], [1, 0, 0, 1])
        np.testing.assert_array_equal(result['original'], [1, 0, 0, 1])
        np.testing.assert_array_equal(result['independent'], [1, 1, 0, 1])
        np.testing.assert_array_equal(result['paired'], [0, 0, 1, 0])


class TileCandidateTests(unittest.TestCase):
    def test_same_beam_distinct_xyz_and_no_support_fallback(self):
        from hybrid.c16_100_diagnostics import TILE_CONFIG, candidate_scores, tile_penalties
        # Three fully supported neighbors of tile (0, 0); the target tile never
        # contributes its own elevation. R2 queries use their actual positions.
        neighbors = np.repeat(np.array([[-1., 0., 0.], [2., 0., 0.], [0., 2., 0.]], np.float32), 3, axis=0)
        xyz1 = np.concatenate((neighbors, np.array([[.1, .1, 0.]], np.float32)))
        xyz2 = np.array([[.1, .1, .45], [.1, .1, 1.], [50., 50., 1.], [128., 1., 1.]], np.float32)
        first, second = tile_penalties(xyz1, xyz2, TILE_CONFIG)
        self.assertEqual(first[-1], 0.)
        np.testing.assert_allclose(second, [.5, 1., 0., 0.], atol=1e-6)
        # The queried second echo cannot provide its own support surface.
        empty = np.empty((0, 3), np.float32)
        a, b = tile_penalties(empty, xyz2, TILE_CONFIG)
        self.assertEqual(a.shape, (0,))
        np.testing.assert_array_equal(b, np.zeros(4))
        z = (np.arange(len(xyz1), dtype=np.float32), np.array([10000., -10000., 0., 1.], np.float32))
        spec = dict(method='tile_suppression', tile=TILE_CONFIG)
        scores = candidate_scores(dict(points=xyz1), dict(points=xyz2), z, spec)
        np.testing.assert_array_equal(scores[1], z[1] - second)
        self.assertTrue(np.all(np.isfinite(scores[0])))

    def test_tile_query_order_and_invalid_xyz(self):
        from hybrid.c16_100_diagnostics import TILE_CONFIG, tile_penalties
        p = np.array([[0., 0., 0.], [3., 1., .1], [1., 3., .2]], dtype=np.float32)
        p = np.repeat(p, 3, axis=0)
        q = np.array([[2.5, 2.5, 0.], [3., 3., 1.], [0., -130., 2.]], np.float32)
        _, result = tile_penalties(p, q, TILE_CONFIG)
        _, reversed_result = tile_penalties(p[::-1], q[::-1], TILE_CONFIG)
        np.testing.assert_array_equal(result, reversed_result[::-1])
        self.assertGreater(result[1], 0.)
        with self.assertRaises(ValueError):
            tile_penalties(p, np.array([[0., np.nan, 0.]]), TILE_CONFIG)


@unittest.skip('Exact historical integration replay uses the b24218c checkout; see experiments/README.md')
class HistoricalReplayTests(unittest.TestCase):
    def test_local_archive_reproduces_published_eight_segment_counts(self):
        """Regression integration check when the historical checkpoint and scans are installed."""
        from pathlib import Path
        import torch
        from learned.legacy.compare_100 import ARCHIVES, BASELINE, BASELINE_SHA, DATA, cohort_rows, read
        from learned.metrics import BinaryMetrics
        from hybrid.paired_study import load_row
        from hybrid.predict import TorchRunner, digest

        manifest = DATA / 'prepared/manifest.json'
        if not (BASELINE.is_file() and manifest.is_file()):
            self.skipTest('Historical checkpoint and prepared validation cohort required')
        ref = read(Path('experiments/rtx5090/history/docs/project/release/paired-validation.json'))
        self.assertEqual(digest(BASELINE), BASELINE_SHA)
        self.assertEqual(ref['checkpoint_sha256'], BASELINE_SHA)
        rows = cohort_rows(manifest, 'benchmark', sorted({r[0] for r in read(ARCHIVES)['val']}))
        self.assertEqual([r['sha256'] for r in rows], ref['archive_sha256'])
        methods, geometry = transfer_specs()
        metrics = {k: BinaryMetrics() for k in methods}
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        runner = TorchRunner(BASELINE, 'cpu')
        try:
            for offset in range(0, len(rows), 2):
                pair = [load_row(row) for row in rows[offset:offset + 2]]
                first, second = (sample for sample, _ in pair)
                for ret, (sample, labels) in enumerate(pair, 1):
                    base = point_logits(runner, sample)
                    context = context_logits(runner, first, second) if ret == 2 else base
                    q = rule_evidence(geometry_features(sample['points'], **geometry))
                    target, _ = build_road_targets(labels)
                    for name, pred in frozen_predictions(methods, ret, base, context, q).items():
                        metrics[name].update(pred, target)
        finally:
            runner.close()
        names = dict(ml='neural', original='frozen_rule', independent='tuned_rule', paired='selected')
        for name, public in names.items():
            self.assertEqual(metrics[name].compute(), ref['methods'][public], name)

    def test_live_pair_matches_cached_c16_100_validation_decisions(self):
        from pathlib import Path
        import torch
        from hybrid.c16_100_diagnostics import candidate_predictions, predict_candidate_pair
        from hybrid.paired_study import load_row
        from hybrid.predict import TorchRunner, digest
        from hybrid.c16_100_frozen import cohort
        from learned.legacy.compare_100 import CANDIDATE, read

        cache = Path('runs/c16-100-hybrid/frozen')
        diagnostics = cache.parent / 'diagnostics'
        if not ((cache / 'index.json').is_file() and (diagnostics / 'candidates.json').is_file()):
            self.skipTest('Frozen C16-100 validation replay and candidates required')
        _, rows, _ = cohort('validation')
        pair = [load_row(row)[0] for row in rows[:2]]
        cached = []
        for row, src, sample in zip(read(cache / 'index.json')[:2], rows, pair):
            self.assertEqual(row['sha256'], src['sha256'])
            path = cache / row['file']
            self.assertEqual(digest(path), row['cache_sha256'])
            with np.load(path, allow_pickle=False) as f:
                cached.append({k: f[k] for k in f.files})
            for k in ('points', 'pixel_indices'):
                np.testing.assert_array_equal(cached[-1][k], sample[k])
        methods, geometry = transfer_specs()
        specs = read(diagnostics / 'candidates.json')['candidate_configurations']
        offline = candidate_predictions(cached, specs)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        runner = TorchRunner(CANDIDATE, 'cpu')
        try:
            for name, spec in methods.items():
                scores = predict_pair(runner, *pair, dict(spec, geometry=geometry))
                for ret, (z, threshold) in enumerate(zip(scores, spec['thresholds'])):
                    np.testing.assert_array_equal(decisions(z, threshold), cached[ret][name])
            for name, spec in specs.items():
                scores = predict_candidate_pair(runner, *pair, spec)
                for ret, (z, threshold) in enumerate(zip(scores, spec['thresholds'])):
                    np.testing.assert_array_equal(decisions(z, threshold), offline[ret][name])
        finally:
            runner.close()
