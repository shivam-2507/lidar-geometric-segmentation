"""Replay three historical fusion rules on a pinned C16-100 cohort of paired scans."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from learned.legacy.compare_100 import CANDIDATE, DATA, HISTORICAL, RUN, cohort_rows, read
from learned.config import ModelConfig
from learned.metrics import BinaryMetrics
from learned.targets import build_road_targets
from .evaluation import DISTANCE_BINS
from .fusion import decisions, rule_evidence
from .geometry import geometry_features
from .paired_return import context_logits, validate_pair
from .paired_study import load_row, write_json
from .predict import TorchRunner, digest, point_logits


RULE_DIR = Path('experiments/rtx5090/configs/hybrid')
PINS = {
    'original': ('road-c16-rule.json', '8fbc96c4385c941e199533eca61b470331559434ab1542b57540a5321968f244'),
    'independent': ('independent-c16.json', '834c0463a8a6691c56c6a55086ff2bee9ad710993c85da8e7cd42a9a9572635b'),
    'paired': ('paired-c16.json', 'fdf6997feb94cdfbe719cf6c017f8d25e26fe1da15c3809b5ff41e4a16a8ec87'),
}
CHANGES = ('roads_recovered', 'false_roads_added', 'false_roads_removed', 'roads_lost')


class Counts:
    def __init__(self):
        self.matrix = BinaryMetrics()
        self.transitions = np.zeros(4, dtype=np.int64)

    def update(self, pred, base, target):
        self.matrix.update(pred, target)
        added, removed = pred > base, pred < base
        self.transitions += [np.count_nonzero(change & (target == truth))
                             for change, truth in ((added, 1), (added, 0), (removed, 0), (removed, 1))]

    def report(self):
        result = self.matrix.compute()
        tp, fp, fn, tn = (result[k] for k in ('tp', 'fp', 'fn', 'tn'))
        result.update(f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                      false_positive_rate=fp / (fp + tn) if fp + tn else None,
                      changes_vs_ml=dict(zip(CHANGES, self.transitions.tolist())))
        return result


class MethodMetrics:
    """Accumulate pooled and sliced confusion counts on exactly the same labeled points."""

    def __init__(self):
        self.total = Counts()
        self.groups = {k: defaultdict(Counts) for k in ('by_segment', 'by_return', 'by_distance')}

    def update(self, pred, base_pred, target, segment, ret, distance_bin):
        self.total.update(pred, base_pred, target)
        for key, value in [('by_segment', segment), ('by_return', str(ret))]:
            self.groups[key][value].update(pred, base_pred, target)
        for i, band in enumerate(DISTANCE_BINS):
            mask = distance_bin == i
            self.groups['by_distance'][band].update(pred[mask], base_pred[mask], target[mask])

    def report(self):
        return dict(metrics=self.total.report(), **{
            key: {name: counts.report() for name, counts in table.items()}
            for key, table in self.groups.items()})


def _read_pinned_sources():
    sources = {}
    for method, (filename, sha) in PINS.items():
        path = RULE_DIR / filename
        if digest(path) != sha:
            raise ValueError(f'Historical rule changed: {path}')
        sources[method] = read(path)
    return sources


def transfer_specs():
    # Do not silently accept rewritten sources as an exact reproduction.
    original = _read_pinned_sources()['original']
    for filename, sha in original['inference_sources'].items():
        if digest(Path(__file__).parent / filename) != sha:
            raise ValueError(f'Historical inference source changed: {filename}. '
                             'Use the pinned original checkout in experiments/README.md.')
    return historical_operating_points()


def historical_operating_points():
    """Read immutable rule settings for new synthetic evaluations, not a frozen replay."""
    sources = _read_pinned_sources()
    original = sources['original']
    old_rule = original['candidates'][original['selected']]
    geometry = original['geometry']
    op = dict(weights=[old_rule['weight']] * 2, thresholds=[old_rule['threshold']] * 2,
              second_input='independent')
    methods = dict(ml=dict(weights=[0, 0], thresholds=[.5, .5], second_input='independent'), original=op)
    for method in ('independent', 'paired'):
        spec = sources[method]
        if spec['geometry'] != geometry or spec['policy'] != original['policy']:
            raise ValueError('Incompatible historical geometry/policy')
        methods[method] = {k: spec[k] for k in ('second_input', 'weights', 'thresholds')}
    return methods, geometry


def frozen_predictions(methods, ret, ml_logit, context_logit, evidence):
    predictions = {}
    for name, spec in methods.items():
        base = context_logit if ret == 2 and spec['second_input'] == 'context' else ml_logit
        predictions[name] = decisions(base + spec['weights'][ret - 1] * evidence, spec['thresholds'][ret - 1])
    return predictions


def cohort(stage):
    freeze = read(RUN / 'freeze.json')
    if (digest(CANDIDATE) != '533e0f18eeeff700efd1933d2aabc38f59d824d71b44edf0c67cc76f28bffa7d'
            or digest(CANDIDATE) != freeze['candidate_sha256']
            or digest(DATA / 'plan.json') != freeze['plan_sha256']
            or digest(DATA / 'prepared/manifest.json') != freeze['training_manifest_sha256']):
        raise ValueError('C16-100 weights or dataset differ from the training freeze')
    train = {k for k, v in read(DATA / 'plan.json')['segments'].items() if v['split'] == 'train'}
    roles = [train] + [set(freeze[k]) for k in ('val', 'development_test', 'final')]
    if len(train) != 100 or len(set.union(*roles)) != sum(map(len, roles)):
        raise ValueError('Invalid C16-100 cohort or role overlap')
    val = stage == 'validation'
    manifest = (DATA / 'prepared/manifest.json' if val
                else HISTORICAL / '.cache/expanded/manifest.json')
    rows = cohort_rows(manifest, 'benchmark' if val else 'development',
                       freeze['val' if val else 'development_test'])
    return freeze, rows, manifest


def run(out, device, stage):
    freeze, rows, manifest = cohort(stage)
    methods, geometry = transfer_specs()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    runner = TorchRunner(CANDIDATE, device)
    if (runner.config != ModelConfig(64, 2650) or asdict(runner.config) != freeze['model_config']
            or sum(p.numel() for p in runner.model.parameters()) != freeze['parameters']):
        raise ValueError('Checkpoint preprocessing or architecture differs from the C16-100 freeze')

    out.mkdir(parents=True, exist_ok=False)
    (out / 'samples').mkdir()
    index = []
    aggregates = {name: MethodMetrics() for name in methods}
    config = dict(checkpoint=str(CANDIDATE), checkpoint_sha256=digest(CANDIDATE),
                  model_config=asdict(runner.config), geometry=geometry, methods=methods,
                  source_rules={k: dict(file=f, sha256=h) for k, (f, h) in PINS.items()},
                  cohort=stage, torch_version=str(torch.__version__), device=device,
                  manifest=str(manifest), manifest_sha256=digest(manifest),
                  freeze_sha256=digest(RUN / 'freeze.json'),
                  policy=dict(positive=[18, 19], ignored=[0, 20]),
                  archive_identities=[[r[k] for k in ('segment', 'timestamp', 'laser', 'return_index', 'sha256')]
                                      for r in rows])
    write_json(out / 'config.json', config)
    start = perf_counter()
    try:
        for offset in range(0, len(rows), 2):
            pair = rows[offset:offset + 2]
            data = [load_row(r) for r in pair]
            first, second = (s for s, _ in data)
            validate_pair(first, second)
            for row, (sample, semantic) in zip(pair, data):
                ret = row['return_index']
                ml_logit = point_logits(runner, sample)
                context = context_logits(runner, first, second) if ret == 2 else ml_logit
                features = geometry_features(sample['points'], **geometry)
                evidence = rule_evidence(features)
                predictions = frozen_predictions(methods, ret, ml_logit, context, evidence)
                target, _ = build_road_targets(semantic)
                xyz = sample['points']
                bands = np.digitize(np.hypot(xyz[:, 0], xyz[:, 1]), (20, 40, 60))
                for name, pred in predictions.items():
                    aggregates[name].update(pred, predictions['ml'], target, row['segment'], ret, bands)
                file = Path('samples') / f"{row['sha256']}.npz"
                np.savez(out / file, **sample, semantic=semantic, ml_logit=ml_logit,
                         context_logit=context, evidence=evidence, **features, **predictions)
                index.append(dict(file=str(file), **{k: row[k] for k in
                    ('segment', 'timestamp', 'laser', 'return_index', 'sha256')},
                    cache_sha256=digest(out / file)))
            if (offset + 2) % 32 == 0:
                print(f'{offset + 2}/{len(rows)} returns', flush=True)
    finally:
        runner.close()
    write_json(out / 'index.json', index)
    result = dict(methods={name: agg.report() for name, agg in aggregates.items()},
                  config_sha256=digest(out / 'config.json'), index_sha256=digest(out / 'index.json'),
                  elapsed_evaluation_seconds=perf_counter() - start)
    write_json(out / 'metrics.json', result)
    print({name: r['metrics']['road_iou'] for name, r in result['methods'].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='A new output directory')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--stage', choices=('validation', 'development'), default='validation')
    args = parser.parse_args()
    run(args.out, args.device, args.stage)


if __name__ == '__main__':
    main()
