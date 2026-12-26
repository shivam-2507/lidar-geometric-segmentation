"""Replay the unchanged pilot rule on the retrained C16 and select thresholds on validation."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from learned.metrics import BinaryMetrics
from learned.predict import TorchRunner
from learned.splits import load_manifest
from learned.targets import build_road_targets
from .analysis import MethodAnalysis
from .cache import inference_sources
from .cohort import check_archive
from .experiment import grid_cutoffs
from .fusion import decisions, rule_evidence, sigmoid
from .geometry import geometry_features
from .predict import IDENTITY, digest, load_inputs, point_logits, read_freeze


def save_json(path, value):
    with NamedTemporaryFile(mode='w', dir=path.parent) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.link(stream.name, path)


# Hash the official eval identities, roles, support and exact archive bytes,
# independent of workstation-specific path strings inside the producer manifest.
COHORT_SHA256 = '2a62fc7aad78b7c1cf891634699fe78d4c2b794d96948c42d285ff0b2994100f'


def cohort_digest(rows):
    fields = (*IDENTITY, 'sha256', 'split', 'valid_points')
    records = sorted(tuple(r[k] for k in fields) for r in rows)
    return hashlib.sha256(json.dumps(records, separators=(',', ':')).encode()).hexdigest()


def read_inputs(args):
    spec = read_freeze(args.spec, args.checkpoint)
    pilot = json.loads(args.pilot.read_text())
    if digest(args.pilot) != spec['pilot_rule_sha256'] or any(
        spec[k] != pilot[k] for k in ('geometry', 'candidates', 'selected', 'inference_sources')
    ):
        raise ValueError('Transferred rule differs from the pilot')
    if inference_sources() != spec['inference_sources']:
        raise ValueError('Unexpected inference sources')
    rows = load_manifest(args.manifest)
    keys = [tuple(r[k] for k in IDENTITY) for r in rows]
    if len(keys) != len(set(keys)) or any(r['return_index'] not in (1, 2) or r['laser'] != 1 for r in rows):
        raise ValueError('Duplicate or invalid scan identity')
    rows = [r for r in rows if r['split'] in ('val', 'test')]
    if cohort_digest(rows) != COHORT_SHA256:
        raise ValueError('Evaluation population differs from the frozen cohort')
    return spec, rows


def cache_logits(args, spec, rows):
    import torch

    if args.logits.exists():
        raise FileExistsError(args.logits)
    args.logits.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    with TemporaryDirectory(dir=args.logits.parent) as tmp:
        staging = Path(tmp) / 'logits'
        staging.mkdir()
        runner = TorchRunner(args.checkpoint, args.device)
        hashes = {}
        try:
            for row in rows:
                if digest(row['path']) != row['sha256']:
                    raise ValueError('Source archive digest mismatch')
                sample = load_inputs(row['path'])
                check_archive(row, sample)
                score = point_logits(runner, sample)
                path = staging / (row['sha256'] + '.npy')
                np.save(path, score, allow_pickle=False)
                hashes[row['sha256']] = digest(path)
        finally:
            runner.close()
        save_json(staging / 'provenance.json', dict(
            checkpoint_sha256=digest(args.checkpoint), manifest_sha256=spec['manifest_sha256'],
            device=args.device, gpu=torch.cuda.get_device_name() if args.device == 'cuda' else None,
            torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
            dtype='float32', cudnn_allow_tf32=False, score_file_sha256=hashes))
        staging.rename(args.logits)


# Fixed before opening development-test scores. The low cutoffs allow a sparse
# return to recover roads if its scores are systematically low.
WEIGHTS = (0, 1, 2, 4)
THRESHOLDS = (.02, .05, .1, .2, .3, .4, .5, .6, .7, .8)
DISTANCE_BINS = ('0-20', '20-40', '40-60', '60+')


def records(args, spec, rows):
    provenance = json.loads((args.logits / 'provenance.json').read_text())
    if any(provenance[k] != spec[k] for k in ('checkpoint_sha256', 'manifest_sha256')):
        raise ValueError('Wrong score cache')
    for row in rows:
        archive_hash = row['sha256']
        path = args.logits / (archive_hash + '.npy')
        if (digest(row['path']) != archive_hash
                or digest(path) != provenance['score_file_sha256'][archive_hash]):
            raise ValueError('Scan or score digest mismatch')
        base = np.load(path, allow_pickle=False)
        with np.load(row['path'], allow_pickle=False) as sample:
            check_archive(row, sample)
            xyz, labels = sample['points'], sample['semantic_labels']
        if base.shape != (row['valid_points'],) or labels.shape != base.shape or len(xyz) != len(base):
            raise ValueError('Point-alignment error')
        geo = geometry_features(xyz, **spec['geometry'])
        yield row, base, rule_evidence(geo), geo['fit_valid'], xyz, labels


def sweep_counts(score, target, cuts):
    """[TN, FP, FN, TP] for each inclusive deployment cutoff."""
    keep = target >= 0
    y = target[keep]
    index = np.searchsorted(cuts, score[keep], side='right')
    bins = np.bincount(index + (len(cuts) + 1) * y,
                       minlength=2 * (len(cuts) + 1)).reshape(2, -1)
    fp, tp = np.cumsum(bins[:, :0:-1], axis=1)[:, ::-1]
    negatives, positives = bins.sum(axis=1)
    return np.column_stack((negatives - fp, fp, positives - tp, tp))


def select(args, spec, rows):
    cuts = grid_cutoffs(THRESHOLDS, np.float32)
    counts = np.zeros((2, len(WEIGHTS), len(cuts), 4), np.int64)
    for row, base, q, _, _, labels in records(args, spec, rows):
        target, _ = build_road_targets(labels)
        for iw, weight in enumerate(WEIGHTS):
            counts[row['return_index'] - 1, iw] += sweep_counts(base + weight * q, target, cuts)

    def best(table, weights=WEIGHTS):
        options = []
        for iw, weight in enumerate(WEIGHTS):
            if weight not in weights:
                continue
            for it, threshold in enumerate(THRESHOLDS):
                _, fp, fn, tp = table[iw, it].tolist()
                if tp + fn == 0:
                    raise ValueError('Missing validation road supervision')
                options.append((tp / (tp + fp + fn), -weight, -abs(threshold - .5),
                                dict(weight=weight, threshold=threshold)))
        return max(options, key=lambda x: x[:3])[3]

    pooled = counts.sum(axis=0)
    choices = {}
    for name, weights in [('neural_threshold', (0,)), ('global_rule', WEIGHTS)]:
        setting = best(pooled, weights)
        choices[name] = [setting, setting]
    choices['returnwise_rule'] = [best(table) for table in counts]
    choices['returnwise_neural'] = [best(table, (0,)) for table in counts]

    def pooled_iou(pair):
        rows = [counts[i, WEIGHTS.index(s['weight']), THRESHOLDS.index(s['threshold'])]
                for i, s in enumerate(pair)]
        _, fp, fn, tp = np.sum(rows, axis=0).tolist()
        return tp / (tp + fn + fp)
    return dict(selection_split='val', selection_unit='pooled eligible points',
                candidates=choices, pooled_iou={k: pooled_iou(v) for k, v in choices.items()},
                selected=max(choices, key=lambda k: pooled_iou(choices[k])),
                weights=WEIGHTS, thresholds=THRESHOLDS, validation_counts=counts.tolist(),
                count_axes=['return 1/2', 'weight', 'threshold', 'TN/FP/FN/TP'])


def summarize(args, spec, rows, candidates, sidewalk_diagnostic=False):
    methods = {k: MethodAnalysis(confidence_levels=()) for k in candidates}
    slices = {k: defaultdict(BinaryMetrics) for k in candidates}
    scene_errors = {k: defaultdict(lambda: np.zeros(4, np.int64)) for k in candidates}
    transitions = {k: np.zeros(4, np.int64) for k in candidates}
    for row, base, q, valid, xyz, labels in records(args, spec, rows):
        target, keep = build_road_targets(labels)
        distance = np.digitize(np.hypot(xyz[:, 0], xyz[:, 1]), (20, 40, 60))
        masks = {f'horizontal_distance_m/{name}': distance == i for i, name in enumerate(DISTANCE_BINS)}
        masks.update(fit_valid=valid, fit_invalid=~valid)
        base_pred = decisions(base)
        for name, pair in candidates.items():
            setting = pair[row['return_index'] - 1]
            evidence = np.minimum(q, 0) if setting.get('suppress_only') else q
            score = base + setting['weight'] * evidence
            pred = decisions(score, setting['threshold'])
            methods[name].update(labels, sigmoid(score), pred, row['segment'], row['return_index'])
            if sidewalk_diagnostic:
                curb, sidewalk = labels == 17, labels == 22
                scene_errors[name][row['segment']] += [
                    int(curb.sum()), int(pred[curb].sum()), int(sidewalk.sum()), int(pred[sidewalk].sum())]
            for field, mask in masks.items():
                slices[name][field].update(pred[mask], target[mask])
            changed = keep & (base_pred != pred)
            transitions[name] += [np.count_nonzero(changed & (target == y) & (pred == new))
                                  for y, new in ((0, 0), (1, 1), (0, 1), (1, 0))]
    result = {}
    for name, method in methods.items():
        result[name] = method.compute()
        if sidewalk_diagnostic:
            result[name]['curb_sidewalk_by_segment'] = {
                segment: dict(zip(('curb_points', 'curb_fp', 'sidewalk_points', 'sidewalk_fp'), counts.tolist()))
                for segment, counts in scene_errors[name].items()}
        result[name]['slices'] = {k: v.compute() for k, v in slices[name].items()}
        result[name]['changes_vs_base'] = dict(zip(
            ('false_roads_removed', 'roads_recovered', 'false_roads_added', 'roads_lost'),
            transitions[name].tolist()))
    return result


def run_evaluation(args, spec, rows):
    if args.output is None:
        raise ValueError('A fresh --output JSON path is required')
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    info = dict(checkpoint_sha256=spec['checkpoint_sha256'], manifest_sha256=spec['manifest_sha256'],
                pilot_rule_sha256=spec['pilot_rule_sha256'], transfer_spec_sha256=digest(args.spec),
                logits_provenance_sha256=digest(args.logits / 'provenance.json'),
                policy=spec['policy'], phase=args.phase)
    val = [r for r in rows if r['split'] == 'val']
    if args.phase == 'select':
        report = select(args, spec, val)
    else:
        ml = dict(weight=0, threshold=.5)
        rule = spec['candidates']['rule']
        candidates = dict(neural=[ml, ml], frozen_rule=[rule, rule])
        if args.phase == 'sidewalk':
            capped = dict(**rule, suppress_only=True)
            candidates['suppress_only'] = [capped, capped]
        if args.phase == 'score':
            if not args.selection:
                raise ValueError('Scoring requires a previously frozen validation selection')
            selection = json.loads(args.selection.read_text())
            for key in ('checkpoint_sha256', 'manifest_sha256', 'transfer_spec_sha256', 'logits_provenance_sha256'):
                if selection[key] != info[key]:
                    raise ValueError('Validation selection provenance mismatch')
            if selection['phase'] != 'select' or selection['selection_split'] != 'val':
                raise ValueError('Expected a validation-only selection')
            candidates.update(selection['candidates'])
            info['selection_sha256'] = digest(args.selection)
        report = dict(candidates=candidates)
        groups = [('validation', val)]
        if args.phase != 'sidewalk':
            groups.append(('development_test', [r for r in rows if r['split'] == 'test']))
        for split, group in groups:
            report[split] = summarize(args, spec, group, candidates, args.phase == 'sidewalk')
            report[split + '_returns'] = len(group)
            print(split, {k: round(v['metrics']['road_iou'], 5) for k, v in report[split].items()}, flush=True)
    save_json(args.output, {**info, **report})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['logits', 'frozen', 'select', 'score', 'sidewalk'])
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--pilot', default=Path('experiments/rtx5090/configs/hybrid/road-c16-rule.json'), type=Path)
    p.add_argument('--spec', default=Path('experiments/rtx5090/configs/hybrid/retrained-c16-rule.json'), type=Path)
    p.add_argument('--logits', required=True, type=Path)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--output', type=Path)
    p.add_argument('--selection', type=Path)
    args = p.parse_args()
    spec, rows = read_inputs(args)
    if args.phase == 'logits':
        cache_logits(args, spec, rows)
    else:
        run_evaluation(args, spec, rows)


if __name__ == '__main__':
    main()
