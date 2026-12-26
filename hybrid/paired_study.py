"""Select on validation or replay frozen controls on development-test and fresh scenes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from learned.metrics import BinaryMetrics
from learned.splits import load_manifest
from learned.targets import build_road_targets
from .cohort import check_archive
from .fusion import decisions, rule_evidence
from .geometry import geometry_features
from .paired_return import close_echo_logits, context_logits, read_spec, validate_pair
from .predict import TorchRunner, digest, load_inputs, point_logits, read_freeze


def frames(manifest, split, ledger):
    rows = [row for row in load_manifest(manifest) if row['split'] == split]
    if not rows or {row['segment'] for row in rows} != set(ledger):
        raise ValueError('Segment identities disagree with the evaluation ledger')
    groups = defaultdict(dict)
    for row in rows:
        pair = groups[row['segment'], row['timestamp'], row['laser']]
        ret = row['return_index']
        if ret in pair:
            raise ValueError('Duplicate echo identity')
        pair[ret] = row
    for key, pair in sorted(groups.items()):
        if set(pair) != {1, 2}:
            raise ValueError(f'Incomplete pair for {key}')
        yield key, (pair[1], pair[2])


def load_row(row):
    path = row['path']
    if digest(path) != row['sha256']:
        raise ValueError(f'Changed archive {path}')
    sample = load_inputs(path)
    check_archive(row, sample)
    with np.load(path, allow_pickle=False) as archive:
        labels = archive['semantic_labels']
    if labels.shape != (len(sample['points']),):
        raise ValueError('Misaligned labels')
    return sample, labels


def operating_points(stage, config):
    # Ordered by simplicity for exact ties.
    baseline = ('independent', 0, 0.5)
    frozen = ('independent', 4, 0.5)
    tuned = ('independent', 4, 0.4)  # global rule selected in the independent-return validation study
    if stage == 'select':
        return ([baseline, frozen, tuned],
                [(mode, w, t) for mode in ('independent', 'close', 'context')
                 for w in (0, 4) for t in (0.5, 0.3, 0.7)] + [tuned])
    low_cost = ('context', 0, 0.5)
    winner = [(mode, w, t) for mode, w, t in zip(
        ('independent', config['second_input']), config['weights'], config['thresholds'])]
    return ([*dict.fromkeys([baseline, frozen, tuned, winner[0]])],
            [*dict.fromkeys([baseline, frozen, tuned, low_cost, winner[1]])])


def diagnostics(sample, labels, prediction, target, totals):
    xy = sample['points'][:, :2]
    bands = np.digitize(np.linalg.norm(xy, axis=1), [20, 40, 60])
    for idx, name in enumerate(('0-20m', '20-40m', '40-60m', '60m+')):
        mask = bands == idx
        totals[name].update(prediction[mask], target[mask])
    for code in np.unique(labels):
        mask = labels == code
        totals[f'semantic_{code}'].update(prediction[mask], target[mask])


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, indent=2, allow_nan=False) + '\n'
    temp = path.with_suffix('.tmp')
    temp.write_text(content)
    temp.replace(path)


def run(args):
    transfer = read_freeze(args.transfer, args.checkpoint)
    cohort = json.loads(Path(args.ledger).read_text())
    stage = args.stage
    group = {'select': 'val', 'dev-test': 'test', 'final': 'final'}[stage]
    cfg = None if stage == 'select' else read_spec(args.frozen, args.checkpoint)
    if cfg and (cfg['geometry'] != transfer['geometry'] or
                set(cfg['selected_on']) != set(cohort['val'])):
        raise ValueError('Frozen geometry or validation scenes disagree with the study')
    if stage != 'final' and digest(args.manifest) != transfer['manifest_sha256']:
        # Absolute source paths are part of the historical producer's manifest.
        # Portable replays instead pin the complete key -> archive hash mapping.
        if not args.archives:
            raise ValueError('Rebuilt development manifest requires --archives for verification')
    expected = json.loads(Path(args.archives).read_text())[group] if args.archives else None
    exposures = set(cohort['previous_exposures']).union(cohort['train'], cohort['val'], cohort['test'])
    if group == 'final' and (set(cohort[group]) & exposures or not expected):
        raise ValueError('Final evaluation needs previously unexposed scenes and locked archives')
    setups = operating_points(stage, cfg)
    totals = [defaultdict(BinaryMetrics), defaultdict(BinaryMetrics)]
    scenes = [defaultdict(lambda: defaultdict(BinaryMetrics)) for _ in setups]
    slices = [defaultdict(lambda: defaultdict(BinaryMetrics)) for _ in setups]
    inputs = []
    pairs = list(frames(args.manifest, 'val' if group == 'val' else 'test', cohort[group]))
    archives = [[row['segment'], row['timestamp'], row['return_index'], row['sha256']]
                for _, pair in pairs for row in pair]
    if expected is not None and archives != expected:
        raise ValueError('Cohort size, timestamp or source archive digest differs from freeze')
    second_modes = {mode for mode, _, _ in setups[1]}
    runner = TorchRunner(args.checkpoint, args.device)
    try:
        for key, pair in pairs:
            data = [load_row(row) for row in pair]
            (first, _), (second, _) = data
            validate_pair(first, second)
            base = [point_logits(runner, sample) for sample, _ in data]
            second_scores = {'independent': base[1]}
            if 'context' in second_modes:
                second_scores['context'] = context_logits(runner, first, second)
            if 'close' in second_modes:
                second_scores['close'] = close_echo_logits(first, second, *base)
            for ret, (sample, labels) in enumerate(data):
                target, _ = build_road_targets(labels)
                scores = {'independent': base[0]} if ret == 0 else second_scores
                q = rule_evidence(geometry_features(sample['points'], **transfer['geometry']))
                for op in setups[ret]:
                    mode, w, threshold = op
                    pred = decisions(scores[mode] + w * q, threshold)
                    totals[ret][op].update(pred, target)
                    scenes[ret][op][key[0]].update(pred, target)
                    if stage != 'select':
                        diagnostics(sample, labels, pred, target, slices[ret][op])
            inputs.extend(row['sha256'] for row in pair)
    finally:
        runner.close()
    def pooled(ops):
        pool = BinaryMetrics()
        for ret, op in enumerate(ops):
            pool.counts += totals[ret][op].counts
        return pool.compute()
    if stage == 'select':
        pairs_grid = [(a, b) for a in setups[0] for b in setups[1]]
        best = max(pairs_grid, key=lambda ops: pooled(ops)['road_iou'])
        cfg = dict(schema=1, checkpoint_sha256=digest(args.checkpoint), policy='road-v1',
                   manifest_sha256=transfer['manifest_sha256'],
                   geometry=transfer['geometry'], second_input=best[1][0],
                   weights=[op[1] for op in best], thresholds=[op[2] for op in best],
                   selected_on=sorted(cohort[group]), criterion='highest pooled validation road IoU')
        write_json(args.frozen, cfg)
    selected = tuple((mode, w, t) for mode, w, t in zip(
        ('independent', cfg['second_input']), cfg['weights'], cfg['thresholds']))
    simple = ('independent', 0, 0.5)
    rule = ('independent', 4, 0.5)
    tuned = ('independent', 4, 0.4)
    methods = dict(neural=(simple, simple), frozen_rule=(rule, rule),
                   tuned_rule=(tuned, tuned), context_only=(simple, ('context', 0, 0.5)),
                   selected=selected)
    results = []
    for ret, ops in enumerate(setups):
        for op in ops:
            results.append(dict(return_index=ret + 1, second_or_first_input=op[0],
                                weight=op[1], threshold=op[2], pooled=totals[ret][op].compute(),
                                per_scene={k: v.compute() for k, v in scenes[ret][op].items()},
                                slices={k: v.compute() for k, v in slices[ret][op].items()}))
    report = dict(stage=stage, backend=str(torch.__version__), device=args.device,
                  frames=len(inputs)//2, manifest_sha256=digest(args.manifest),
                  archive_sha256=inputs, checkpoint_sha256=digest(args.checkpoint),
                  freeze_sha256=digest(args.frozen), freeze=cfg, returns=results,
                  methods={name: pooled(ops) for name, ops in methods.items()})
    write_json(args.output, report)
    print(stage, cfg['second_input'], cfg['weights'], cfg['thresholds'],
          {k: round(v['road_iou'], 5) for k, v in report['methods'].items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('select', 'dev-test', 'final'))
    for arg in ('manifest', 'checkpoint', 'transfer', 'ledger', 'frozen', 'output'):
        p.add_argument('--' + arg, required=True)
    p.add_argument('--archives')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)


if __name__ == '__main__':
    main()
