"""Development-only rule selection and disjoint fusion fitting, then frozen test replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from learned.targets import build_road_targets
from .analysis import EvidenceAnalysis, MethodAnalysis
from .cache import check_freeze, common_args, evidence_dir, inference_sources, read_record
from .cohort import read_cohort
from .fusion import LogisticFusion, decisions, design_matrix, fit_logistic, fused_logits, rule_evidence, sigmoid
from .predict import IDENTITY, digest


FIXED = ('binary', 'pca', 'height', 'rule')


def save(path, record):
    with path.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')


def agreement(folder, rows):
    evidence = EvidenceAnalysis()
    for row in rows:
        logits, geo, labels = read_record(folder, row)
        evidence.update(labels, decisions(logits), geo)
    return evidence.compute()


def fit(folder, rows, cfg):
    rng = np.random.default_rng(cfg['seed'])
    features, targets = [], []
    for row in rows:
        logits, geo, labels = read_record(folder, row)
        y, supervised = build_road_targets(labels)
        # Uniform Bernoulli sampling of points across all eligible returns.
        keep = (rng.random(len(y)) < cfg['fit_sample_probability']) & supervised
        subset = {k: v[keep] for k, v in geo.items()}
        features.append(design_matrix(logits[keep], subset))
        targets.append(y[keep])
    y = np.concatenate(targets)
    return fit_logistic(np.concatenate(features), y), np.bincount(y, minlength=2).tolist()


def grid_cutoffs(thresholds, dtype):
    """Smallest representable score accepted by each deployment decision."""
    cuts = []
    for threshold in thresholds:
        value = np.array([np.log(threshold / (1 - threshold))], dtype=dtype)
        if not decisions(value, threshold).item():
            value = np.nextafter(value, np.array(np.inf, dtype=dtype))
        cuts.append(value.item())
    return np.asarray(cuts, dtype=dtype)


def grid_scores(folder, rows, cfg, model):
    thresholds = cfg['thresholds']
    cuts = grid_cutoffs(thresholds, np.float32)
    # Threshold crossings are counted once per point across the whole threshold grid.
    choices = [(name, w) for name in ('ml', *FIXED, 'learned')
               for w in (cfg['weights'] if name in FIXED else [1.0])]
    counts = {choice: np.zeros((len(cuts), 3), np.int64) for choice in choices}
    for row in rows:
        logits, geo, labels = read_record(folder, row)
        target, keep = build_road_targets(labels)
        y = target[keep]
        road = int(y.sum())
        terms = {name: rule_evidence(geo, name)[keep] for name in FIXED}
        learned = fused_logits(logits, geo, method='learned', model=model)[keep]
        base = logits[keep]
        for name, w in choices:
            score = base + w * terms[name] if name in FIXED else learned if name == 'learned' else base
            index = np.searchsorted(cuts, score, side='right')
            bins = np.bincount(index + (len(cuts)+1)*y, minlength=2*(len(cuts)+1)).reshape(2, -1)
            fp, tp = np.cumsum(bins[:, :0:-1], axis=1)[:, ::-1]
            counts[(name, w)] += np.column_stack((tp, fp, road - tp))
    result = []
    for (name, w), grid in counts.items():
        for threshold, (tp, fp, fn) in zip(thresholds, grid.tolist()):
            if not tp + fn or not tp + fp + fn:
                raise ValueError('Validation has no road supervision')
            result.append(dict(method=name, weight=w, threshold=float(threshold), tp=tp, fp=fp, fn=fn,
                               iou=tp/(tp+fp+fn)))
    # Ties favor smaller correction, default threshold, then earlier method in the fixed list.
    key = lambda row: (row['iou'], -row['weight'] if row['method'] in FIXED else 0,
                       -abs(row['threshold'] - .5))
    best = [max((r for r in result if r['method'] == name), key=key) for name in ('ml', *FIXED, 'learned')]
    winner = max(best, key=lambda r: r['iou'])
    candidates = {r['method']: dict(weight=r['weight'], threshold=r['threshold']) for r in best}
    candidates['ml_default'] = dict(weight=1.0, threshold=.5)
    return result, candidates, winner['method']


def evaluate(folder, rows, spec, names, figure_dir=None):
    model = LogisticFusion.from_dict(spec['model'])
    methods = {name: MethodAnalysis() for name in names}
    changes = {name: np.zeros(4, dtype=np.int64) for name in names}
    plotted = set()
    evidence = EvidenceAnalysis()
    for row in rows:
        logits, geo, labels = read_record(folder, row)
        default = decisions(logits)
        evidence.update(labels, default, geo)
        target, keep = build_road_targets(labels)
        base = decisions(logits, spec['candidates']['ml']['threshold'])
        disagreement = geo['fit_valid'] & (default != geo['ground_flag'])
        for name, analyzer in methods.items():
            p = spec['candidates'][name]
            s = fused_logits(logits, geo, method='ml' if name == 'ml_default' else name,
                             weight=p['weight'], model=model)
            pred = decisions(s, p['threshold'])
            analyzer.update(labels, sigmoid(s), pred, row['segment'], row['return_index'], disagreement)
            # Gains and losses relative to the threshold-tuned ML control.
            changed = keep & (base != pred)
            changes[name] += [np.count_nonzero(changed & (target == y) & (pred == new))
                              for y, new in ((0, 0), (1, 1), (0, 1), (1, 0))]
            tag = (row['segment'], row['return_index'])
            if figure_dir and name == spec['selected'] and tag not in plotted:
                plotted.add(tag)
                with np.load(row['path'], allow_pickle=False) as sample:
                    np.savez(figure_dir / f"{row['segment']}-{row['timestamp']}-r{row['return_index']}.npz",
                             points=sample['points'], semantic_labels=labels, ml_prediction=base,
                             ground_flag=geo['ground_flag'], fit_valid=geo['fit_valid'], hybrid_prediction=pred)
    results = {}
    for name, analyzer in methods.items():
        results[name] = analyzer.compute()
        results[name]['changes_vs_tuned_ml'] = dict(zip(
            ['false_roads_removed', 'missed_roads_recovered', 'false_roads_added', 'roads_lost'],
            changes[name].tolist()))
    return dict(samples=[{k: row[k] for k in (*IDENTITY, 'sha256')} for row in rows],
                frames=len({(r['segment'], r['timestamp']) for r in rows}), methods=results,
                agreement_reference='ml_default @ 0.5', evidence=evidence.compute())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common_args(p)
    p.add_argument('phase', choices=['develop', 'test'])
    p.add_argument('--output', type=Path, required=True, help='Fresh output directory')
    p.add_argument('--frozen', type=Path)
    args = p.parse_args()
    cfg, groups = read_cohort(args.manifest, args.checkpoint, args.ledger)
    folder = evidence_dir(args, cfg)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.phase == 'develop':
        save(args.output / 'agreement.json', agreement(folder, groups['val']))
        print('Saved ML/geometry agreement before fitting and threshold selection.', flush=True)
        model, sampled = fit(folder, groups['fit'], cfg)
        grid, candidates, selected = grid_scores(folder, groups['val'], cfg, model)
        save(args.output / 'search.json', grid)
        spec = dict(schema_version=1, policy='road-v1', checkpoint_sha256=cfg['checkpoint_sha256'],
                    manifest_sha256=cfg['manifest_sha256'], ledger_sha256=digest(args.ledger),
                    inference_sources=inference_sources(), geometry=cfg['geometry'], model=model.to_dict(),
                    training_counts_nonroad_road=sampled, candidates=candidates, selected=selected)
        save(args.output / 'frozen.json', spec)
        rows = groups['val']
        names = list(candidates)
    else:
        if not args.frozen:
            p.error('Final scoring requires --frozen')
        spec = check_freeze(args.frozen, args, cfg)
        rows = groups['test']
        names = list(dict.fromkeys(['ml_default', 'ml', spec['selected']]))
    fig_dir = args.output / 'figures'
    fig_dir.mkdir()
    report = evaluate(folder, rows, spec, names, fig_dir)
    report.update(schema_version=1, phase=args.phase, policy=spec['policy'], selected=spec['selected'],
                  freeze_sha256=digest(args.frozen if args.phase == 'test' else args.output / 'frozen.json'))
    save(args.output / 'report.json', report)
    print(json.dumps({k: v['metrics']['road_iou'] for k, v in report['methods'].items()}))


if __name__ == '__main__':
    main()
