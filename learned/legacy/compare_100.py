"""Freeze and compare the eight- and 100-segment C16 checkpoints on identical TOP returns."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

from hybrid.analysis import MethodAnalysis
from hybrid.evaluation import DISTANCE_BINS, save_json
from hybrid.fusion import decisions, sigmoid
from hybrid.paired_study import frames, load_row
from hybrid.predict import digest, point_logits
from ..config import ModelConfig
from ..metrics import BinaryMetrics
from ..predict import TorchRunner
from ..targets import build_road_targets

RUN = Path('runs/road-c16-100')
DATA = Path('.cache/road-100')
HISTORICAL = Path('.cache/worktrees/road-generalization')
BASELINE = HISTORICAL / 'runs/expanded/base/best.pt'
BASELINE_SHA = 'b585e9ad7772d22b393772285052bd873ddbe43369024d93c8bd5d85a07c7c73'
CANDIDATE = RUN / 'best.pt'
EXPOSURES = Path('experiments/rtx5090/configs/hybrid/release-scenes.json')
ARCHIVES = Path('experiments/rtx5090/configs/hybrid/release-archives.json')


def read(path):
    return json.loads(Path(path).read_text())


def freeze(args):
    from ..train import load_checkpoint
    from .train_100 import check_dataset
    checks = check_dataset(args.plan, args.prepared)
    plan, prior = read(args.plan), read(EXPOSURES)
    final = plan['final']
    exposed = set(plan['segments']).union(prior['previous_exposures'], prior['final'])
    if len(set(final)) != 2 or len(final) != 2 or exposed.intersection(final):
        raise ValueError('Two distinct, previously unexposed final scenes must be reserved')
    if digest(args.baseline) != BASELINE_SHA:
        raise ValueError('Expected the published eight-segment checkpoint')
    contract = ModelConfig(64, 2650)
    for role, path in [('eight', args.baseline), ('hundred', args.candidate)]:
        model, config, saved = load_checkpoint(path)
        if config != contract or sum(p.numel() for p in model.parameters()) != 72225:
            raise ValueError(f'Unexpected C16 inference contract in {path}')
        if role == 'hundred' and saved['manifest_sha256'] != checks['manifest_sha256']:
            raise ValueError('Candidate checkpoint belongs to a different training manifest')
        if role == 'hundred' and saved['epoch'] != saved['best_epoch']:
            raise ValueError('Use the checkpoint selected on validation road IoU')
    return dict(schema=1, policy='road-v1', model_config=asdict(contract), parameters=72225,
                thresholds=[0.5, 0.5], second_input='independent',
                baseline_sha256=BASELINE_SHA, candidate_sha256=digest(args.candidate),
                training_manifest_sha256=checks['manifest_sha256'], plan_sha256=digest(args.plan),
                development_test=prior['test'], val=prior['val'], final=final,
                final_timestamps=plan['final_timestamps'])


def read_freeze(args):
    frozen, plan = read(args.freeze), read(args.plan)
    if (frozen['plan_sha256'] != digest(args.plan) or frozen['baseline_sha256'] != BASELINE_SHA
        or digest(args.baseline) != BASELINE_SHA or frozen['candidate_sha256'] != digest(args.candidate)
        or frozen['final'] != plan['final'] or frozen['final_timestamps'] != plan['final_timestamps']
        or frozen['development_test'] != plan['development_test'] or frozen['val'] != read(EXPOSURES)['val']
        or frozen['policy'] != 'road-v1'
        or frozen['second_input'] != 'independent' or frozen['thresholds'] != [0.5, 0.5]):
        raise ValueError('Checkpoint, plan or operating point differs from the freeze')
    return frozen


def cohort_rows(manifest, stage, scenes, final_timestamps=None):
    split = 'val' if stage in ('benchmark', 'parity') else 'test'
    rows = [r for _, pair in frames(manifest, split, scenes) for r in pair]
    identities = [[r['segment'], r['timestamp'], r['return_index'], r['sha256']] for r in rows]
    if len(rows) != 32 * len(scenes) or any(r['laser'] != 1 for r in rows):
        raise ValueError('Expected 16 paired TOP timestamps per scene')
    if any(sum(r['segment'] == s for r in rows) != 32 for s in scenes):
        raise ValueError('Unbalanced or incomplete scene')
    if stage in ('benchmark', 'parity', 'development'):
        if sorted(identities) != sorted(read(ARCHIVES)[split]):
            raise ValueError('Archive identities differ from the published cohort')
    if stage == 'final':
        expected = {(s, t, ret) for s in scenes for t in final_timestamps[s] for ret in (1, 2)}
        if {(r['segment'], r['timestamp'], r['return_index']) for r in rows} != expected:
            raise ValueError('Final timestamps differ from the pre-training reservation')
    return rows


def evaluate_pair(args, rows):
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    checkpoints = {'eight': args.baseline, 'hundred': args.candidate}
    runners = {k: TorchRunner(v, args.device) for k, v in checkpoints.items()}
    pooled = {k: MethodAnalysis(confidence_levels=()) for k in runners}
    bands = {k: defaultdict(BinaryMetrics) for k in runners}
    for row in rows:
        sample, labels = load_row(row)
        target, _ = build_road_targets(labels)
        xy = sample['points'][:, :2]
        band = np.digitize(np.hypot(xy[:, 0], xy[:, 1]), (20, 40, 60))
        for name, runner in runners.items():
            score = point_logits(runner, sample)
            mask = decisions(score, 0.5)
            pooled[name].update(labels, sigmoid(score), mask, row['segment'], row['return_index'])
            for i, key in enumerate(DISTANCE_BINS):
                keep = band == i
                bands[name][key].update(mask[keep], target[keep])
    results = {}
    for name, runner in runners.items():
        runner.close()
        report = pooled[name].compute()
        results[name] = {k: report[k] for k in ('metrics', 'by_return', 'by_segment')}
        results[name]['horizontal_distance_m'] = {k: v.compute() for k, v in bands[name].items()}
    delta = {}
    for key, old in results['eight']['metrics'].items():
        new = results['hundred']['metrics'][key]
        if old is not None and new is not None:
            delta[key] = new - old
    return dict(models=results, hundred_minus_eight=delta, device=args.device,
                torch=str(torch.__version__), precision='FP32', threshold=0.5)


def parity(args, rows, *, report_mismatches=False):
    """Compare the candidate's real validation point logits with its CPU ONNX export."""
    import torch
    from hybrid.verify_pair import OnnxRunner
    from hybrid.predict import load_inputs
    from hybrid.cohort import check_archive
    metadata_path = Path(str(args.onnx) + '.json')
    if not metadata_path.is_file():
        raise ValueError(f'Missing validated export metadata {metadata_path}. '
                         'Complete learned.export for the frozen checkpoint before running parity.')
    meta = read(metadata_path)
    if meta['checkpoint_sha256'] != digest(args.candidate) or meta['onnx_sha256'] != digest(args.onnx):
        raise ValueError('Mismatched ONNX export metadata')
    torch.set_num_threads(1)
    runner = TorchRunner(args.candidate, 'cpu')
    onnx = OnnxRunner(str(args.onnx), runner)
    flips, total, max_error = 0, 0, 0.
    mismatches = 0
    changed_by_return = {1: 0, 2: 0}
    furthest_flipped_logit_from_zero = 0.0
    for row in rows:
        if digest(row['path']) != row['sha256']:
            raise ValueError('Changed validation archive')
        sample = load_inputs(row['path'])
        check_archive(row, sample)
        a, b = (point_logits(backend, sample) for backend in (runner, onnx))
        if report_mismatches:
            if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError('Invalid point logits during parity comparison')
            mismatches += int(np.count_nonzero(~np.isclose(a, b, rtol=1e-4, atol=1e-5)))
        else:
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
        max_error = max(max_error, float(np.max(np.abs(a-b), initial=0)))
        changed = decisions(a) != decisions(b)
        count = int(np.count_nonzero(changed))
        flips += count
        changed_by_return[row['return_index']] += count
        if count:
            furthest_flipped_logit_from_zero = max(furthest_flipped_logit_from_zero,
                float(np.abs(a[changed]).max()), float(np.abs(b[changed]).max()))
        total += len(a)
    runner.close()
    return dict(onnx_sha256=meta['onnx_sha256'], device='cpu', valid_points=total,
                max_abs_point_logit_error=max_error, changed_decisions=flips,
                changed_by_return=changed_by_return, max_abs_logit_at_changed_decision=furthest_flipped_logit_from_zero,
                logit_rtol=1e-4, logit_atol=1e-5, returns=len(rows),
                **(dict(logit_mismatches=mismatches, passed=mismatches == 0) if report_mismatches else {}))


def benchmark(args, rows):
    from .road_100_benchmark import measure
    from hybrid.performance import smi
    for row in rows:
        if digest(row['path']) != row['sha256']:
            raise ValueError(f'Archive digest mismatch in {row["path"]}')
    result = {}
    for name, checkpoint in [('eight', args.baseline), ('hundred', args.candidate)]:
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as pool:
            result[name] = pool.submit(measure, checkpoint, rows, args.seconds).result()
    return dict(models=result, power_and_driver=smi(
        '--query-gpu=name,uuid,driver_version,power.limit,pstate', '--format=csv'),
        boundary='Warm archive to both point masks, including I/O; batch-one per-return latency '
                 'starts after loading. Raw Waymo conversion and model loading excluded.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('freeze', 'development', 'final', 'benchmark', 'parity'))
    p.add_argument('--baseline', type=Path, default=BASELINE)
    p.add_argument('--candidate', type=Path, default=CANDIDATE)
    p.add_argument('--plan', type=Path, default=DATA / 'plan.json')
    p.add_argument('--prepared', type=Path, default=DATA / 'prepared')
    p.add_argument('--freeze', type=Path, default=RUN / 'freeze.json')
    p.add_argument('--manifest', type=Path, help='Override the default manifest for the selected stage')
    p.add_argument('--output', type=Path)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda', help='Accuracy evaluation device')
    p.add_argument('--onnx', type=Path, default=RUN / 'road-c16.onnx')
    p.add_argument('--seconds', type=int, default=120, help='Minimum sustained benchmark time per checkpoint')
    a = p.parse_args()
    if a.seconds < 1:
        p.error('--seconds must be positive')
    output = a.output or (a.freeze if a.stage == 'freeze' else RUN / (a.stage + '.json'))
    if output.exists():
        p.error(f'Output already exists: {output}')
    if a.stage == 'freeze':
        result = freeze(a)
    else:
        frozen = read_freeze(a)
        group = {'benchmark': 'val', 'parity': 'val', 'development': 'development_test', 'final': 'final'}[a.stage]
        manifest = a.manifest or {
            'development': HISTORICAL / '.cache/expanded/manifest.json',
            'benchmark': a.prepared / 'manifest.json',
            'parity': a.prepared / 'manifest.json',
            'final': DATA / 'final/manifest.json',
        }[a.stage]
        if a.stage == 'final':
            receipt = read(manifest.parent / 'final-receipt.json')
            if receipt != dict(freeze_sha256=digest(a.freeze), manifest_sha256=digest(manifest)):
                raise ValueError('Final archives do not match the post-freeze preparation receipt')
        rows = cohort_rows(manifest, a.stage, frozen[group], frozen['final_timestamps'])
        operation = {'benchmark': benchmark, 'parity': parity}.get(a.stage, evaluate_pair)
        result = operation(a, rows)
        result.update(stage=a.stage, freeze_sha256=digest(a.freeze), manifest_sha256=digest(manifest),
                      scenes=frozen[group], archives=[r['sha256'] for r in rows])
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, result)
    print(output)


if __name__ == '__main__':
    main()
