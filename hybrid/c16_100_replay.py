"""Run the validation-frozen C16-100 candidate on a scan pair or the inspected dev cohort."""
import argparse
from pathlib import Path

import numpy as np
import torch

from learned.legacy.compare_100 import CANDIDATE, read
from learned.targets import build_road_targets
from .c16_100_frozen import MethodMetrics, cohort
from .fusion import decisions
from .paired_study import load_row, write_json
from .predict import TorchRunner, digest, identity, load_inputs, point_logits


def load_specs(lock):
    settings = read(lock)
    if settings['checkpoint_sha256'] != digest(CANDIDATE):
        raise ValueError('Checkpoint differs from the validation selection')
    if digest(Path(__file__).with_name('c16_100_diagnostics.py')) != settings['candidate_implementation_sha256']:
        raise ValueError('Candidate implementation has changed since validation')
    specs = {}
    for name, entry in settings['candidates'].items():
        path = lock.parent / entry['file']
        if digest(path) != entry['sha256']:
            raise ValueError(f'Changed frozen candidate {name}')
        spec = read(path)
        if spec['checkpoint_sha256'] != settings['checkpoint_sha256'] or spec['policy'] != 'road-v1':
            raise ValueError(f'Wrong model or policy for {name}')
        specs[name] = spec
    return specs


def predict(runner, first, second, spec, *, reuse_context=False):
    if reuse_context:
        from .c16_100_context import predict_candidate_reuse as infer
    else:
        from .c16_100_diagnostics import predict_candidate_pair as infer
    scores = infer(runner, first, second, spec)
    result = dict(segment=identity(first)[0], timestamp=identity(first)[1], laser=1, policy='road-v1')
    for ret, (sample, score, threshold) in enumerate(zip((first, second), scores, spec['thresholds']), 1):
        if score.shape != (len(sample['points']),):
            raise ValueError('Expected one score for each physical hit')
        result[f'pixel_indices_{ret}'] = sample['pixel_indices']
        result[f'road_logit_{ret}'] = score
        result[f'road_prediction_{ret}'] = decisions(score, threshold)
    return result


def development(runner, args, specs):
    _, rows, manifest = cohort('development')
    # Enforce the published development-test identities even if a different cache exists.
    metrics = {name: MethodMetrics() for name in ('ml', *specs)}
    for offset in range(0, len(rows), 2):
        data = [load_row(row) for row in rows[offset:offset+2]]
        first, second = (sample for sample, _ in data)
        outputs = {name: predict(runner, first, second, spec) for name, spec in specs.items()}
        for i, (sample, labels) in enumerate(data, 1):
            base = decisions(point_logits(runner, sample), .5)
            target, _ = build_road_targets(labels)
            xyz = sample['points']
            bands = np.digitize(np.hypot(xyz[:, 0], xyz[:, 1]), (20, 40, 60))
            for name, agg in metrics.items():
                pred = base if name == 'ml' else outputs[name][f'road_prediction_{i}']
                agg.update(pred, base, target, identity(sample)[0], i, bands)
    return dict(stage='previously inspected development-test', backend=runner.device,
                checkpoint_sha256=digest(CANDIDATE), selection_sha256=digest(args.lock),
                manifest_sha256=digest(manifest), candidates=specs,
                archives=[[r[k] for k in ('segment', 'timestamp', 'laser', 'return_index', 'sha256')]
                          for r in rows], methods={name: agg.report() for name, agg in metrics.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    sub = p.add_subparsers(required=True, dest='command')
    sub.add_parser('development').add_argument('--output', type=Path, required=True)
    pair = sub.add_parser('pair')
    pair.add_argument('--candidate', required=True)
    pair.add_argument('--reuse-context', action='store_true', help='Reuse the prepared R1 image for the R2 forward pass')
    for name in ('first', 'second', 'output'):
        pair.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Choose a new output path for this replay')
    specs = load_specs(args.lock)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    runner = TorchRunner(CANDIDATE, args.device)
    try:
        if args.command == 'development':
            write_json(args.output, development(runner, args, specs))
        else:
            if args.candidate not in specs:
                p.error('Unrecognized candidate')
            result = predict(runner, load_inputs(args.first), load_inputs(args.second), specs[args.candidate],
                             reuse_context=args.reuse_context)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('xb') as file:
                np.savez(file, **result)
    finally:
        runner.close()


if __name__ == '__main__':
    main()
