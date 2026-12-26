"""Freeze C16-798, export ONNX and compare with C16-100 on the same TOP returns."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from hybrid.evaluation import save_json
from hybrid.predict import digest
from .legacy import compare_100
from .config import ModelConfig
from .discover_798 import CACHE, LEDGER
from .export import export_bundle
from .train import load_checkpoint
from .legacy.train_100 import check_dataset

RUN = Path('runs/road-c16-798')
PUBLISHED = Path('experiments/rtx5090/history/docs/project/c16-100')
CONFIG = ModelConfig(64, 2650)


def check_selection(saved, history, settings):
    """Require the first best validation epoch of a completed run, including early stopping."""
    if not history or [r['epoch'] for r in history] != list(range(len(history))):
        raise ValueError('Incomplete epoch history')
    best = max(history, key=lambda r: r['validation']['road_iou'])
    epoch = best['epoch']
    if (saved['epoch'] != epoch or saved['best_epoch'] != epoch
            or saved['history'] != history[:epoch + 1] or saved['best'] != best['validation']['road_iou']):
        raise ValueError('Checkpoint does not match the best validation epoch')
    patience = settings['patience']
    stopped = patience > 0 and len(history) - 1 - epoch == patience
    if len(history) > settings['epochs'] or (len(history) < settings['epochs'] and not stopped):
        raise ValueError('Training has not finished')


def freeze(run, saved):
    checks = check_dataset(CACHE / 'plan.json', CACHE / 'prepared', train_count=798)
    if saved['manifest_sha256'] != checks['manifest_sha256']:
        raise ValueError('Checkpoint does not belong to the validated 798-segment dataset')
    history = run / 'history.jsonl'
    settings = compare_100.read('experiments/rtx5090/configs/experiments/road-c16-798.json')
    check_selection(saved, [json.loads(line) for line in history.read_text().splitlines()], settings)
    return dict(schema=1, policy='road-v1', model_config=asdict(CONFIG), parameters=72225,
                second_input='independent', thresholds=[0.5, 0.5],
                baseline_sha256=compare_100.read(PUBLISHED / 'freeze.json')['candidate_sha256'],
                candidate_sha256=digest(run / 'best.pt'), history_sha256=digest(history),
                best_epoch=saved['epoch'], training_manifest_sha256=checks['manifest_sha256'],
                plan_sha256=checks['plan_sha256'], cohort_sha256=checks['cohort_sha256'],
                train_segments=checks['train_segments'], samples=checks['samples'])


def check_freeze(frozen, baseline, candidate, saved):
    published = compare_100.read(PUBLISHED / 'freeze.json')
    if (frozen['baseline_sha256'] != published['candidate_sha256']
            or digest(baseline) != frozen['baseline_sha256']
            or digest(candidate) != frozen['candidate_sha256']
            or frozen['training_manifest_sha256'] != saved['manifest_sha256']
            or frozen['best_epoch'] != saved['epoch'] or frozen['train_segments'] != 798
            or frozen['cohort_sha256'] != digest(LEDGER) or frozen['model_config'] != asdict(CONFIG)
            or frozen['policy'] != 'road-v1' or frozen['thresholds'] != [0.5, 0.5]
            or frozen['second_input'] != 'independent'):
        raise ValueError('C16 checkpoint, operating point or cohort differs from the freeze')
    cohort = compare_100.read(LEDGER)
    if (any(cohort[k] != published[k] for k in ('val', 'final', 'final_timestamps'))
            or set(cohort['train']).intersection(cohort['val'] + cohort['final'])):
        raise ValueError('Held-out scenes differ from C16-100 or overlap training')


def evaluation_rows(manifest, stage):
    # The original absolute source paths can change. Pin the portable archive hashes and IDs.
    reference = compare_100.read(PUBLISHED / ('parity.json' if stage == 'validation' else 'final.json'))
    frozen = compare_100.read(PUBLISHED / 'freeze.json')
    scenes = frozen['val' if stage == 'validation' else 'final']
    rows = compare_100.cohort_rows(manifest, reference['stage'], scenes, frozen['final_timestamps'])
    if (reference['freeze_sha256'] != digest(PUBLISHED / 'freeze.json')
            or reference['scenes'] != scenes or [r['sha256'] for r in rows] != reference['archives']):
        raise ValueError(f'{stage} archive identities differ from C16-100')
    # Both evaluate_pair and parity verify the file bytes before each load.
    return rows, dict(scenes=scenes, archives=reference['archives'], manifest_sha256=digest(manifest))


def compare(args, rows):
    # The historical evaluator names its two arguments after the original 8 vs 100 study.
    report = compare_100.evaluate_pair(args, rows)
    models = report.pop('models')
    report['models'] = dict(c16_100=models['eight'], c16_798=models['hundred'])
    report['c16_798_minus_c16_100'] = report.pop('hundred_minus_eight')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--baseline', type=Path, default=compare_100.CANDIDATE)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--benchmark-seconds', type=int, default=0,
                        help='Run matched CUDA benchmarks for at least this many seconds per model')
    parser.add_argument('--output', type=Path, help='Defaults to the training run directory')
    parser.add_argument('--replay', type=Path, help='Use a published freeze.json after training cache removal')
    args = parser.parse_args(argv)
    if args.benchmark_seconds < 0:
        parser.error('Benchmark duration must be nonnegative')
    output = args.output or args.run
    output.mkdir(parents=True, exist_ok=True)
    candidate = args.run / 'best.pt'
    torch.set_num_threads(1)
    model, config, saved = load_checkpoint(candidate)
    if config != CONFIG or sum(p.numel() for p in model.parameters()) != 72225:
        parser.error('Expected four-channel C16 checkpoint')
    frozen = compare_100.read(args.replay) if args.replay else freeze(args.run, saved)
    check_freeze(frozen, args.baseline, candidate, saved)
    # Stage the complete release before exposing any new files. Preserve prior results.
    with TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        save_json(work / 'freeze.json', frozen)
        spec = SimpleNamespace(baseline=args.baseline, candidate=candidate, device=args.device,
                               seconds=args.benchmark_seconds, onnx=work / 'road-c16.onnx')
        torch.manual_seed(0)
        export_bundle(model, config, candidate, spec.onnx)
        for stage, name in [('validation', 'prepared'), ('final', 'final')]:
            rows, info = evaluation_rows(compare_100.DATA / name / 'manifest.json', stage)
            info['freeze_sha256'] = digest(work / 'freeze.json')
            if stage == 'validation':
                save_json(work / 'parity.json', dict(compare_100.parity(spec, rows, report_mismatches=True), stage='parity', **info))
                if args.benchmark_seconds:
                    timing = compare_100.benchmark(spec, rows)
                    models = timing.pop('models')
                    timing['models'] = dict(c16_100=models['eight'], c16_798=models['hundred'])
                    save_json(work / 'benchmark.json', dict(timing, stage='benchmark', **info))
            save_json(work / f'{stage}.json', dict(compare(spec, rows), stage=stage, **info))
        check_freeze(frozen, args.baseline, candidate, saved)
        if any((output / path.name).exists() for path in work.iterdir()):
            parser.error('Evaluation files exist. Select another --output directory.')
        for path in work.iterdir():
            (output / path.name).hardlink_to(path)
            print(output / path.name)


if __name__ == '__main__':
    main()
