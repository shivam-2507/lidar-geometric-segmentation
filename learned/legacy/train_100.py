"""Manually launch, resume or preflight the fixed 100- or 798-segment C16 experiment."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

from .. import train
from ..config import ModelConfig
from ..model import RangeNet
from .prepare_100 import FROZEN, LEDGER, cohort_path, validate_plan, verify_frozen_plan
from ..prepare_cohort import file_sha256
from ..splits import load_manifest


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / 'experiments/rtx5090/configs/experiments/road-c16-100.json'
MODEL = ROOT / 'experiments/rtx5090/configs/waymo-road-small.json'
OUTPUT = ROOT / 'runs/road-c16-100'
PLAN = ROOT / '.cache/road-100/plan.json'
PREPARED = ROOT / '.cache/road-100/prepared'


def check_dataset(plan: Path, prepared: Path, *, train_count=100):
    """Check the readiness receipt, exact planned identities, exposure and archive bytes."""
    plan = Path(plan)
    prepared = Path(prepared)
    frozen = cohort_path(train_count)
    manifest = prepared / 'manifest.json'
    receipt = prepared / 'dataset-summary.json'
    if not plan.is_file() or not manifest.is_file() or not receipt.is_file():
        raise ValueError('Full dataset unavailable: require plan.json, prepared/manifest.json '
                         'and prepared/dataset-summary.json. Finish discovery and preparation first.')
    summary = json.loads(receipt.read_text())
    fingerprints = dict(manifest_sha256=file_sha256(manifest), plan_sha256=file_sha256(plan),
                        cohort_sha256=file_sha256(frozen))
    if summary.get('complete') is not True or any(summary.get(k) != v for k, v in fingerprints.items()):
        raise ValueError('Incomplete dataset or preparation digest mismatch')
    cohort = json.loads(plan.read_text())
    ledger = json.loads(LEDGER.read_text())
    if not validate_plan(cohort, ledger, train_count=train_count):
        raise ValueError('Plan is incomplete or missing the frozen final reservation')
    verify_frozen_plan(cohort, json.loads(frozen.read_text()))
    expected = set()
    for segment, entry in cohort['segments'].items():
        expected.update((entry['split'], segment, t, ret) for t in entry['timestamps'] for ret in (1, 2))
    historical_val = json.loads((ROOT / 'experiments/rtx5090/configs/hybrid/release-archives.json').read_text())['val']
    if {('val', s, t, r) for s, t, r, _ in historical_val} != {key for key in expected if key[0] == 'val'}:
        raise ValueError('Fixed validation timestamps differ from the baseline')
    rows = load_manifest(manifest)
    for row in rows:
        key = (row['split'], row['segment'], row['timestamp'], row['return_index'])
        if (row['laser'] != 1 or key not in expected or type(row['timestamp']) is not int
                or type(row['return_index']) is not int):
            raise ValueError(f'Unexpected or duplicate prepared TOP return: {key}')
        if row.get('sources') != cohort['segments'][row['segment']]['sources']:
            raise ValueError(f'Archive source provenance differs from plan for {key}')
        expected.remove(key)
    if expected:
        raise ValueError(f'Missing {len(expected)} planned return images')
    for row in rows:
        if row.get('sha256') != file_sha256(row['path']):
            raise ValueError(f'Prepared archive digest mismatch: {row["path"]}')
    segments = Counter(entry['split'] for entry in cohort['segments'].values())
    return {**fingerprints, 'samples': dict(Counter(row['split'] for row in rows)),
            'train_segments': segments['train'], 'validation_segments': segments['val'],
            'final_segments': len(cohort['final'])}


def training_args(phase, prepared, output, *, train_count=100):
    experiment = EXPERIMENT.with_name(f'road-c16-{train_count}.json')
    settings = json.loads(experiment.read_text())
    args = ['--manifest', str(prepared / 'manifest.json'), '--config', str(MODEL),
            '--output', str(output), '--policy', 'road-v1', '--device', 'cuda']
    deterministic = settings.pop('deterministic')
    for key, value in settings.items():
        args.extend(['--' + key.replace('_', '-'), str(value)])
    if deterministic:
        args.append('--deterministic')
    if phase == 'resume':
        args.extend(['--resume', str(output / 'last.pt')])
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['check', 'launch', 'resume'])
    parser.add_argument('--segments', type=int, choices=(100, 798), default=100)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--prepared', type=Path)
    args = parser.parse_args(argv)
    cache = ROOT / f'.cache/road-{args.segments}'
    args.plan = args.plan or cache / 'plan.json'
    args.prepared = args.prepared or cache / 'prepared'
    output = ROOT / f'runs/road-c16-{args.segments}'
    config = ModelConfig.load(MODEL)
    if config != ModelConfig(height=64, width=2650) or sum(p.numel() for p in RangeNet(config).parameters()) != 72225:
        parser.error('Expected the historical four-channel 72,225-parameter C16 model')
    arguments = training_args(args.phase, args.prepared.resolve(), output, train_count=args.segments)
    train.parse_args(arguments)
    try:
        result = check_dataset(args.plan, args.prepared, train_count=args.segments)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(result, indent=2), flush=True)
    if args.phase == 'check':
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.training.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, 'Another process owns this training run.\n')
        train.main(arguments)


if __name__ == '__main__':
    main()
