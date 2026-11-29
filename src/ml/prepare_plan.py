"""Resolve a frozen scene ledger to local Waymo component files without reading labels."""
import argparse
import hashlib
import json
from pathlib import Path

COMPONENTS = dict(labels='lidar_segmentation', lidar='lidar', calibration='lidar_calibration',
                  lidar_pose='lidar_pose', vehicle_pose='vehicle_pose')
SPLITS = ('train', 'val', 'test')


def rank(seed, kind, value):
    return hashlib.sha256(f'{seed}/{kind}/{value}'.encode()).digest()


def local_jobs(ledger, roots, group):
    groups = {'development': ('val', 'test'), 'final': ('final',)}[group]
    prior = set(ledger['previous_exposures'])
    if set(ledger['final']) & prior:
        raise ValueError('Final scenes overlap previous exposures')
    seen, jobs = set(), []
    for role in groups:
        for segment in ledger[role]:
            if segment in seen:
                raise ValueError(f'Duplicate scene {segment}')
            seen.add(segment)
            split = 'test' if role == 'final' else role
            job = dict(segment=segment, split=split)
            for key, directory in COMPONENTS.items():
                relative = Path('validation') / directory / (segment + '.parquet')
                path = next((root / relative for root in roots if (root / relative).is_file()), None)
                if path is None:
                    raise FileNotFoundError(str(relative))
                job[key] = str(path.resolve())
            jobs.append(job)
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, action='append', required=True,
                   help='Directory containing official training/ or validation/ subtrees; repeat to combine local stores')
    p.add_argument('--group', choices=('development', 'final'), required=True)
    p.add_argument('--ledger', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    jobs = local_jobs(json.loads(args.ledger.read_text()), args.root, args.group)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(jobs, indent=2) + '\n')


if __name__ == '__main__':
    main()
