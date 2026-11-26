"""Validate every prepared sample before expensive training; no SDK required."""
import argparse
from collections import Counter
import json
import numpy as np
from .config import ModelConfig
from .predict import load_sample
from .preprocessing import prepare_input, prepare_target
from .splits import load_manifest


def validate(manifest, config, split=None):
    """Check manifest-wide split assignments, then open only the requested archives."""
    rows = load_manifest(manifest)
    if split is not None:
        rows = [row for row in rows if row['split'] == split]
        if not rows:
            raise ValueError(f'No samples in split {split!r}')
    counts, points, labels, identities = Counter(), Counter(), Counter(), set()
    for row in rows:
        sample = load_sample(row['path'])
        if str(sample['segment'].item()) != row['segment']:
            raise ValueError('Archive/manifest segment mismatch')
        if not bool(sample['motion_compensated'].item()) or int(sample['laser']) != 1:
            raise ValueError('Waymo adapter requires motion-compensated TOP scans')
        identity = (row['segment'], int(sample['timestamp']), int(sample['laser']), int(sample['return_index']))
        if identity[-1] not in (1, 2) or identity in identities:
            raise ValueError('Invalid return or duplicate scan identity')
        identities.add(identity)
        prepare_input(sample, config)
        target = prepare_target(sample, config)
        sample_split = row['split']
        counts[sample_split + '/return' + str(identity[-1])] += 1
        points[sample_split] += len(sample['points'])
        for label in (-1, 0, 1):
            labels[sample_split + '/' + str(label)] += int(np.sum(target == label))
    return dict(samples=dict(counts), valid_points=dict(points), image_target_counts=dict(labels),
                note='-1 counts include invalid range pixels; this validates archives, not SDK XYZ numerics')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--split', choices=['train', 'val', 'test'],
                   help='Open only this split after checking all manifest assignments (default: all)')
    args = p.parse_args()
    print(json.dumps(validate(args.manifest, ModelConfig.load(args.config), args.split), indent=2))


if __name__ == '__main__':
    main()
