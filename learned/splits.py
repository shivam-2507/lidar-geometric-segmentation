"""Validate JSON manifests and enforce segment-disjoint evaluation."""
import json
from pathlib import Path


def load_manifest(path):
    path = Path(path).resolve()
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('Manifest must be a nonempty JSON list')
    seen = set()
    for row in rows:
        if row.get('split') not in ('train', 'val', 'test') or not row.get('segment'):
            raise ValueError('Every row needs segment and train/val/test split')
        row['path'] = str((path.parent / row['path']).resolve())
        if row['path'] in seen:
            raise ValueError('Duplicate sample path')
        seen.add(row['path'])
    segments = {}
    for row in rows:
        previous = segments.setdefault(row['segment'], row['split'])
        if previous != row['split']:
            raise ValueError(f"Segment leakage: {row['segment']}")
    return rows
