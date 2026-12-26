"""Pin the checkpoint, prepared archives and segment roles before opening a scan."""
import hashlib
import json
from pathlib import Path


from learned.splits import load_manifest
from .predict import IDENTITY, digest, identity


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_cohort(manifest, checkpoint, ledger):
    cfg = json.loads(Path(ledger).read_text())
    if digest(manifest) != cfg['manifest_sha256'] or digest(checkpoint) != cfg['checkpoint_sha256']:
        raise ValueError('Manifest/checkpoint differs from the segment exposure ledger')
    base = set(cfg['base_training_segments'])
    selection = set(cfg['base_selection_segments'])
    fit, val, test = (set(cfg[k]) for k in ('fit', 'val', 'test'))
    if (not all((base, fit, val, test)) or fit & (base | selection | val | test)
            or val & (base | test) or test & (base | selection)):
        raise ValueError('Overlapping or empty experiment partitions')
    rows = load_manifest(manifest)
    groups = {}
    known = set()
    for role, segments, split in [('fit', fit, 'train'), ('val', val, 'val'), ('test', test, 'test')]:
        selected = [r for r in rows if r['segment'] in segments]
        if {r['segment'] for r in selected} != segments or any(r['split'] != split for r in selected):
            raise ValueError(f'Missing segment or inconsistent split for {role}')
        for r in selected:
            key = tuple(r[k] for k in IDENTITY)
            if key in known or r['laser'] != 1 or r['return_index'] not in (1, 2):
                raise ValueError('Duplicate or invalid manifest scan identity')
            known.add(key)
        groups[role] = selected
    return cfg, groups


def check_archive(row, sample):
    if identity(sample) != tuple(row[k] for k in IDENTITY):
        raise ValueError('Archive scan identity disagrees with manifest')
