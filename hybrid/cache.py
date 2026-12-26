"""Build experiment-only development evidence, or test evidence after model freeze."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from learned.predict import TorchRunner
from .cohort import check_archive, read_cohort, signature
from .geometry import geometry_features
from .predict import IDENTITY, digest, identity, load_inputs, point_logits, read_freeze


def evidence_dir(args, cfg):
    modules = ('geometry.py', 'predict.py', 'cache.py')
    sources = {k: digest(Path(__file__).with_name(k)) for k in modules}
    return args.cache / signature([cfg['checkpoint_sha256'], cfg['geometry'], sources])


_runner = None


def init_worker(checkpoint):
    import torch
    global _runner
    torch.set_num_threads(1)
    _runner = TorchRunner(checkpoint, 'cpu')


def build(row, folder, params):
    # Content-address by verified archive bytes, plus model and geometry version.
    dest = folder / (row['sha256'] + '.npz')
    if digest(row['path']) != row['sha256']:
        raise ValueError(f"Archive digest mismatch {row['path']}")
    if dest.exists():
        return
    sample = load_inputs(row['path'])
    check_archive(row, sample)
    logits = point_logits(_runner, sample)
    geom = geometry_features(sample['points'], **params)
    with NamedTemporaryFile(dir=folder, suffix='.npz') as tmp:
        np.savez(tmp, **dict(zip(IDENTITY, identity(sample))), archive_sha256=row['sha256'],
                 pixel_indices=sample['pixel_indices'], road_logit=logits, **geom)
        tmp.flush()
        # NamedTemporaryFile cleans up its original name on close.
        import os
        try:
            os.link(tmp.name, dest)
        except FileExistsError:
            pass


def read_record(folder, row):
    if digest(row['path']) != row['sha256']:
        raise ValueError('Source archive digest mismatch')
    with np.load(folder / (row['sha256'] + '.npz'), allow_pickle=False) as a:
        if tuple(a[k].item() for k in IDENTITY) != tuple(row[k] for k in IDENTITY) or a['archive_sha256'].item() != row['sha256']:
            raise ValueError('Evidence belongs to a different scan')
        with np.load(row['path'], allow_pickle=False) as s:
            check_archive(row, s)
            if not np.array_equal(a['pixel_indices'], s['pixel_indices']):
                raise ValueError('Evidence pixel order mismatch')
            labels = s['semantic_labels']
        logits = a['road_logit']
        if logits.shape != labels.shape or logits.shape != (row['valid_points'],) or not np.isfinite(logits).all():
            raise ValueError('Invalid neural evidence or labels')
        geom = {k: a[k] for k in a.files if k not in (*IDENTITY, 'archive_sha256', 'pixel_indices', 'road_logit')}
    return logits, geom, labels


def common_args(p):
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--ledger', type=Path, default=Path('experiments/rtx5090/configs/hybrid/road-c16-cohort.json'))
    p.add_argument('--cache', type=Path, required=True)


def check_freeze(path, args, cfg):
    frozen = read_freeze(path, args.checkpoint)
    if frozen['ledger_sha256'] != digest(args.ledger) or frozen['manifest_sha256'] != cfg['manifest_sha256']:
        raise ValueError('Freeze does not match this cohort')
    if frozen['inference_sources'] != inference_sources():
        raise ValueError('Frozen inference implementation has changed')
    return frozen


def inference_sources():
    return {f: digest(Path(__file__).with_name(f)) for f in ('geometry.py', 'fusion.py', 'predict.py')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common_args(p)
    p.add_argument('--split', required=True, choices=['fit', 'val', 'test'])
    p.add_argument('--frozen', type=Path)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    cfg, groups = read_cohort(args.manifest, args.checkpoint, args.ledger)
    if args.split == 'test':
        if not args.frozen:
            p.error('Test evidence requires the development freeze')
        check_freeze(args.frozen, args, cfg)
    folder = evidence_dir(args, cfg)
    folder.mkdir(parents=True, exist_ok=True)
    rows = groups[args.split]
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.checkpoint,)) as ex:
        for i, _ in enumerate(ex.map(partial(build, folder=folder, params=cfg['geometry']), rows), 1):
            if i % 16 == 0:
                print(f'{args.split}: {i}/{len(rows)} returns', flush=True)


if __name__ == '__main__':
    main()
