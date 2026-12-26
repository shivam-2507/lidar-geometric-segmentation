"""Resolve the full official Waymo training partition and retain C16-100 holdouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import shutil

from .legacy import discover_100 as base

CACHE = Path('.cache/road-798')
LEDGER = Path('experiments/rtx5090/configs/experiments/road-798-cohort.json')


def expand(catalog, original):
    parts = catalog['training']
    train = sorted(set.intersection(*(set(parts[p]) for p in base.COMPONENTS.values())))
    if len(train) != 798 or not set(original['train']) <= set(train):
        raise ValueError('Expected 798 complete training scenes including all original 100')
    cohort = {k: v for k, v in original.items() if k not in
              ('training_profiles', 'candidate_count', 'profiled_count')}
    cohort['train'] = train
    cohort['objects'] = {s: base.entries(catalog, 'training', s) for s in train}
    cohort['objects'].update({s: original['objects'][s] for s in original['val']})
    cohort['timestamps'] = original['timestamps'].copy()
    return cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    bucket = None
    if args.download:
        from google.cloud import storage
        bucket = storage.Client(project='waymo-open-dataset').bucket(base.BUCKET)
    raw = CACHE / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    roots = [*base.ROOTS, base.CACHE / 'raw']
    with (CACHE / 'resolve.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if LEDGER.exists():
            cohort = json.loads(LEDGER.read_text())
        else:
            catalog = base.CACHE / 'catalog.json'
            if not catalog.exists():
                catalog = CACHE / 'catalog.json'
                if not catalog.exists():
                    if bucket is None:
                        parser.error('Need a catalog or --download')
                    base.save(catalog, base.official_catalog(bucket))
            cohort = expand(json.loads(catalog.read_text()), json.loads(base.LEDGER.read_text()))
            needed = sum(o['size'] for objs in cohort['objects'].values() for o in objs.values()
                         if not any((root / o['name']).exists() for root in [*roots, raw]))
            print(f'Missing {needed:,} bytes', flush=True)
            if shutil.disk_usage(raw).free < needed + 2**30:
                raise ValueError('Insufficient space for raw inputs')

            def resolve_scene(s):
                objects = cohort['objects'][s]
                path = base.resolve(bucket, objects['labels'], roots, raw)
                times = base.selected_times(path, s)
                if len(times) != 16 or times != cohort['timestamps'].get(s, times):
                    raise ValueError(f'Unexpected label timestamps for {s}: {len(times)}')
                for k, obj in objects.items():
                    if k != 'labels':
                        base.resolve(bucket, obj, roots, raw)
                return s, times

            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(resolve_scene, s) for s in cohort['train']]
                for i, future in enumerate(as_completed(futures), 1):
                    s, times = future.result()
                    cohort['timestamps'][s] = times
                    print(f'{i}/798 verified {s}', flush=True)
        base.validate(cohort, json.loads(base.PRIOR.read_text()), train_count=798)
        base.save(LEDGER, cohort, immutable=True)
        base.materialize(bucket, cohort, roots, raw, CACHE / 'plan.json')


if __name__ == '__main__':
    main()
