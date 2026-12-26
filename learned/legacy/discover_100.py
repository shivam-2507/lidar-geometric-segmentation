"""Freeze the Waymo 100-scene cohort and resolve its versioned objects into a local plan."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile

from ..prepare_cohort import KEYS, _key_rows, file_sha256
from ..prepare_plan import COMPONENTS, rank
from ..targets import ROAD_IDS, build_road_targets

BUCKET = 'waymo_open_dataset_v_2_0_1'
SEED = 42
PRIOR = Path('experiments/rtx5090/configs/hybrid/release-scenes.json')
LEDGER = Path('experiments/rtx5090/configs/experiments/road-100-cohort.json')
CACHE = Path('.cache/road-100')
ROOTS = [Path('data/waymo_v2_0_1'), Path('.cache/worktrees/road-generalization/.cache/raw')]


def save(path, data, immutable=False):
    content = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f'Different existing ledger at {path}')
        return
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        stream.write(content)
    os.replace(stream.name, path)


def official_catalog(bucket):
    catalog = {'training': {}, 'validation': {}}

    def objects(pair):
        split, part = pair
        blobs = bucket.list_blobs(prefix=f'{split}/{part}/', fields='nextPageToken,items(name,size,generation,crc32c)')
        return split, part, {
            Path(b.name).stem: dict(name=b.name, size=b.size, generation=int(b.generation), crc32c=b.crc32c)
            for b in blobs if b.name.endswith('.parquet') and b.size}

    with ThreadPoolExecutor(max_workers=4) as pool:
        for split, part, rows in pool.map(objects, [(s, p) for s in catalog for p in (*COMPONENTS.values(), 'stats')]):
            catalog[split][part] = rows
    return catalog


def checked_crc(path, obj):
    import google_crc32c
    if path.stat().st_size != obj['size']:
        return False
    checksum = google_crc32c.Checksum()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            checksum.update(block)
    return base64.b64encode(checksum.digest()).decode() == obj['crc32c']


def resolve(bucket, obj, roots, cache):
    name = obj['name']
    for root in [*roots, cache]:
        path = root / name
        if path.is_file():
            if not checked_crc(path, obj):
                raise ValueError(f'Size or GCS CRC32C mismatch: {path}')
            return path.resolve()
    if bucket is None:
        raise FileNotFoundError(name)
    dest = cache / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        blob = bucket.blob(name, generation=obj['generation'])
        blob.download_to_filename(str(temp), checksum='crc32c', if_generation_match=obj['generation'], timeout=180)
        if not checked_crc(temp, obj):
            raise ValueError(f'Size or GCS CRC32C mismatch: {name}')
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest.resolve()


def selected_times(label_file, segment):
    keys, _ = _key_rows(label_file, KEYS)
    if any(k[0] != segment or k[2] != 1 for k in keys) or len(keys) != len(set(keys)):
        raise ValueError(f'Invalid TOP key inventory for {segment}')
    return sorted(k[1] for k in sorted(keys, key=lambda k: rank(SEED, segment, k[1]))[:16])


def scene_profile(path, stats, segment, timestamp):
    """Measure one seeded TOP label image plus the official segment metadata."""
    import numpy as np
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    prefixes = [f'[LiDARSegmentationLabelComponent].range_image_return{ret}' for ret in (1, 2)]
    names = [p + suffix for p in prefixes for suffix in ('.shape', '.values')]
    filt = (ds.field(KEYS[1]) == timestamp) & (ds.field(KEYS[2]) == 1) & (ds.field(KEYS[0]) == segment)
    rows = ds.dataset(str(path)).to_table(filter=filt, columns=names)
    if len(rows) != 1:
        raise ValueError(f'Expected one probe frame for {segment}')
    result = {}
    groups = {'road': ROAD_IDS, 'curb_sidewalk': (17, 22), 'road_users': (1, 2, 3, 4, 5, 6, 7, 12, 13)}
    for i, prefix in enumerate(prefixes, 1):
        shape = rows[prefix + '.shape'][0].as_py()
        if shape != [64, 2650, 2]:
            raise ValueError(f'Unexpected return-{i} label shape in {segment}: {shape}')
        ids = rows[prefix + '.values'][0].values.to_numpy().reshape(shape)[..., 1]
        _, used = build_road_targets(ids.ravel())
        # Labeled-pixel density is a supervision proxy, distinct from range validity.
        result[f'r{i}_labeled_density'] = round(float(used.mean()), 6)
        labeled_count = max(int(used.sum()), 1)
        for key, classes in groups.items():
            result[f'r{i}_{key}'] = round(float(np.isin(ids, classes).sum()) / labeled_count, 6)
    table = pq.read_table(stats)
    fields = [n for n in table.column_names if n.rsplit('.', 1)[-1] in ('location', 'time_of_day', 'weather')]
    result['context'] = {name.rsplit('.', 1)[-1]: sorted(set(str(v) for v in table[name].to_pylist() if v is not None)) for name in fields}
    return result


def diverse(pool, pinned):
    """Greedy farthest-point coverage of measured descriptors, seeded to break ties."""
    import numpy as np
    names = sorted(pool, key=lambda s: rank(SEED, 'coverage', s))
    fields = sorted(set(pool[names[0]]['profile']) - {'context'})
    nums = np.array([[pool[name]['profile'][f] for f in fields] for name in names])
    span = np.ptp(nums, axis=0)
    nums /= np.where(span > 0, span, 1)
    ctx_fields = ('location', 'weather', 'time_of_day')
    contexts = [[pool[name]['profile']['context'].get(f, []) for f in ctx_fields] for name in names]
    nearest = np.full(len(names), np.inf)
    chosen = []

    def add(name):
        i = names.index(name)
        chosen.append(name)
        squared = ((nums - nums[i]) ** 2).sum(axis=1)
        squared += [sum(x != y for x, y in zip(context, contexts[i])) for context in contexts]
        np.minimum(nearest, squared, out=nearest)
        nearest[i] = -1

    for name in pinned:
        add(name)
    while len(chosen) < 100:
        add(names[int(nearest.argmax())])
    return chosen


def entries(catalog, split, segment):
    return {k: catalog[split][part][segment] for k, part in COMPONENTS.items()}


def select(bucket, catalog, prior, roots, raw):
    exposed = set(prior['previous_exposures'] + prior['final'])
    train0 = prior['train']
    candidates = set.intersection(*(set(catalog['training'][p]) for p in (*COMPONENTS.values(), 'stats')))
    candidates -= exposed - set(train0)
    ranked = sorted(candidates - set(train0), key=lambda s: rank(SEED, 'profile', s))
    shortlist = train0 + ranked[:160]

    def profile(segment):
        parts = catalog['training']
        labels = resolve(bucket, parts['lidar_segmentation'][segment], roots, raw)
        ts = selected_times(labels, segment)
        if len(ts) != 16:
            return segment, None
        stats = resolve(bucket, parts['stats'][segment], roots, raw)
        for probe in sorted(ts, key=lambda t: rank(SEED, segment, t)):
            values = scene_profile(labels, stats, segment, probe)
            if values['r1_labeled_density'] or values['r2_labeled_density']:
                return segment, dict(profile=values, probe=probe, timestamps=ts)
        return segment, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        profiles = {s: p for s, p in pool.map(profile, shortlist) if p is not None}
        for start in range(160, len(ranked), 32):
            if len(profiles) >= 100:
                break
            group = ranked[start:start+32]
            shortlist.extend(group)
            profiles.update({s: p for s, p in pool.map(profile, group) if p is not None})
    if len(profiles) < 100 or not set(train0) <= profiles.keys():
        raise ValueError(f'Only {len(profiles)} usable training scenes in shortlisted {len(shortlist)}')
    train = diverse(profiles, train0)
    val = prior['val']
    timestamps = {s: profiles[s]['timestamps'] for s in train}
    for s in val:
        ts = selected_times(resolve(bucket, catalog['validation']['lidar_segmentation'][s], roots, raw), s)
        if len(ts) != 16:
            raise ValueError(f'Fixed validation scene {s} has {len(ts)} available timestamps')
        timestamps[s] = ts
    finals = set.intersection(*(set(catalog['validation'][p]) for p in COMPONENTS.values())) - exposed
    final = []
    final_timestamps = {}
    for s in sorted(finals, key=lambda n: rank(SEED, 'road100-final', n)):
        # This reads only the three identity columns. Class values, imagery, and scores remain sealed.
        times = selected_times(resolve(bucket, catalog['validation']['lidar_segmentation'][s], roots, raw), s)
        if len(times) == 16:
            final.append(s)
            final_timestamps[s] = times
        if len(final) == 2:
            break
    if len(final) != 2:
        raise ValueError(f'Found {len(final)} eligible new final scenes')
    objects = {s: entries(catalog, 'training' if s in train else 'validation', s) for s in train + val}
    return dict(schema=1, seed=SEED, bucket=BUCKET, train=train, val=val, final=final,
                development_test=prior['test'], previously_inspected=sorted(exposed),
                final_objects={s: entries(catalog, 'validation', s) for s in final},
                final_timestamps=final_timestamps, objects=objects,
                timestamps=timestamps, training_profiles=profiles, candidate_count=len(candidates),
                profiled_count=len(profiles))


def validate(ledger, prior, *, train_count=100):
    train, val, final = map(set, (ledger['train'], ledger['val'], ledger['final']))
    seen = set(prior['previous_exposures'] + prior['final'])
    if (ledger['bucket'] != BUCKET or ledger['seed'] != SEED or
            len(ledger['train']) != len(train) or len(train) != train_count or not set(prior['train']) <= train or
            train & (seen - set(prior['train'])) or ledger['val'] != prior['val'] or
            ledger['development_test'] != prior['test'] or set(ledger['previously_inspected']) != seen or
            len(ledger['final']) != 2 or len(final) != 2 or final & (seen | train | val) or
            set(ledger['timestamps']) != train | val or set(ledger['objects']) != train | val or
            set(ledger['final_objects']) != final or set(ledger['final_timestamps']) != final):
        raise ValueError('Cohort does not meet the pinned split/exposure policy')
    for s in train | val | final:
        if not s or any(c not in '0123456789_' for c in s):
            raise ValueError(f'Invalid segment ID {s!r}')
        times = (ledger['final_timestamps'] if s in final else ledger['timestamps'])[s]
        if len(times) != 16 or times != sorted(set(times)) or any(type(t) is not int for t in times):
            raise ValueError(f'Invalid timestamps for {s}')
        split = 'training' if s in train else 'validation'
        obj = (ledger['final_objects'] if s in final else ledger['objects'])[s]
        if set(obj) != set(COMPONENTS) or any(obj[k]['name'] != f'{split}/{part}/{s}.parquet' for k, part in COMPONENTS.items()):
            raise ValueError(f'Unexpected component or split for {s}')


def materialize(bucket, ledger, roots, raw, plan_file):
    segs = {}
    plan = {k: ledger[k] for k in ('seed', 'final', 'final_objects', 'final_timestamps', 'previously_inspected', 'development_test')}
    plan['segments'] = segs
    names = ledger['val'] + ledger['train']
    needed = sum(o['size'] for s in names for o in ledger['objects'][s].values()
                 if not any((r / o['name']).is_file() for r in [*roots, raw]))
    raw.mkdir(parents=True, exist_ok=True)
    print(f'Raw downloads remaining: {needed:,} bytes; free: {shutil.disk_usage(raw).free:,}', flush=True)
    if shutil.disk_usage(raw).free < needed + 2**30:
        raise ValueError('Insufficient disk for the selected raw sources')

    def job(s):
        sources = {}
        for k, obj in ledger['objects'][s].items():
            path = resolve(bucket, obj, roots, raw)
            sources[k] = {'path': str(path), 'sha256': file_sha256(path)}
        if selected_times(Path(sources['labels']['path']), s) != ledger['timestamps'][s]:
            raise ValueError(f'Frozen timestamps disagree with labels in {s}')
        return s, dict(sources=sources, split='train' if s in ledger['train'] else 'val', timestamps=ledger['timestamps'][s])

    if plan_file.exists():
        old = json.loads(plan_file.read_text())
        if any(old.get(k) != v for k, v in plan.items() if k != 'segments') or not set(old['segments']) <= set(names):
            raise ValueError(f'Existing materialization has a different cohort: {plan_file}')
        segs.update(old['segments'])

    # Workers download or checksum one segment each. Decoding is a separate bounded process.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(job, s) for s in names]):
            s, info = future.result()
            if s in segs and segs[s] != info:
                raise ValueError(f'Existing plan entry changed: {s}')
            segs[s] = info
            save(plan_file, plan)
            print(f'{len(segs):3d}/{len(names)} available; verified {s}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('select', 'materialize'))
    parser.add_argument('--ledger', type=Path, default=LEDGER)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--root', type=Path, action='append', help='Official split/component tree, repeatable')
    parser.add_argument('--download', action='store_true', help='Use ADC to fetch missing versioned objects')
    args = parser.parse_args()
    prior = json.loads(PRIOR.read_text())
    args.cache.mkdir(parents=True, exist_ok=True)
    bucket = None
    if args.download:
        from google.cloud import storage
        bucket = storage.Client(project='waymo-open-dataset').bucket(BUCKET)
    roots = args.root or ROOTS
    with (args.cache / '.discovery.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == 'select':
            catalog_file = args.cache / 'catalog.json'
            if not catalog_file.exists():
                if bucket is None:
                    parser.error('Selection needs a local catalog.json or --download to retrieve object metadata')
                save(catalog_file, official_catalog(bucket))
            ledger = select(bucket, json.loads(catalog_file.read_text()), prior, roots, args.cache / 'raw')
            validate(ledger, prior)
            save(args.ledger, ledger, immutable=True)
        else:
            ledger = json.loads(args.ledger.read_text())
            validate(ledger, prior)
            materialize(bucket, ledger, roots, args.cache / 'raw', args.cache / 'plan.json')


if __name__ == '__main__':
    main()
