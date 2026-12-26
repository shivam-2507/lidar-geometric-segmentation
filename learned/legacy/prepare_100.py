"""Build and validate motion-compensated train and validation archives from a frozen plan."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import shutil

import numpy as np

from ..config import ModelConfig
from ..predict import load_sample
from ..prepare_cohort import KEYS, _key_rows, _prepare_segment, _relative_archive, file_sha256, write_json
from ..prepare_plan import COMPONENTS, rank
from ..preprocessing import prepare_input, prepare_target
from ..targets import build_road_targets

CONFIG = ModelConfig(height=64, width=2650)
DISTANCES = ('0-20', '20-40', '40-60', '60+')
ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / 'experiments/rtx5090/configs/hybrid/release-scenes.json'
FROZEN = ROOT / 'experiments/rtx5090/configs/experiments/road-100-cohort.json'


def validate_plan(plan, ledger, *, train_count=100):
    """Check role integrity before touching any source component."""
    jobs = plan['segments']
    if plan['seed'] != 42 or not jobs:
        raise ValueError('Expected seed 42 and at least one preparation job')
    train = {s for s, job in jobs.items() if job['split'] == 'train'}
    val = {s for s, job in jobs.items() if job['split'] == 'val'}
    dev, final = set(plan['development_test']), set(plan['final'])
    if len(dev) != len(plan['development_test']) or len(final) != len(plan['final']):
        raise ValueError('Duplicate held-out segment')
    if set(jobs) != train | val or len(train) > train_count or not train:
        raise ValueError(f'Expected train and validation jobs with 1 to {train_count} training segments')
    if not val <= set(ledger['val']) or dev != set(ledger['test']):
        raise ValueError('Validation or development-test assignments differ from the historical ledger')
    historical = set(ledger['previous_exposures']) | set(ledger['final']) | set(plan['previously_inspected'])
    forbidden_train = set(ledger['val'] + ledger['test'] + ledger['final']) | (historical - set(ledger['train']))
    if train & forbidden_train or set(jobs) & (dev | final) or final & (historical | dev):
        raise ValueError('Segment leakage involving a training or held-out segment')
    for segment, job in jobs.items():
        times = job['timestamps']
        if (set(job['sources']) != set(COMPONENTS) or len(times) != 16 or
                any(type(t) is not int for t in times) or times != sorted(set(times))):
            raise ValueError(f'Expected five components and sixteen distinct ordered timestamps for {segment}')
    return (len(train) == train_count and val == set(ledger['val']) and len(final) == 2
            and set(plan.get('final_timestamps', {})) == final)


def verify_frozen_plan(plan, frozen, *, allow_unreserved=False):
    """Match any resolved jobs to the portable ledger without accessing scan or label files."""
    if (frozen['bucket'] != 'waymo_open_dataset_v_2_0_1' or plan['seed'] != frozen['seed'] or
            set(plan['previously_inspected']) != set(frozen['previously_inspected']) or
            set(plan['development_test']) != set(frozen['development_test'])):
        raise ValueError('Source dataset, seed or historical exposures differ from published cohort')
    if plan['final'] or not allow_unreserved:
        if set(plan['final']) != set(frozen['final']) or plan.get('final_objects') != frozen['final_objects']:
            raise ValueError('Final reservation or object identities differ from published cohort')
    if 'final_timestamps' in plan and plan['final_timestamps'] != frozen['final_timestamps']:
        raise ValueError('Final timestamp reservation differs from published cohort')
    for s, job in plan['segments'].items():
        if s not in frozen[job['split']] or job['timestamps'] != frozen['timestamps'][s]:
            raise ValueError(f'Split or timestamps differ from published cohort for {s}')
        if set(job['sources']) != set(frozen['objects'][s]):
            raise ValueError(f'Component inventory differs from published cohort for {s}')
        for part, source in job['sources'].items():
            expected = Path(frozen['objects'][s][part]['name']).parts
            if Path(source['path']).parts[-len(expected):] != expected:
                raise ValueError(f'{part} path does not identify the published source object for {s}')


def verify_sources(segment, job, seed, objects=None):
    from .discover_100 import checked_crc
    for name, source in job['sources'].items():
        if objects is not None and not checked_crc(Path(source['path']), objects[name]):
            raise ValueError(f'Raw {name} differs from the published GCS object size or CRC32C for {segment}')
        if file_sha256(source['path']) != source['sha256']:
            raise ValueError(f'Raw {name} digest differs from plan for {segment}')
    keys, _ = _key_rows(job['sources']['labels']['path'], KEYS)
    if any(k[0] != segment or k[2] != 1 for k in keys) or len(set(keys)) != len(keys):
        raise ValueError(f'Mismatched or duplicate TOP label keys for {segment}')
    selected = sorted(k[1] for k in sorted(keys, key=lambda k: rank(seed, segment, k[1]))[:16])
    if selected != job['timestamps']:
        raise ValueError(f'Timestamps do not reproduce the frozen selection for {segment}')


def counts(target):
    return dict(positive=int(np.count_nonzero(target == 1)), negative=int(np.count_nonzero(target == 0)),
                ignored=int(np.count_nonzero(target == -1)))


def check_archive(output, row):
    sample = load_sample(output / row['path'])
    for key in ('segment', 'timestamp', 'laser', 'return_index'):
        if sample[key].shape != () or sample[key].item() != row[key]:
            raise ValueError(f'Archive {key} does not match the manifest: {row["path"]}')
    if (row['laser'] != 1 or row['return_index'] not in (1, 2) or
            sample['motion_compensated'].item() is not True or
            sample['points'].dtype != np.float32 or sample['pixel_indices'].dtype != np.int32):
        raise ValueError(f'Unexpected prepared metadata or dtype: {row["path"]}')
    image = prepare_input(sample, CONFIG)
    target = prepare_target(sample, CONFIG)
    xyz, pixels = sample['points'], sample['pixel_indices']
    r, c = pixels.T
    point_target, _ = build_road_targets(sample['semantic_labels'])
    if (not np.array_equal(image[:3, r, c].T, xyz / CONFIG.xyz_scale) or
            not np.all(image[3, r, c] == 1) or np.count_nonzero(image[3]) != len(pixels) or
            not np.array_equal(target[r, c], point_target) or not np.all(target[image[3] == 0] == -1)):
        raise ValueError(f'Input or target pixel alignment mismatch: {row["path"]}')
    for key in ('range', 'intensity', 'elongation'):
        values = sample[key]
        if values.dtype != np.float32 or values.shape != (len(xyz),) or not np.isfinite(values).all():
            raise ValueError(f'Invalid measured {key}: {row["path"]}')
    if (np.any(sample['range'] <= 0) or row['valid_points'] != len(xyz) or
            row['shape'] != list(target.shape)):
        raise ValueError(f'Invalid range mask or point count: {row["path"]}')
    ids, frequencies = np.unique(sample['semantic_labels'], return_counts=True)
    if row['raw_semantic_counts'] != {str(i): int(n) for i, n in zip(ids, frequencies)}:
        raise ValueError(f'Semantic histogram disagrees with the archive: {row["path"]}')
    labels = counts(point_target)
    if row['point_target_counts'] != {'1': labels['positive'], '0': labels['negative'], '-1': labels['ignored']}:
        raise ValueError(f'Point target counts disagree with the archive: {row["path"]}')
    radius_bin = np.searchsorted((20, 40, 60), np.hypot(xyz[:, 0], xyz[:, 1]), side='right')
    return dict(valid_points=len(xyz), invalid_pixels=target.size-len(xyz), labels=labels,
                by_distance={name: counts(point_target[radius_bin == i]) for i, name in enumerate(DISTANCES)},
                archive_bytes=(output / row['path']).stat().st_size)


def process_job(output, segment, job):
    from geometric.data_parser import convert_waymo_frame
    rows = _prepare_segment(output, segment, job, [1, 2], convert_waymo_frame)
    stats = [check_archive(output, row) for row in rows]
    if len(rows) != 2 * len(job['timestamps']):
        raise ValueError(f'Incomplete return pairs for {segment}')
    return rows, stats


def available_ram():
    """Account for both host availability and Linux cgroup-v2 ancestor limits."""
    with Path('/proc/meminfo').open() as mem:
        available = next(int(line.split()[1]) * 1024 for line in mem if line.startswith('MemAvailable:'))
    root = Path('/sys/fs/cgroup')
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            path = root / line[3:].lstrip('/')
            while path.is_relative_to(root):
                limit = path / 'memory.max'
                if limit.is_file() and limit.read_text().strip() != 'max':
                    available = min(available, int(limit.read_text()) - int((path / 'memory.current').read_text()))
                path = path.parent
    return available


def summarize(pairs):
    groups = {}
    anomalies = []
    for row, stat in pairs:
        for label in [row['split'], f'{row["split"]}/return{row["return_index"]}']:
            group = groups.setdefault(label, dict(segments=set(), timestamps=set(), totals=Counter(),
                                                  labels=Counter(), by_distance={k: Counter() for k in DISTANCES}))
            group['segments'].add(row['segment'])
            group['timestamps'].add((row['segment'], row['timestamp']))
            group['totals'].update({key: stat[key] for key in ('valid_points', 'invalid_pixels', 'archive_bytes')})
            group['totals']['samples'] += 1
            group['labels'].update(stat['labels'])
            for name in DISTANCES:
                group['by_distance'][name].update(stat['by_distance'][name])
        flags = []
        if stat['valid_points'] < CONFIG.height * CONFIG.width * 0.01:
            flags.append('under_1_percent_valid_pixels')
        if not stat['labels']['positive'] + stat['labels']['negative']:
            flags.append('no_supervision')
        if not stat['labels']['positive']:
            flags.append('no_road_points')
        if flags:
            anomalies.append(dict(segment=row['segment'], timestamp=row['timestamp'],
                                  return_index=row['return_index'], flags=flags))
    for group in groups.values():
        group['segments'] = len(group['segments'])
        group['timestamps'] = len(group['timestamps'])
        for bucket in [group['labels'], *group['by_distance'].values()]:
            labeled = bucket['positive'] + bucket['negative']
            bucket['road_fraction_labeled'] = bucket['positive']/labeled if labeled else None
    return dict(groups=groups, anomalies=anomalies, sample_bytes=sum(s['archive_bytes'] for _, s in pairs))


def batches(output, jobs, workers):
    if workers == 1:
        for segment, job in jobs.items():
            yield segment, process_job(output, segment, job)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(process_job, output, s, job): s for s, job in jobs.items()}
        for future in as_completed(futures):
            yield futures[future], future.result()


def _identity(plan):
    from geometric import data_parser
    from .. import prepare_cohort, preprocessing, targets
    return dict(schema=1, seed=plan['seed'],
                software={p: version(p) for p in ('numpy', 'pyarrow', 'tensorflow', 'waymo-open-dataset-tf-2-12-0')},
                source_sha256={Path(m.__file__).name: file_sha256(m.__file__)
                               for m in (data_parser, prepare_cohort, preprocessing, targets)})


def cohort_path(train_count):
    if train_count == 798:
        return ROOT / 'experiments/rtx5090/configs/experiments/road-798-cohort.json'
    if train_count != 100:
        raise ValueError('Unsupported cohort')
    return FROZEN


def prepare(plan_path, output, workers, *, train_count=100):
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    frozen_bytes = plan_path.read_bytes()
    plan = json.loads(frozen_bytes)
    prior = json.loads(LEDGER.read_text())
    complete = validate_plan(plan, prior, train_count=train_count)
    ledger_bytes = cohort_path(train_count).read_bytes()
    frozen = json.loads(ledger_bytes)
    initial_local_subset = set(plan['segments']) <= set(prior['train'] + prior['val'])
    verify_frozen_plan(plan, frozen, allow_unreserved=initial_local_subset)
    complete = complete and 'final_timestamps' in plan
    ram = available_ram()
    # Conservative Linux workstation allowance for TF/Arrow decoding, with 2 GiB left for other tasks.
    if workers < 1 or (workers > 1 and (workers*4 + 2)*2**30 > ram):
        raise ValueError(f'Insufficient available RAM for requested workers={workers}: {ram} bytes')
    print(f'CPU workers={workers}, available RAM={ram/2**30:.1f} GiB', flush=True)
    jobs = plan['segments']
    for segment, job in jobs.items():
        verify_sources(segment, job, plan['seed'], frozen['objects'][segment])
    output.mkdir(parents=True, exist_ok=True)
    state = output / 'preparation-state.json'
    allowed_initial = {'.road-100.lock', 'preparation-state.tmp'}
    if not state.exists() and any(p.name not in allowed_initial for p in output.iterdir()):
        raise ValueError('Choose an empty directory for new preparation')
    with (output / '.road-100.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # An evolving local inventory may append jobs. Retain every previous identity, source and reservation.
        identity = _identity(plan)
        if state.is_file():
            prior = json.loads(state.read_text())
            if (prior['identity'] != identity or
                    any(jobs.get(s) != job for s, job in prior['jobs'].items()) or
                    not set(prior['final']).issubset(plan['final'])):
                raise ValueError('Previously bound jobs, final reservations or decoder changed. Use a new directory.')
        elif any(p.name not in allowed_initial for p in output.iterdir()):
            raise ValueError('Choose an empty directory for new preparation')
        write_json(state, dict(identity=identity, jobs=jobs, final=plan['final']))
        (output / 'samples').mkdir(exist_ok=True)
        train = sorted((s for s in jobs if jobs[s]['split'] == 'train'), key=lambda s: rank(42, 'pilot', s))
        pilot = {s: dict(jobs[s], timestamps=[jobs[s]['timestamps'][0], jobs[s]['timestamps'][-1]]) for s in train[:2]}
        pilot_pairs = []
        for s, (rows, stats) in batches(output, pilot, 1):
            pilot_pairs.extend(zip(rows, stats))
        pilot_stats = summarize(pilot_pairs)
        pilot_targets = pilot_stats['groups']['train']['labels']
        if not pilot_targets['positive'] + pilot_targets['negative']:
            raise ValueError('Pilot has no usable road-v1 supervision')
        n_planned = sum(2 * len(job['timestamps']) for job in jobs.values())
        mean_bytes = pilot_stats['sample_bytes'] / len(pilot_pairs)
        missing = sum(not (output / _relative_archive((s, t, 1), ret)).is_file()
                      for s, job in jobs.items() for t in job['timestamps'] for ret in (1, 2))
        estimate = int(missing * mean_bytes * 1.25)
        disk = shutil.disk_usage(output).free
        write_json(output / 'pilot.json', dict(samples=[{k: r[k] for k in ('segment', 'timestamp', 'return_index', 'sha256')}
                                                       for r, _ in pilot_pairs], **pilot_stats,
                                                planned_samples=n_planned, estimated_training_bytes=int(train_count*32*mean_bytes),
                                                estimated_remaining_bytes_with_25pct_margin=estimate, free_bytes=disk))
        print(f'Validated {len(pilot_pairs)} pilot samples. Estimated remaining space with 25% margin '
              f'{estimate/2**30:.2f} GiB; free {disk/2**30:.2f} GiB.', flush=True)
        if estimate > disk:
            raise ValueError('Insufficient free disk space according to the measured pilot')
        if workers > 1 and (workers*4 + 2)*2**30 > available_ram():
            raise ValueError('Post-pilot available RAM is insufficient for requested parallel workers')
        pairs = []
        for s, (rows, stats) in batches(output, jobs, workers):
            if not any(st['labels']['positive'] + st['labels']['negative'] for st in stats):
                raise ValueError(f'No usable road-v1 supervision in segment {s}')
            pairs.extend(zip(rows, stats))
            print(f'{len(pairs):4d}/{n_planned} verified returns ({jobs[s]["split"]} {s})', flush=True)
        pairs.sort(key=lambda pair: (pair[0]['split'], pair[0]['segment'], pair[0]['timestamp'], pair[0]['return_index']))
        rows = [r for r, _ in pairs]
        manifest = output / ('manifest.json' if complete else 'partial-manifest.json')
        write_json(manifest, rows)
        # Count allocated filesystem blocks for archives and indexes. Exclude the report being written.
        allocated = (output.stat().st_blocks + sum(path.stat().st_blocks for path in output.rglob('*')
                                                   if path != output / 'dataset-summary.json')) * 512
        summary = dict(complete=complete, manifest=manifest.name, manifest_sha256=file_sha256(manifest),
                       plan_sha256=hashlib.sha256(frozen_bytes).hexdigest(),
                       cohort_sha256=hashlib.sha256(ledger_bytes).hexdigest(),
                       allocated_dataset_bytes_excluding_summary=allocated, **summarize(pairs))
        write_json(output / 'dataset-summary.json', summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segments', type=int, choices=(100, 798), default=100)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=1, help='CPU-only segment workers (default 1)')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS'):
        os.environ[name] = '1'
    cache = Path(f'.cache/road-{args.segments}')
    args.output = args.output or cache / 'prepared'
    result = prepare(args.plan or cache / 'plan.json', args.output, args.workers, train_count=args.segments)
    print(f'Published {result["manifest"]} and dataset-summary.json in {args.output}')


if __name__ == '__main__':
    main()
