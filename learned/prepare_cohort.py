"""Prepare local calibrated Waymo TOP returns; repeat an identical command to resume."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from .prepare_plan import COMPONENTS, SPLITS, rank
from .targets import build_road_targets

KEYS = ('key.segment_context_name', 'key.frame_timestamp_micros', 'key.laser_name')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    content = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if path.is_file() and path.read_text() == content:
        return
    tmp = path.with_suffix('.tmp')
    tmp.write_text(content)
    tmp.replace(path)


def input_jobs(jobs_path):
    jobs_path = Path(jobs_path).resolve()
    jobs = json.loads(jobs_path.read_text())
    resolved, missing = [], []
    for i, job in enumerate(jobs, start=1):
        if job['split'] not in SPLITS:
            raise ValueError(f'Job {i} has invalid split')
        paths = {k: (jobs_path.parent / job[k]).resolve() for k in COMPONENTS}
        missing.extend(str(p) for p in paths.values() if not p.is_file())
        resolved.append((job, paths))
    if missing:
        raise ValueError('Missing Waymo components: ' + ', '.join(missing))
    if not resolved:
        raise ValueError('No Waymo jobs supplied')
    return resolved


def _key_rows(path, keys, timestamps=None):
    import pyarrow.dataset as ds
    dataset = ds.dataset(str(path), format='parquet')
    filt = ds.field(KEYS[2]) == 1 if KEYS[2] in keys else None
    if timestamps is not None:
        ts_filter = ds.field(KEYS[1]).isin(timestamps)
        filt = ts_filter if filt is None else filt & ts_filter
    rows = dataset.to_table(columns=list(keys), filter=filt).to_pylist()
    return [tuple(row[k] for k in keys) for row in rows], filt


def _payloads(path, keys, expected):
    """Read each sorted Parquet component once. Unordered files use unique keyed lookups."""
    import pyarrow as pa
    import pyarrow.dataset as ds
    from geometric.data_parser import matching_component_row

    timestamps = [key[1] for key in expected]
    found, filt = _key_rows(path, keys, timestamps)
    if sorted(found) != sorted(expected):
        raise ValueError(f'Missing, duplicate, or mismatched component keys in {path}')
    if found != expected:
        for key in expected:
            yield matching_component_row(path, dict(zip(keys, key)), keys)
        return
    scanner = ds.dataset(str(path), format='parquet').scanner(filter=filt, batch_size=1,
                    batch_readahead=0, fragment_readahead=0, use_threads=False)
    for batch in scanner.to_batches():
        for i in range(batch.num_rows):
            row = {}
            for name, column in zip(batch.schema.names, batch.columns):
                scalar = column[i]
                if scalar.is_valid and (pa.types.is_list(column.type) or pa.types.is_fixed_size_list(column.type)):
                    row[name] = scalar.values.to_numpy(zero_copy_only=False)
                else:
                    row[name] = scalar.as_py()
            yield row


def _plan(jobs, seed, max_frames):
    plan = {}
    for job, paths in jobs:
        keys, _ = _key_rows(paths['labels'], KEYS)
        segments = {key[0] for key in keys}
        if len(segments) != 1 or len(set(keys)) != len(keys):
            raise ValueError(f'Expected distinct labeled TOP frames for exactly one segment in {paths["labels"]}')
        segment = segments.pop()
        if segment in plan or job.get('segment', segment) != segment:
            raise ValueError(f'Duplicate, leaked or mismatched segment {segment}')
        if max_frames is not None:
            keys = sorted(keys, key=lambda k: rank(seed, segment, k[1]))[:max_frames]
        plan[segment] = dict(split=job['split'], timestamps=sorted(k[1] for k in keys),
                             sources={k: dict(path=str(p), sha256=file_sha256(p)) for k, p in paths.items()})
    return plan


def _archive(frame, lidar, key, ret):
    field = f'[LiDARComponent].range_image_return{ret}'
    raw = np.asarray(lidar[field + '.values'], np.float32).reshape(lidar[field + '.shape'])
    if raw.ndim != 3 or raw.shape[2] < 3:
        raise ValueError('Expected range, intensity, elongation channels')
    valid = raw[..., 0] > 0
    pixels = np.argwhere(valid)
    if not np.array_equal(pixels, frame['pixel_indices']) or not np.array_equal(valid, frame['valid_mask']):
        raise ValueError('Raw range and SDK pixel order disagree')
    points = np.asarray(frame['points'], np.float32)
    labels = np.asarray(frame['semantic_labels'])
    if points.shape != (len(pixels), 3) or not np.isfinite(points).all() or labels.shape != (len(pixels),):
        raise ValueError('Invalid points or semantic label alignment')
    if not frame['motion_compensated']:
        raise ValueError('TOP scans require both poses')
    features = raw[valid, :3]
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite measured feature at a valid pixel')
    targets, _ = build_road_targets(labels)
    sample = dict(points=points, pixel_indices=pixels.astype(np.int32), shape=np.array(valid.shape, np.int32),
                  range=features[:, 0], intensity=features[:, 1], elongation=features[:, 2],
                  semantic_labels=labels, segment=key[0], timestamp=key[1], laser=key[2],
                  return_index=ret, motion_compensated=True)
    stats = dict(shape=list(valid.shape), valid_points=len(pixels),
                 raw_semantic_counts={str(i): int(n) for i, n in enumerate(np.bincount(labels, minlength=23)) if n},
                 point_target_counts={str(i): int((targets == i).sum()) for i in (-1, 0, 1)})
    return sample, stats


def _relative_archive(key, ret):
    identifier = hashlib.sha256(json.dumps([*key, ret]).encode()).hexdigest()
    return Path('samples') / (identifier + '.npz')


def _restore(output, key, ret, split, sources):
    path = _relative_archive(key, ret)
    sidecar = (output / path).with_suffix('.json')
    if sidecar.exists() and (output / path).exists():
        row = json.loads(sidecar.read_text())
        expected = dict(segment=key[0], timestamp=key[1], laser=key[2], return_index=ret,
                        path=str(path), split=split, sources=sources)
        if any(row.get(k) != v for k, v in expected.items()) or row['sha256'] != file_sha256(output / path):
            raise ValueError(f'Prepared archive or provenance mismatch: {path}')
        return row
    return None


def _prepare_segment(output, segment, job, returns, decoder):
    from geometric.data_parser import matching_component_row
    sources = job['sources']
    paths = {k: Path(s['path']) for k, s in sources.items()}
    existing, pending = {}, {}
    for timestamp in job['timestamps']:
        key = (segment, timestamp, 1)
        for ret in returns:
            row = _restore(output, key, ret, job['split'], sources)
            if row is None:
                pending.setdefault(key, []).append(ret)
            else:
                existing[key, ret] = row
    if pending:
        keys = sorted(pending)
        calibration = matching_component_row(paths['calibration'], dict(zip(KEYS, keys[0])), (KEYS[0], KEYS[2]))
        with ExitStack() as stack:
            streams = {}
            for name in ('labels', 'lidar', 'lidar_pose', 'vehicle_pose'):
                lookup = KEYS[:2] if name == 'vehicle_pose' else KEYS
                stream = _payloads(paths[name], lookup, [key[:len(lookup)] for key in keys])
                stack.callback(stream.close)
                streams[name] = stream
            for key in keys:
                payload = {name: next(stream) for name, stream in streams.items()}
                for name, item in payload.items():
                    actual_keys = KEYS[:2] if name == 'vehicle_pose' else KEYS
                    if tuple(item[k] for k in actual_keys) != key[:len(actual_keys)]:
                        raise ValueError(f'{name} scanner returned an unexpected key')
                for ret in pending[key]:
                    frame = decoder(payload['lidar'], calibration, lidar_pose_row=payload['lidar_pose'],
                                    vehicle_pose_row=payload['vehicle_pose'], label_row=payload['labels'],
                                    return_index=ret)
                    arrays, stats = _archive(frame, payload['lidar'], key, ret)
                    path = _relative_archive(key, ret)
                    dest = output / path
                    temp = dest.with_suffix('.tmp')
                    with temp.open('wb') as fp:
                        np.savez(fp, **arrays)
                    temp.replace(dest)
                    row = dict(path=str(path), split=job['split'], segment=segment, timestamp=key[1],
                               laser=1, return_index=ret, sources=sources, sha256=file_sha256(dest), **stats)
                    write_json(dest.with_suffix('.json'), row)
                    existing[key, ret] = row
    return [existing[k] for k in sorted(existing)]


def prepare_jobs(jobs_path, output, returns=(1, 2), seed=42, max_frames_per_segment=None, decoder=None):
    returns = sorted(returns)
    if not returns or len(set(returns)) != len(returns) or any(r not in (1, 2) for r in returns):
        raise ValueError('Select one or both distinct LiDAR returns')
    if max_frames_per_segment is not None and max_frames_per_segment <= 0:
        raise ValueError('Frame limit must be positive')
    jobs = input_jobs(jobs_path)
    from geometric import data_parser
    software = {}
    for package in ('numpy', 'pyarrow', 'tensorflow', 'waymo-open-dataset-tf-2-12-0'):
        try:
            software[package] = version(package)
        except PackageNotFoundError:
            software[package] = None
    software['geometry_parser_sha256'] = file_sha256(data_parser.__file__)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = _plan(jobs, seed, max_frames_per_segment)
        state = dict(preparation_schema=2, seed=seed, returns=returns, max_frames_per_segment=max_frames_per_segment,
                     segments=plan, software=software)
        plan_file = output / 'preparation.json'
        if plan_file.exists():
            if json.loads(plan_file.read_text()) != state:
                raise ValueError('Inputs or selection changed; choose a new output directory')
        else:
            if any(p.name not in ('.prepare.lock', 'preparation.tmp') for p in output.iterdir()):
                raise ValueError('Refusing to mix preparation with an unrelated output directory')
            write_json(plan_file, state)
        (output / 'samples').mkdir(exist_ok=True)
        rows = []
        for segment, job in sorted(plan.items()):
            result = _prepare_segment(output, segment, job, returns, decoder or data_parser.convert_waymo_frame)
            rows.extend(result)
            print(f'{job["split"]} {segment}: {len(result)} prepared returns', flush=True)
        write_json(output / 'manifest.json', rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--returns', type=int, nargs='+', choices=(1, 2), default=[1, 2])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-frames-per-segment', type=int, help='Select at most N labeled timestamps per segment')
    args = p.parse_args()
    try:
        rows = prepare_jobs(args.jobs, args.output, args.returns, args.seed, args.max_frames_per_segment)
    except ValueError as exc:
        p.error(str(exc))
    print(f'Prepared {len(rows)} returns from {len({r["segment"] for r in rows})} segments in {args.output}')


if __name__ == '__main__':
    main()
