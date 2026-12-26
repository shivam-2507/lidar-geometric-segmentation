"""Prepare existing local Waymo components; never downloads data.

Jobs JSON: list of {split, lidar, labels, calibration, lidar_pose, vehicle_pose}.
Paths are relative to the jobs file. TOP only, paired motion compensation required.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--returns', type=int, nargs='+', choices=(1, 2), default=[1, 2])
    args = parser.parse_args()
    jobs_path = Path(args.jobs).resolve()
    jobs = json.loads(jobs_path.read_text())
    input_jobs = []
    missing_inputs = []
    components = ('lidar', 'labels', 'calibration', 'lidar_pose', 'vehicle_pose')
    for job_number, job in enumerate(jobs, start=1):
        split = job['split']
        if split not in ('train', 'val', 'test'):
            parser.error(f'Job {job_number} has invalid split {split!r}')
        paths = {key: (jobs_path.parent / job[key]).resolve() for key in components}
        input_jobs.append((split, paths))
        for key, path in paths.items():
            if not path.exists():
                missing_inputs.append(f'  Job {job_number} ({split}), {key}: {path}')
    if missing_inputs:
        parser.error(f'Missing Waymo components in {jobs_path}. '
                     'Set these entries to existing local Parquet paths.\n'
                     + '\n'.join(missing_inputs))

    import pyarrow.dataset as ds
    from geometric.data_parser import matching_component_row, convert_waymo_frame, FRAME_KEYS, SEGMENT_KEY
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest, assignments, identities = [], {}, set()
    for split, paths in input_jobs:
        # Iterate labeled frames only; don't expand a full segment into RAM.
        scanner = ds.dataset(str(paths['labels']), format='parquet').scanner(
            filter=ds.field('key.laser_name') == 1, batch_size=1)
        for batch in scanner.to_batches():
            for label in batch.to_pylist():
                segment = label[SEGMENT_KEY]
                if assignments.setdefault(segment, split) != split:
                    raise ValueError(f'Segment leakage: {segment}')
                lidar = matching_component_row(paths['lidar'], label, FRAME_KEYS)
                calibration = matching_component_row(paths['calibration'], label, (SEGMENT_KEY, FRAME_KEYS[2]))
                pose = matching_component_row(paths['lidar_pose'], label, FRAME_KEYS)
                vehicle = matching_component_row(paths['vehicle_pose'], label, FRAME_KEYS[:2])
                for return_index in args.returns:
                    identity = tuple(label[k] for k in FRAME_KEYS) + (return_index,)
                    if identity in identities:
                        raise ValueError('Duplicate frame/laser/return in preparation jobs')
                    identities.add(identity)
                    frame = convert_waymo_frame(lidar, calibration, lidar_pose_row=pose,
                        vehicle_pose_row=vehicle, label_row=label, return_index=return_index)
                    path = f'{len(manifest):08d}.npz'
                    np.savez(output / path, points=frame['points'].astype(np.float32),
                        pixel_indices=frame['pixel_indices'].astype(np.int32),
                        shape=np.asarray(frame['valid_mask'].shape, dtype=np.int32),
                        semantic_labels=frame['semantic_labels'], segment=segment,
                        timestamp=label[FRAME_KEYS[1]], laser=label[FRAME_KEYS[2]],
                        return_index=return_index, motion_compensated=True)
                    manifest.append(dict(path=path, segment=segment, split=split))
    if not manifest:
        raise ValueError('No labeled TOP frames found')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Prepared {len(manifest)} return samples in {output}')


if __name__ == '__main__':
    main()
