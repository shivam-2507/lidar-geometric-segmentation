"""Materialize only the reserved final scenes after the two checkpoints have been frozen."""
import argparse
import json
from pathlib import Path

from .discover_100 import BUCKET, CACHE, ROOTS, resolve, save, selected_times
from ..prepare_cohort import file_sha256, prepare_jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=CACHE / 'plan.json')
    p.add_argument('--freeze', type=Path, default=Path('runs/road-c16-100/freeze.json'))
    p.add_argument('--candidate', type=Path, default=Path('runs/road-c16-100/best.pt'))
    p.add_argument('--root', type=Path, action='append')
    p.add_argument('--cache', type=Path, default=CACHE)
    p.add_argument('--download', action='store_true')
    args = p.parse_args()
    frozen, plan = [json.loads(path.read_text()) for path in (args.freeze, args.plan)]
    final = frozen['final']
    prior = json.loads(Path('experiments/rtx5090/configs/hybrid/release-scenes.json').read_text())
    exposed = set(plan['segments']).union(prior['previous_exposures'], prior['final'])
    baseline = json.loads(Path('experiments/rtx5090/configs/hybrid/retrained-c16-rule.json').read_text())['checkpoint_sha256']
    if (frozen['baseline_sha256'] != baseline or frozen['policy'] != 'road-v1'
            or frozen['thresholds'] != [0.5, 0.5] or frozen['second_input'] != 'independent'
            or frozen['plan_sha256'] != file_sha256(args.plan)
            or frozen['candidate_sha256'] != file_sha256(args.candidate)
            or frozen['final_timestamps'] != plan['final_timestamps']
            or final != plan['final'] or len(final) != 2 or len(set(final)) != 2
            or set(final) & exposed or set(final) != set(plan['final_objects'])):
        raise ValueError('Check the checkpoint freeze and reserved final object identities')
    bucket = None
    if args.download:
        from google.cloud import storage
        bucket = storage.Client(project='waymo-open-dataset').bucket(BUCKET)
    jobs = []
    for segment in final:
        job = dict(segment=segment, split='test')
        for key, obj in plan['final_objects'][segment].items():
            job[key] = str(resolve(bucket, obj, args.root or ROOTS, args.cache / 'raw'))
        if selected_times(Path(job['labels']), segment) != frozen['final_timestamps'][segment]:
            raise ValueError(f'Final timestamp reservation mismatch for {segment}')
        jobs.append(job)
    jobs_path = args.cache / 'final-jobs.json'
    save(jobs_path, jobs, immutable=True)
    rows = prepare_jobs(jobs_path, args.cache / 'final', seed=42, max_frames_per_segment=16)
    reserved = {(s, t, r) for s in final for t in frozen['final_timestamps'][s] for r in (1, 2)}
    if len(rows) != 64 or {(r['segment'], r['timestamp'], r['return_index']) for r in rows} != reserved:
        raise ValueError('Expected both physical returns for each reserved timestamp')
    dest = args.cache / 'final'
    save(dest / 'final-receipt.json', dict(freeze_sha256=file_sha256(args.freeze),
         manifest_sha256=file_sha256(dest / 'manifest.json')), immutable=True)
    print(f'Prepared {len(rows)} returns for the frozen comparison.')


if __name__ == '__main__':
    main()
