"""Verify matched GPU replays and publish a compact report from the raw traces."""
import argparse
import json
from pathlib import Path

from .predict import digest


METHODS = ('ml', 'original', 'independent', 'paired', 'paired_indexed', 'context_calibrated',
           'context_calibrated_reuse', 'tile_suppression', 'tile_suppression_reuse')
FIELDS = ('method', 'spec', 'allocator_cap_gib', 'duration_seconds', 'frames', 'warmup_frames',
          'throughput_pairs_per_second', 'prepared_frame', 'torch_peak_allocated_bytes',
          'torch_peak_reserved_bytes', 'gpu_process_peak_observed_mib', 'gpu_process_samples',
          'gpu_process_requested_sampling_ms', 'within_observed_8gib', 'host_peak_rss_bytes',
          'profiler_sha256')


def read(path):
    return json.loads(path.read_text())


def summarize(folder):
    reference = read(folder / 'ml-0.json')
    shared = ('checkpoint_sha256', 'manifest_sha256', 'samples', 'config', 'gpu_and_power', 'cpu',
              'python', 'platform', 'numpy', 'torch', 'cuda', 'cudnn', 'batch_size', 'precision', 'tf32')
    report = {k:reference[k] for k in shared}
    report['source_sha256'] = dict(reference['source_sha256'])
    for filename in ('c16_100_context.py','c16_100_diagnostics.py','c16_100_performance_report.py'):
        path = Path(__file__).with_name(filename)
        report['source_sha256'][str(path.relative_to(Path.cwd()))] = digest(path)
    report['raw_root'] = str(folder)
    report['runs'] = {}
    report['preliminary_unrestricted_runs'] = {}
    outputs = {}
    for method in METHODS:
        for budget in (0,8):
            name = f'{method}-{budget}'
            path = folder / (name + '.json')
            if budget == 0 and method in ('ml', 'context_calibrated'):
                trial = read(path)
                report['preliminary_unrestricted_runs'][name] = {k:trial[k] for k in FIELDS}
                path = folder / 'isolated' / (name + '.json')
            raw = read(path)
            if (any(raw[k] != reference[k] for k in shared) or raw['method'] != method.removesuffix('_reuse')
                    or (raw['allocator_cap_gib'] or 0) != budget or raw['duration_seconds'] < 30
                    or raw['frames'] != len(raw['frame_latency_ms'])
                    or (budget and raw['within_observed_8gib'] is not True)):
                raise ValueError(f'Mismatched or incomplete replay: {name}')
            family = method.removesuffix('_reuse').removesuffix('_indexed')
            hashes = raw['output_sha256_by_pair']
            if len(hashes) != len(raw['samples'])//2 or outputs.setdefault(family, hashes) != hashes:
                raise ValueError(f'Mismatched point logits or masks: {name}')
            report['runs'][name] = dict(raw_file=str(path.relative_to(folder)), raw_sha256=digest(path),
                                        entrypoint='src.hybrid.c16_100_context' if method.endswith('_reuse')
                                        else 'src.hybrid.c16_100_profile', **{k:raw[k] for k in FIELDS})
    report['output_sha256_by_pair'] = outputs
    report['diagnostics'] = {}
    for key in ('equivalence','patchwork','stages','tile-profile'):
        path = folder / (key+'.json')
        d = read(path)
        if (d['samples'] != reference['samples'] or d['checkpoint_sha256'] != reference['checkpoint_sha256']
                or d['manifest_sha256'] != reference['manifest_sha256']):
            raise ValueError(f'Mismatched diagnostic inputs: {key}')
        report['diagnostics'][key] = dict(raw_sha256=digest(path),
            **{k:v for k,v in d.items() if k not in reference or k in ('command','profiler_sha256')})
    report['scope'] = ('Prepared pair resident in host memory to both point masks, including checks, '
        'scatter, two serial batch-one forwards, synchronous transfers, geometry, fusion and gather. '
        'No label access or feature cache. Fresh process per row. Replay RSS includes the 48 resident '
        'input frames. Peak process GPU memory sampled every 20 ms; PyTorch allocator peaks are exact. '
        '8 GiB caps the workstation allocator; power, RAM and latency on Jetson remain unmeasured.')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('runs/c16-100-hybrid/performance'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = summarize(args.raw)
    with args.output.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
