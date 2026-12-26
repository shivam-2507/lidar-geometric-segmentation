"""Replay frozen hybrid candidates on matched, calibrated validation returns (CPU)."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter_ns

import numpy as np

from learned.predict import TorchRunner
from .cache import check_freeze
from .cohort import check_archive, read_cohort
from .predict import IDENTITY, digest, load_inputs, predict, settings


def paired_rows(rows, frames_per_segment):
    """Select evenly spaced timestamps per segment before looking at any scores."""
    segments = defaultdict(dict)
    for row in rows:
        if row['split'] != 'val':
            raise ValueError('Benchmark accepts validation rows only')
        returns = segments[row['segment']].setdefault(row['timestamp'], {})
        if row['return_index'] in returns:
            raise ValueError('Duplicate benchmark return')
        returns[row['return_index']] = row
    selected = []
    for segment in sorted(segments):
        frames = segments[segment]
        times = sorted(frames)
        if any(set(frame) != {1, 2} for frame in frames.values()):
            raise ValueError('Expected both TOP returns of each validation frame')
        count = len(times) if frames_per_segment == 0 else min(frames_per_segment, len(times))
        # Use the middle timestamp when only one frame per segment is requested.
        indices = [len(times) // 2] if count == 1 else np.linspace(0, len(times) - 1, count, dtype=int)
        for i in indices:
            selected.extend(frames[times[i]][r] for r in (1, 2))
    if not selected:
        raise ValueError('No complete validation frames')
    return selected


def decision_gate(logits, method, weight, threshold):
    """Count points whose ML-to-fused hard decision might cross the cutoff.

    A zero count certifies the *whole return* can skip geometry if the consumer
    needs only binary decisions. Scores and diagnostic outputs can still change.
    """
    if method not in ('binary', 'pca', 'height', 'rule') or weight == 0:
        return None
    upper = 1.0 if method == 'binary' else 0.25
    cutoff = np.log(threshold / (1 - threshold))
    crosses = ((logits - weight < cutoff) & (logits + upper * weight >= cutoff))
    return int(np.count_nonzero(crosses))


def percentiles(values):
    p50, p95 = np.percentile(values, [50, 95])
    return dict(p50_ms=float(p50), p95_ms=float(p95))


def worker(checkpoint, spec, candidate, rows, warmup_frames, repeats, threads):
    # The process starts via spawn, imports torch here and owns its runner.
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    params = settings(spec, candidate)
    runner = TorchRunner(checkpoint, 'cpu')
    trace = []
    frame_ms = []
    gate_counts = []
    try:
        for i in range(2 * warmup_frames):
            row = rows[i % len(rows)]
            sample = load_inputs(row['path'])
            check_archive(row, sample)
            predict(runner, sample, **params)
        replay_start = perf_counter_ns()
        for repeat in range(repeats):
            for first in range(0, len(rows), 2):
                # Trace bookkeeping and gate diagnostics are outside timing.
                # Time the frame directly around its two serial predictions.
                pair = []
                frame_start = perf_counter_ns()
                for row in rows[first:first + 2]:
                    start = perf_counter_ns()
                    sample = load_inputs(row['path'])
                    loaded = perf_counter_ns()
                    result = predict(runner, sample, **params)
                    end = perf_counter_ns()
                    pair.append((row, result, start, loaded, end))
                frame_ms.append((end - frame_start) / 1e6)
                for row, result, start, loaded, end in pair:
                    if tuple(result[k] for k in IDENTITY) != tuple(row[k] for k in IDENTITY):
                        raise ValueError('Benchmark result identity mismatch')
                    if len(result['road_prediction']) != row['valid_points']:
                        raise ValueError('Benchmark result point count mismatch')
                    trace.append(dict(repeat=repeat, **{k: row[k] for k in IDENTITY},
                                      points=row['valid_points'], geometry_executed=result['geometry_executed'],
                                      io_ms=(loaded-start)/1e6, predict_ms=(end-loaded)/1e6,
                                      total_ms=(end-start)/1e6))
                    if repeat == 0:
                        count = decision_gate(result['road_logit'], params['method'],
                                              params.get('weight', 1.0), params['threshold'])
                        if count is not None:
                            gate_counts.append(count)
                # Drop the paired full return outputs before timing the next frame.
                del pair, result, sample
        replay_seconds = (perf_counter_ns() - replay_start) / 1e9
    finally:
        runner.close()
    peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    gate = None
    if gate_counts:
        gate = dict(unique_returns=len(gate_counts), decision_only_skippable_returns=gate_counts.count(0),
                    possibly_changed_points=sum(gate_counts), total_points=sum(r['valid_points'] for r in rows))
    return dict(candidate=candidate, threshold=params['threshold'], weight=params.get('weight'),
                pid=os.getpid(), torch=str(torch.__version__), torch_threads=torch.get_num_threads(),
                torch_interop_threads=torch.get_num_interop_threads(),
                io=percentiles([t['io_ms'] for t in trace]),
                prediction=percentiles([t['predict_ms'] for t in trace]),
                return_end_to_end=percentiles([t['total_ms'] for t in trace]),
                serial_frame_end_to_end=percentiles(frame_ms), serial_frame_ms=frame_ms,
                replay_seconds=replay_seconds, completed_frames_per_second=len(frame_ms)/replay_seconds,
                peak_process_rss_bytes=int(peak_bytes), timed_geometry_calls=sum(t['geometry_executed'] for t in trace),
                timed_neural_calls=len(trace), bounded_decision_gate=gate, trace=trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--ledger', type=Path, default=Path('experiments/rtx5090/configs/hybrid/road-c16-cohort.json'))
    p.add_argument('--frozen', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--frames-per-segment', type=int, default=3, help='0 replays all validation frames')
    p.add_argument('--warmup-frames', type=int, default=2)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--methods', nargs='+', help='Subset of frozen candidates; always include tuned ml')
    args = p.parse_args()
    if min(args.frames_per_segment, args.warmup_frames) < 0 or min(args.repeats, args.threads) < 1:
        p.error('Invalid frame, thread or repeat count')
    cfg, groups = read_cohort(args.manifest, args.checkpoint, args.ledger)
    spec = check_freeze(args.frozen, args, cfg)
    methods = args.methods or list(spec['candidates'])
    if len(set(methods)) != len(methods) or 'ml' not in methods or set(methods) - spec['candidates'].keys():
        p.error('Choose unique frozen methods including ml')
    rows = paired_rows(groups['val'], args.frames_per_segment)
    # This also warms the selected archive bytes in the OS page cache before
    # the first candidate. Loading and decompressing input fields stays timed.
    for row in rows:
        if digest(row['path']) != row['sha256']:
            raise ValueError(f"Benchmark archive digest mismatch: {row['path']}")
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = str(args.threads)
    results = {}
    for method in methods:
        print(f'Replaying {method} on {len(rows)} validation returns × {args.repeats}', flush=True)
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as pool:
            results[method] = pool.submit(worker, args.checkpoint, spec, method, rows,
                                          args.warmup_frames, args.repeats, args.threads).result()
    baseline = results['ml']
    for result in results.values():
        result['delta_vs_ml'] = {
            stage: {key: value - baseline[stage][key] for key, value in result[stage].items()}
            for stage in ('prediction', 'return_end_to_end', 'serial_frame_end_to_end')}
        result['delta_vs_ml']['peak_process_rss_bytes'] = (
            result['peak_process_rss_bytes'] - baseline['peak_process_rss_bytes'])
    cpuinfo = Path('/proc/cpuinfo')
    cpu_model = platform.processor()
    if cpuinfo.exists():
        cpu_model = next((line.partition(':')[2].strip() for line in cpuinfo.read_text().splitlines()
                          if line.startswith('model name')), cpu_model)
    governor = Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')
    report = dict(schema_version=1, backend='PyTorch CPU float32', split='val', batch_size=1,
                  methods=methods, warmup_frames=args.warmup_frames, repeats=args.repeats,
                  frames_per_segment=args.frames_per_segment, unique_return_count=len(rows),
                  distinct_segments=len({r['segment'] for r in rows}),
                  input_archives=[dict(**{k: r[k] for k in IDENTITY}, sha256=r['sha256']) for r in rows],
                  checkpoint_sha256=cfg['checkpoint_sha256'], manifest_sha256=cfg['manifest_sha256'],
                  freeze_sha256=digest(args.frozen), ledger_sha256=digest(args.ledger),
                  benchmark_source_sha256=digest(__file__), inference_sources=spec['inference_sources'],
                  python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                  cpu_model=cpu_model, logical_cpu_count=os.cpu_count(), threads=args.threads,
                  cpu0_scaling_governor=governor.read_text().strip() if governor.exists() else None,
                  power_mode=None, cooling=None,
                  timing_boundary='Warm filesystem cache. load_inputs decompresses prepared NPZ inputs. '
                  'predict includes dense input construction, RangeNet, gather, any configured geometry, '
                  'fusion, scores and decisions. Excludes raw SDK conversion, model loading and serialization.',
                  memory_boundary='Fresh process lifetime RSS high-water in bytes per method, including '
                  'model load, warmup, two return outputs and measurement bookkeeping.',
                  gate_boundary='Analytical decision-only certificate on every unique measured validation '
                  'return. Positive weights only. Geometry was executed whenever enabled.',
                  results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
