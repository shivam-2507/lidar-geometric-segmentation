"""Matched serial RTX replay from paired TOP archives to point-aligned road masks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from learned.predict import TorchRunner
from learned.splits import load_manifest
from geometric.region_growing import VoxelUF
from .benchmark import paired_rows
from .cohort import check_archive
from .fusion import decisions
from .paired_return import predict_pair, read_spec
from .predict import IDENTITY, digest, load_inputs, read_freeze


def percentiles(times):
    return {f'p{p}_ms': float(np.percentile(times, p)) for p in (50, 95, 99)}


def smi(*options):
    return subprocess.check_output(['nvidia-smi', *options], text=True, timeout=10).strip()


def process_gpu_mib():
    rows = smi('--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits')
    for row in rows.splitlines():
        pid, memory = row.split(', ')
        if pid == str(os.getpid()) and memory.isdecimal():
            return int(memory)
    return None


def window_summary(frame_times, completed_s, elapsed_s):
    """Latency of frames completed in the first and last 30 s of timed replay."""
    times = np.asarray(frame_times)
    ends = np.asarray(completed_s)
    summary = {}
    for name, mask in [('first', ends <= 30), ('last', ends > elapsed_s - 30)]:
        window = times[mask]
        summary[name] = dict(frames=len(window), archive_to_masks=percentiles(window) if len(window) else None)
    return summary


def worker(checkpoint, spec, rows, method, cap, warmup, repeats, min_seconds=0):
    """Each worker has an independent CUDA context, allocator and lifetime RSS."""
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    device = torch.cuda.get_device_properties(0)
    limit = int(cap * 2**30)
    if cap:
        if limit > device.total_memory:
            raise ValueError('Requested allocator cap exceeds physical device memory')
        torch.cuda.set_per_process_memory_fraction(limit / device.total_memory, 0)
    runner = TorchRunner(checkpoint, 'cuda')
    frame_times, io_times, compute_times = [], [], []
    checksums, completed_s = [], []
    # Replacing the class method only in this isolated worker exercises the
    # retained Python traversal with exactly the same production prediction code.
    backend = (patch.object(VoxelUF, 'group_voxels', VoxelUF.group_voxels_reference)
               if method == 'rule-reference' else nullcontext())
    try:
        with backend:
            for i in range(warmup):
                j = 2 * i % len(rows)
                samples = [load_inputs(r['path']) for r in rows[j:j+2]]
                scores = predict_pair(runner, *samples, spec)
                for score, threshold in zip(scores, spec['thresholds']):
                    decisions(score, threshold)
            warm_gpu_mib = process_gpu_mib()
            replay_start = perf_counter_ns()
            repeat = 0
            seconds = 0.0
            while repeat < repeats or seconds < min_seconds:
                for j in range(0, len(rows), 2):
                    pair = rows[j:j+2]
                    start = perf_counter_ns()
                    samples = [load_inputs(r['path']) for r in pair]
                    loaded = perf_counter_ns()
                    scores = predict_pair(runner, *samples, spec)
                    masks = [decisions(x, t) for x, t in zip(scores, spec['thresholds'])]
                    end = perf_counter_ns()
                    io_times.append((loaded - start) / 1e6)
                    compute_times.append((end - loaded) / 1e6)
                    frame_times.append((end - start) / 1e6)
                    if min_seconds:
                        completed_s.append((end - replay_start) / 1e9)
                    if repeat == 0:
                        checksum = hashlib.sha256()
                        for r, s, score, mask in zip(pair, samples, scores, masks):
                            check_archive(r, s)
                            if mask.shape != (r['valid_points'],):
                                raise ValueError('Output point count differs from manifest')
                            checksum.update(score.tobytes())
                            checksum.update(mask.tobytes())
                        checksums.append(checksum.hexdigest())
                    del scores, masks, samples
                repeat += 1
                seconds = (perf_counter_ns() - replay_start) / 1e9
            end_gpu_mib = process_gpu_mib()
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
    finally:
        runner.close()
    observed = [x for x in (warm_gpu_mib, end_gpu_mib) if x is not None]
    timing_trace = (dict(completion_windows_30s=window_summary(frame_times, completed_s, seconds))
                    if min_seconds else dict(archive_to_masks_ms=frame_times))
    return dict(
        method=method, second_input=spec['second_input'], weights=spec['weights'],
        thresholds=spec['thresholds'], frames=len(frame_times), repeats=repeat, min_seconds=min_seconds,
        gpu=device.name, gpu_total_bytes=device.total_memory, allocator_cap_bytes=limit or None,
        torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        io=percentiles(io_times), prepared_frame=percentiles(compute_times),
        archive_to_masks=percentiles(frame_times), **timing_trace,
        duration_s=seconds, completed_frames_per_second=len(frame_times)/seconds,
        output_sha256_per_frame=checksums,
        process_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        torch_peak_allocated_bytes=allocated, torch_peak_reserved_bytes=reserved,
        process_gpu_mib_after_warmup=warm_gpu_mib, process_gpu_mib_after_replay=end_gpu_mib,
        observed_within_budget=(bool(reserved <= limit and max(observed)*2**20 <= limit)
                                if cap and observed else None))


def validation_rows(manifest, expected_hash, archives=None):
    rows = [r for r in load_manifest(manifest) if r['split'] == 'val']
    if any(r['laser'] != 1 for r in rows):
        raise ValueError('Expected only prepared TOP validation returns')
    if archives is None:
        if digest(manifest) != expected_hash:
            raise ValueError('Rebuilt validation manifest requires --archives')
    else:
        expected = json.loads(Path(archives).read_text())['val']
        observed = sorted([r['segment'], r['timestamp'], r['return_index'], r['sha256']] for r in rows)
        if observed != sorted(expected):
            raise ValueError('Validation scan identities or digests differ from the archive ledger')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--archives', type=Path, help='Pinned validation identities and digests for relocated manifests')
    p.add_argument('--frozen', type=Path, required=True, help='Transferred fixed rule')
    p.add_argument('--paired', type=Path, help='Validation-selected paired configuration')
    p.add_argument('--paired-ml', type=Path, help='Validation-selected contextual ML comparator')
    p.add_argument('--methods', nargs='+', choices=('ml', 'rule-reference', 'rule', 'paired', 'paired-ml'),
                   default=['ml', 'rule-reference', 'rule'])
    p.add_argument('--budgets', type=float, nargs='+', default=[0, 8], help='Allocator GiB; 0 is unrestricted')
    p.add_argument('--warmup-frames', type=int, default=4)
    p.add_argument('--frames-per-segment', type=int, default=0, help='0 uses every validation frame')
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--min-seconds', type=float, default=0, help='Complete whole cohort passes until this duration is met')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if (a.repeats < 1 or a.warmup_frames < 1 or a.frames_per_segment < 0
            or not np.isfinite(a.min_seconds) or a.min_seconds < 0
            or any(not np.isfinite(b) or b < 0 for b in a.budgets)
            or len(set(a.methods)) != len(a.methods) or len(set(a.budgets)) != len(a.budgets)):
        p.error('Invalid or duplicate replay settings')
    if a.output.exists():
        p.error('Choose a new report path')
    spec = read_freeze(a.frozen, a.checkpoint)
    manifest_hash = digest(a.manifest)
    configs = {}
    for method in a.methods:
        if method.startswith('paired'):
            path = a.paired if method == 'paired' else a.paired_ml
            if not path:
                p.error(f'Missing frozen settings for {method}')
            cfg = read_spec(path, a.checkpoint)
            if cfg.get('manifest_sha256') != spec['manifest_sha256']:
                raise ValueError('Paired settings belong to another cohort')
            configs[method] = cfg
        else:
            candidate = spec['candidates']['ml' if method == 'ml' else 'rule']
            weight = 0 if method == 'ml' else candidate['weight']
            configs[method] = dict(second_input='independent', geometry=spec['geometry'],
                                   weights=[weight]*2, thresholds=[candidate['threshold']]*2)
    rows = paired_rows(validation_rows(a.manifest, spec['manifest_sha256'], a.archives), a.frames_per_segment)
    for r in rows:
        if digest(r['path']) != r['sha256']:
            raise ValueError('Archive digest mismatch')
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[var] = '1'
    deps = [Path(__file__), Path(__file__).with_name('geometry.py'), Path(__file__).with_name('fusion.py'),
            Path(__file__).with_name('predict.py'), Path(__file__).with_name('paired_return.py')]
    root = Path(__file__).resolve().parents[1]
    deps.extend(root / name for name in ('geometric/optimized_regions.py', 'geometric/region_growing.py',
                                       'learned/preprocessing.py', 'learned/model.py',
                                       'learned/predict.py', 'learned/config.py', 'learned/train.py'))
    report = dict(
        schema=1, command=sys.argv[1:], python=platform.python_version(), numpy=np.__version__,
        platform=platform.platform(), cpu=next((s.split(':', 1)[1].strip() for s in
            Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')), None),
        gpu_and_power_limit=smi('--query-gpu=name,uuid,driver_version,power.limit,persistence_mode',
                                '--format=csv'), checkpoint_sha256=digest(a.checkpoint),
        manifest_sha256=manifest_hash, freeze_sha256=digest(a.frozen),
        archive_ledger_sha256=digest(a.archives) if a.archives else None,
        paired_freeze_sha256=digest(a.paired) if a.paired else None,
        paired_ml_freeze_sha256=digest(a.paired_ml) if a.paired_ml else None,
        source_sha256={str(path.resolve().relative_to(root)): digest(path) for path in deps},
        batch_size=1, cudnn_allow_tf32=False, precision='FP32', split='val', warmup_frames=a.warmup_frames,
        samples=[{k: r[k] for k in (*IDENTITY, 'sha256', 'valid_points')} for r in rows],
        boundary='Wall clock from warm-cache paired NPZ input loading to both dense-to-point masks. '
                 'Prepared-frame timing starts immediately after loading both archives. Includes synchronous '
                 'host/device transfers, model execution, CPU geometry, fusion and point reconstruction. '
                 'Excludes raw Waymo conversion, queues, output serialization, model loading and warmup.',
        memory='Fresh Linux process per replay. Torch allocator cap set before checkpoint loading. '
               'Lifetime Torch peaks include load and warmup. Device process usage sampled after warmup '
               'and after replay using NVIDIA-SMI. RSS is the host process lifetime high-water mark.',
        results=[])
    for cap in a.budgets:
        for method in a.methods:
            print(f'{method} / {cap:g} GiB ({len(rows)//2} frames x {a.repeats})', flush=True)
            with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as pool:
                result = pool.submit(worker, a.checkpoint, configs[method], rows, method, cap,
                                     a.warmup_frames, a.repeats, a.min_seconds).result()
            report['results'].append(result)
    for reference in report['results']:
        for other in report['results']:
            if (reference['weights'], reference['thresholds'], reference['second_input']) == (
                    other['weights'], other['thresholds'], other['second_input']):
                if reference['output_sha256_per_frame'] != other['output_sha256_per_frame']:
                    raise ValueError('Matched runtime variants produced different logits or masks')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
