"""Batch-one sustained dataset replay, end-to-end timings and held-out metrics."""
import argparse
import json
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import time
import numpy as np
from .predict import TorchRunner, load_sample, predict_sample
from .splits import load_manifest
from .metrics import BinaryMetrics
from .targets import build_road_targets


def command_output(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        return (result.stdout + result.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


def stats(values):
    return dict(median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                mean_ms=float(np.mean(values)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument('--engine')
    model.add_argument('--checkpoint')
    model.add_argument('--geometric', action='store_true')
    p.add_argument('--manifest', required=True)
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--device', default='cpu')
    p.add_argument('--output', required=True)
    p.add_argument('--seconds', type=float, default=120)
    p.add_argument('--iterations', type=int, default=100)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--power-mode', required=True, help='Actual mode/wattage, not desired setting')
    p.add_argument('--jetpack', required=True, help='Installed JetPack version, or n/a on desktop')
    p.add_argument('--min-road-iou', type=float)
    p.add_argument('--max-p95-ms', type=float)
    args = p.parse_args()
    if args.seconds < 0 or args.iterations < 1 or args.warmup < 0:
        p.error('Invalid benchmark duration/count')
    rows = [r for r in load_manifest(args.manifest) if r['split'] == args.split]
    if not rows:
        raise ValueError('Empty evaluation split')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    telemetry_path = Path(str(output) + '.tegrastats.log')
    telemetry = None
    if shutil.which('tegrastats'):
        telemetry_path.write_text('')
        telemetry = subprocess.Popen(['tegrastats', '--interval', '100', '--logfile', str(telemetry_path)])
    runner = None
    try:
        if args.engine:
            from .tensorrt_runtime import TensorRTRunner
            runner = TensorRTRunner(args.engine)
        elif args.checkpoint:
            runner = TorchRunner(args.checkpoint, args.device)
        else:
            from geometric.voxelizer import voxel_classification
            from geometric.region_growing import VoxelUF
            np.random.seed(42)
        def run(sample):
            if runner:
                return predict_sample(runner, sample)
            classifications = voxel_classification(sample['points'], voxel_size=0.5, iterations=100,
                                                    distance_threshold=0.1, angle_threshold=10)
            VoxelUF().group_voxels(classifications)
            keys = np.floor(sample['points'] / 0.5).astype(np.int64)
            return np.asarray([classifications[tuple(k)]['is_ground'] for k in keys], dtype=np.uint8)
        first = load_sample(rows[0]['path'])
        for _ in range(args.warmup):
            run(first)
        metrics = BinaryMetrics()
        timings, replay, io_times, device_used = [], [], [], []
        start = time.perf_counter()
        i = 0
        # Always score every held-out sample once; repeat for sustained timing only.
        while i < max(args.iterations, len(rows)) or time.perf_counter()-start < args.seconds:
            row = rows[i % len(rows)]
            t0 = time.perf_counter()
            sample = load_sample(row['path'])
            t1 = time.perf_counter()
            if str(sample['segment'].item()) != row['segment']:
                raise ValueError('Archive segment disagrees with manifest')
            prediction = run(sample)
            t2 = time.perf_counter()
            timings.append((t2-t1)*1000)
            io_times.append((t1-t0)*1000)
            replay.append((t2-t0)*1000)
            if i < len(rows):
                target, _ = build_road_targets(sample['semantic_labels'])
                metrics.update(prediction, target)
            if args.engine:
                free, total = runner.cuda.mem_get_info()
                device_used.append(total-free)
            i += 1
        elapsed = time.perf_counter()-start
        score = metrics.compute()
        latency = stats(timings)
        result = dict(backend='tensorrt' if args.engine else 'torch' if args.checkpoint else 'geometric',
            policy='road-v1', batch_size=1, split=args.split, unique_samples=len(rows),
            segments=len({r['segment'] for r in rows}), iterations=i, duration_s=elapsed,
            inference_end_to_end=latency, archive_io=stats(io_times), replay_including_io=stats(replay),
            sustained_replay_samples_per_second=i/elapsed,
            first_window=stats(timings[:min(50, i)]), last_window=stats(timings[-min(50, i):]),
            metrics=score, power_mode=args.power_mode, jetpack=args.jetpack,
            platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
            nvpmodel=command_output(['nvpmodel', '-q']),
            jetson_clocks=command_output(['jetson_clocks', '--show']),
            l4t=Path('/etc/nv_tegra_release').read_text() if Path('/etc/nv_tegra_release').exists() else None,
            peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                                  (1 if platform.system() == 'Darwin' else 1024),
            max_sampled_device_used_bytes=max(device_used) if device_used else None,
            telemetry_log=str(telemetry_path) if telemetry else None)
        if runner:
            result['config'] = vars(runner.config)
            if args.engine:
                result['engine_metadata'] = runner.metadata
                result['cuda_driver_version'] = runner.cuda.get_driver_version()
                result['gpu'] = runner.cuda.Device(0).name()
            else:
                result['torch'] = str(runner.torch.__version__)
                result['cuda'] = runner.torch.version.cuda
        else:
            result['comparison_note'] = 'Orientation-based ground heuristic scored against road-v1; different concepts'
        result['accuracy_gate_passed'] = (score['road_iou'] is not None and score['road_iou'] >= args.min_road_iou
                                          if args.min_road_iou is not None else None)
        result['latency_gate_passed'] = (latency['p95_ms'] <= args.max_p95_ms
                                        if args.max_p95_ms is not None else None)
    finally:
        if runner:
            runner.close()
        if telemetry:
            telemetry.terminate()
            try:
                telemetry.wait(timeout=5)
            except subprocess.TimeoutExpired:
                telemetry.kill()
                telemetry.wait()
    # Jetson uses shared CPU/GPU RAM; retain raw telemetry to inspect throttling.
    import re
    ram = re.findall(r'RAM (\d+)/(\d+)MB', telemetry_path.read_text()) if telemetry and telemetry_path.exists() else []
    result['peak_sampled_system_ram_mb'] = max(int(used) for used, _ in ram) if ram else None
    result['memory_note'] = 'RSS peak is process lifetime; device usage and system RAM are sampled and include other users; GPU/CPU share Jetson RAM.'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    if result['accuracy_gate_passed'] is False or result['latency_gate_passed'] is False:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
