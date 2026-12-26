"""Batch-one validation replay and CPU geometry diagnostics for the C16-100 freeze."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import threading
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from learned.splits import load_manifest
from . import c16_100_geometry, geometry, paired_return, predict
from .benchmark import paired_rows
from .cohort import check_archive
from .fusion import decisions, rule_evidence
from .performance import percentiles, smi
from .predict import IDENTITY, TorchRunner, digest, load_inputs


MODEL = Path('runs/road-c16-100')
FROZEN = Path('experiments/rtx5090/configs/hybrid')
DEFAULT_ROOT = Path('runs/c16-100-hybrid')
ORIGINAL = FROZEN / 'road-c16-rule.json'


def read(path):
    return json.loads(path.read_text())


def inputs(manifest):
    freeze = read(MODEL / 'freeze.json')
    if digest(MODEL / 'best.pt') != freeze['candidate_sha256'] or digest(manifest) != freeze['training_manifest_sha256']:
        raise ValueError('Checkpoint or prepared manifest differs from C16-100 freeze')
    rows = paired_rows([r for r in load_manifest(manifest) if r['split'] == 'val'], 0)
    if {r['segment'] for r in rows} != set(freeze['val']):
        raise ValueError('Validation segment mismatch')
    for row in rows:
        if digest(row['path']) != row['sha256']:
            raise ValueError('Changed validation archive')
    return rows, freeze


def method_config(name, diagnostics):
    if name in ('context_calibrated', 'tile_suppression'):
        spec = read(diagnostics / (name + '.json'))
    elif name in ('independent', 'paired', 'paired_indexed'):
        spec = read(FROZEN / ('independent-c16.json' if name == 'independent' else 'paired-c16.json'))
        spec = {key: spec[key] for key in ('second_input', 'weights', 'thresholds', 'geometry')}
    else:
        rule = read(ORIGINAL)
        operating_point = rule['candidates']['rule' if name == 'original' else 'ml']
        weight = operating_point['weight'] if name == 'original' else 0
        spec = dict(second_input='independent', weights=[weight]*2,
                    thresholds=[operating_point['threshold']]*2, geometry=rule['geometry'])
    return spec


def infer(method, runner, samples, spec):
    if method in ('context_calibrated', 'tile_suppression'):
        from .c16_100_diagnostics import predict_candidate_pair
        scores = predict_candidate_pair(runner, *samples, spec)
    else:
        scores = paired_return.predict_pair(runner, *samples, spec)
    return scores, [decisions(score, t) for score, t in zip(scores, spec['thresholds'])]


def checked_pair(rows):
    samples = []
    for row in rows:
        sample = load_inputs(row['path'])
        check_archive(row, sample)
        if len(sample['points']) != row['valid_points']:
            raise ValueError('Input/archive cardinality mismatch')
        samples.append(sample)
    return samples


@contextmanager
def process_sampler():
    """Continuous NVIDIA-SMI process sampling from before model load until replay ends."""
    sampler = subprocess.Popen(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                '--format=csv,noheader,nounits', '--loop-ms=20'],
                               stdout=subprocess.PIPE, text=True, bufsize=1)
    observations = dict(peak_mib=None, samples=0)

    def collect():
        for line in sampler.stdout:
            fields = line.strip().split(', ')
            if len(fields) == 2 and fields[0] == str(os.getpid()) and fields[1].isdigit():
                observations['samples'] += 1
                observations['peak_mib'] = max(observations['peak_mib'] or 0, int(fields[1]))

    reader = threading.Thread(target=collect)
    reader.start()
    try:
        yield observations
    finally:
        sampler.terminate()
        sampler.wait(timeout=10)
        reader.join()
        sampler.stdout.close()


def timed_replay(args, rows, spec):
    import torch
    prop = torch.cuda.get_device_properties(0)
    if args.cap:
        torch.cuda.set_per_process_memory_fraction(args.cap*2**30 / prop.total_memory, 0)
    pairs = [checked_pair(rows[j:j+2]) for j in range(0, len(rows), 2)]
    times, hashes = [], []
    with process_sampler() as usage, ExitStack() as stack:
        if args.method == 'paired_indexed':
            stack.enter_context(patch.object(paired_return, 'geometry_features', c16_100_geometry.geometry_features))
        runner = TorchRunner(MODEL / 'best.pt', 'cuda')
        stack.callback(runner.close)
        for samples in pairs[:4]:
            infer(args.method, runner, samples, spec)
        torch.cuda.synchronize()
        start = perf_counter_ns()
        elapsed = 0.0
        while elapsed < args.seconds:
            for samples in pairs:
                begin = perf_counter_ns()
                infer(args.method, runner, samples, spec)
                torch.cuda.synchronize()
                times.append((perf_counter_ns()-begin)/1e6)
            elapsed = (perf_counter_ns()-start)/1e9
        # A second untimed pass fingerprints both real-valued outputs and masks.
        for samples in pairs:
            scores, masks = infer(args.method, runner, samples, spec)
            h = hashlib.sha256()
            for sample, score, mask in zip(samples, scores, masks):
                if mask.shape != (len(sample['points']),):
                    raise ValueError('Incorrect output cardinality')
                h.update(score.tobytes())
                h.update(mask.tobytes())
            hashes.append(h.hexdigest())
        allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    if not usage['samples']:
        raise RuntimeError('No process GPU-memory observation was recorded')
    return dict(method=args.method, spec=spec, allocator_cap_gib=args.cap or None, frames=len(times),
                warmup_frames=4, duration_seconds=elapsed, throughput_pairs_per_second=len(times)/elapsed,
                prepared_frame=percentiles(times), frame_latency_ms=times, torch_peak_allocated_bytes=allocated,
                torch_peak_reserved_bytes=reserved, gpu_process_peak_observed_mib=usage['peak_mib'],
                gpu_process_samples=usage['samples'], gpu_process_requested_sampling_ms=20,
                within_observed_8gib=(max(reserved, usage['peak_mib']*2**20) <= args.cap*2**30 if args.cap else None),
                host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                output_sha256_by_pair=hashes)


def stage_profile(rows, spec):
    import torch
    traces, timers = defaultdict(list), defaultdict(int)

    def wrap(module, field, name):
        original = getattr(module, field)
        def measured(*args, **kwargs):
            start = perf_counter_ns()
            result = original(*args, **kwargs)
            timers[name] += perf_counter_ns()-start
            return result
        return patch.object(module, field, measured)

    class ProfileRunner(TorchRunner):
        @torch.inference_mode()
        def infer(self):
            start = perf_counter_ns()
            dev = torch.from_numpy(self.input_buffer[None]).to(self.device)
            torch.cuda.synchronize()
            copied = perf_counter_ns()
            output = self.model(dev)
            torch.cuda.synchronize()
            computed = perf_counter_ns()
            host = output.cpu().numpy()
            timers['host_to_device'] += copied-start
            timers['cnn_device_execution'] += computed-copied
            timers['device_to_host'] += perf_counter_ns()-computed
            return host

    runner = ProfileRunner(MODEL / 'best.pt', 'cuda')
    with ExitStack() as stack:
        stack.callback(runner.close)
        for module, field, name in (
            (paired_return, 'prepare_input', 'make_range_image'),
            (predict, 'prepare_input', 'make_range_image'),
            (paired_return, 'validate_sample', 'check_second_return'),
            (paired_return, 'point_logits', 'first_return_total'),
            (paired_return, 'context_logits', 'second_context_total'),
            (paired_return, 'geometry_features', 'geometry_total'),
            (geometry, 'voxelize', 'voxel_coords'),
            (geometry, '_fit_planes', 'ransac_pca'),
            (geometry, '_regions', 'region_neighborhood'),
            (geometry, '_height_residual', 'height_neighborhood'),
            (paired_return, 'rule_evidence', 'point_aligned_rule'),
            (paired_return, 'corrected', 'corrected_total'),
            (geometry.np, 'unique', 'unique_all_nested'),
        ):
            stack.enter_context(wrap(module, field, name))
        for idx in [0, 2] + list(range(0, len(rows), 2)):
            samples = checked_pair(rows[idx:idx+2])
            timers.clear()
            start = perf_counter_ns()
            scores = paired_return.predict_pair(runner, *samples, spec)
            post = perf_counter_ns()
            for s, t in zip(scores, spec['thresholds']):
                decisions(s, t)
            end = perf_counter_ns()
            timers['output_threshold'] = end-post
            timers['prepared_pair'] = end-start
            timers['geometry_other_group_sort_align'] = timers['geometry_total']-sum(
                timers[k] for k in ('voxel_coords', 'ransac_pca', 'region_neighborhood','height_neighborhood'))
            timers['pair_gather_overlay_checks'] = timers['first_return_total'] + timers['second_context_total'] - sum(
                timers[k] for k in ('make_range_image', 'check_second_return', 'host_to_device',
                                    'cnn_device_execution','device_to_host'))
            timers['fusion_logit_add'] = timers['corrected_total'] - timers['geometry_total'] - timers['point_aligned_rule']
            for k, v in timers.items():
                traces[k].append(v/1e6)
    return dict(spec=spec, frames=len(rows)//2,
                stage_ms={k:percentiles(v[2:]) for k,v in traces.items()},
                note='Nested diagnostic stages; unique_all_nested overlaps voxel/height/region grouping. '
                     'Pair gather includes dense-to-point indexing, context overlay and identity checks. '
                     'Cross-return context is organized by beam index; no nearest-neighbor search. '
                     'Patchwork++ is timed in a separate diagnostic and is absent from this method.')


def equivalence(rows, spec):
    traces = defaultdict(list)
    fields = set()
    for i in range(0, len(rows), 2):
        pairs = checked_pair(rows[i:i+2])
        results = {}
        methods = [('reference', geometry.geometry_features), ('indexed', c16_100_geometry.geometry_features)]
        for key, calculate in (methods if i % 4 == 0 else reversed(methods)):
            start = perf_counter_ns()
            results[key] = [calculate(s['points'], **spec['geometry']) for s in pairs]
            traces[key].append((perf_counter_ns()-start)/1e6)
        for original, optimized in zip(results['reference'], results['indexed']):
            if set(original) != set(optimized):
                raise ValueError('Geometry field mismatch')
            fields.update(original)
            for k in original:
                np.testing.assert_array_equal(original[k], optimized[k])
            np.testing.assert_array_equal(rule_evidence(original), rule_evidence(optimized))
    return dict(spec=spec, geometry_pair_ms={key:percentiles(t) for key,t in traces.items()},
                equal_fields=sorted(fields), equal_rule_evidence=True, returns=len(rows),
                points=sum(r['valid_points'] for r in rows), paired_order='Alternated reference/indexed first across frames')


def patchwork(rows, adapter_path, calibrations):
    spec = spec_from_file_location('patchwork_adapter', adapter_path)
    adapter = module_from_spec(spec)
    spec.loader.exec_module(adapter)
    settings = read(calibrations)
    times = []
    for i in [0,2] + list(range(0,len(rows),2)):
        pair = checked_pair(rows[i:i+2])
        config = settings[rows[i]['segment']]
        if rows[i]['sources']['calibration']['sha256'] != config['parquet_sha256']:
            raise ValueError('Patchwork calibration mismatch')
        start = perf_counter_ns()
        masks = [adapter.classify_patchwork(s['points'], sensor_origin_vehicle_m=config['origin'],
                                            sensor_height_m=config['origin'][2]) for s in pair]
        times.append((perf_counter_ns()-start)/1e6)
        if any(len(a.ground_flag) != len(s['points']) for a,s in zip(masks,pair)):
            raise ValueError('Patchwork mask cardinality mismatch')
    return dict(standalone_ground_adapter_pair_ms=percentiles(times[2:]), frames=len(rows)//2,
                adapter_sha256=digest(adapter_path), calibrations=settings, version=adapter.PATCHWORK_VERSION,
                note='Standalone CPU geometry on calibrated XYZ with fresh estimator per return; sensor height '
                     'uses TOP extrinsic translation z in vehicle coordinates as in the archived benchmark.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['replay','stages','equivalence','patchwork'])
    p.add_argument('--manifest', type=Path, default=Path('.cache/road-100/prepared/manifest.json'))
    p.add_argument('--method', default='paired', choices=['ml','original','independent','paired','paired_indexed',
                                                         'context_calibrated','tile_suppression'])
    p.add_argument('--cap', type=int, choices=(0,8), default=0)
    p.add_argument('--seconds', type=float, default=30)
    p.add_argument('--diagnostics', type=Path, default=DEFAULT_ROOT/'diagnostics')
    p.add_argument('--patchwork-adapter', type=Path,
                   default=Path('.cache/worktrees/ground-estimation/src/patchwork_adapter.py'))
    p.add_argument('--calibrations', type=Path, default=DEFAULT_ROOT/'performance'/'top-origins.json')
    p.add_argument('--output', type=Path, required=True)
    args=p.parse_args()
    if args.output.exists() or not np.isfinite(args.seconds) or args.seconds <= 0:
        p.error('Choose a fresh output and positive duration')
    rows, freeze = inputs(args.manifest)
    spec = method_config(args.method, args.diagnostics)
    report = dict(action=args.action, command=sys.argv[1:], checkpoint_sha256=freeze['candidate_sha256'],
                  config=freeze['model_config'], manifest_sha256=digest(args.manifest),
                  samples=[{k:r[k] for k in (*IDENTITY, 'sha256','valid_points')} for r in rows],
                  source_sha256={str(Path(m.__file__).relative_to(Path.cwd())):digest(m.__file__)
                                 for m in (geometry,c16_100_geometry,paired_return,predict)},
                  profiler_sha256=digest(__file__), python=platform.python_version(), numpy=np.__version__,
                  cpu=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                           if line.startswith('model name')), platform=platform.platform())
    if args.action in ('replay','stages'):
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        report.update(torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                      batch_size=1, precision='FP32', tf32=False,
                      gpu_and_power=smi('--query-gpu=name,uuid,driver_version,power.limit,persistence_mode',
                                        '--format=csv'))
        result = timed_replay(args, rows, spec) if args.action=='replay' else stage_profile(rows, spec)
    elif args.action == 'equivalence':
        result = equivalence(rows, spec)
    else:
        result = patchwork(rows, args.patchwork_adapter, args.calibrations)
    report.update(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(args.output, flush=True)


if __name__ == '__main__':
    main()
