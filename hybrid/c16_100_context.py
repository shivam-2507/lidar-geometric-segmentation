"""Batch-one paired context with a single construction of the first range image."""
import numpy as np

from learned.preprocessing import validate_sample
from .paired_return import validate_pair
from .predict import point_logits


def context_pair_logits(runner, first, second):
    """Overlay measured R2 XYZ on the R1 input retained by the synchronous runner.

    infer() must consume its current input without modifying the host input buffer,
    as in TorchRunner and OnnxRunner. One runner belongs to one calling stream.
    """
    validate_pair(first, second)
    first_scores = point_logits(runner, first)
    xyz, pixels = validate_sample(second, runner.config)
    r, c = pixels.T
    image = runner.input_buffer
    image[:3, r, c] = (xyz / runner.config.xyz_scale).T
    image[3, r, c] = 1
    output = np.asarray(runner.infer())
    if output.shape != (1, 1, runner.config.height, runner.config.width):
        raise ValueError('Expected one dense context score per beam')
    second_scores = output[0, 0, r, c].astype(np.float32, copy=False)
    if not np.isfinite(second_scores).all():
        raise ValueError('Nonfinite contextual logit')
    return first_scores, second_scores


def predict_candidate_reuse(runner, first, second, spec):
    """Run a frozen contextual C16-100 candidate with exact R1 buffer reuse."""
    from .c16_100_diagnostics import candidate_scores
    method = spec.get('method')
    if (method not in ('context_calibrated', 'tile_suppression')
            or spec.get('schema') != (2 if method == 'tile_suppression' else 1)
            or spec.get('policy') != 'road-v1' or spec.get('second_input') != 'context'
            or spec.get('weights') != [0,0] or spec.get('thresholds') != [.5,.7]):
        raise ValueError('Expected frozen contextual C16-100 settings')
    base = context_pair_logits(runner, first, second)
    return candidate_scores(first, second, base, spec)


def profile_tile():
    """Measure the retained lightweight context and tile stages with CUDA barriers."""
    import argparse
    from collections import defaultdict
    from contextlib import ExitStack
    import json
    from pathlib import Path
    import sys
    from time import perf_counter_ns
    from unittest.mock import patch
    import torch
    from . import c16_100_diagnostics as diagnostics, c16_100_profile as profile, predict
    from .fusion import decisions

    p = argparse.ArgumentParser(description=profile_tile.__doc__)
    p.add_argument('--manifest', type=Path, default=Path('.cache/road-100/prepared/manifest.json'))
    p.add_argument('--spec', type=Path, default=profile.DEFAULT_ROOT / 'diagnostics/tile_suppression.json')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(sys.argv[2:])
    if args.output.exists():
        p.error('Choose a fresh output')
    rows, freeze = profile.inputs(args.manifest)
    spec = profile.read(args.spec)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    timers = defaultdict(int)
    traces = defaultdict(list)

    class SplitRunner(profile.TorchRunner):
        @torch.inference_mode()
        def infer(self):
            start = perf_counter_ns()
            x = torch.from_numpy(self.input_buffer[None]).to(self.device)
            torch.cuda.synchronize()
            copied = perf_counter_ns()
            y = self.model(x)
            torch.cuda.synchronize()
            executed = perf_counter_ns()
            host = y.cpu().numpy()
            timers['host_to_device'] += copied-start
            timers['neural_forward'] += executed-copied
            timers['device_to_host'] += perf_counter_ns()-executed
            return host

    def instrument(module, name, label):
        call = getattr(module, name)
        def wrapped(*args, **kwargs):
            start = perf_counter_ns()
            result = call(*args, **kwargs)
            timers[label] += perf_counter_ns()-start
            return result
        return patch.object(module, name, wrapped)

    runner = SplitRunner(profile.MODEL/'best.pt','cuda')
    with ExitStack() as stack:
        stack.callback(runner.close)
        for module, name, label in (
                (sys.modules[__name__], 'context_pair_logits', 'neural_inputs_outputs_total'),
                (predict, 'prepare_input', 'r1_validation_and_scatter'),
                (sys.modules[__name__], 'validate_sample', 'r2_validation'),
                (diagnostics, 'tile_penalties', 'tile_floor_and_point_alignment'),
                (diagnostics, 'candidate_scores', 'geometry_and_logit_total')):
            stack.enter_context(instrument(module, name, label))
        for i in [0,2] + list(range(0,len(rows),2)):
            samples = profile.checked_pair(rows[i:i+2])
            timers.clear()
            start = perf_counter_ns()
            scores = predict_candidate_reuse(runner, *samples, spec)
            threshold_start = perf_counter_ns()
            for score,t in zip(scores,spec['thresholds']):
                decisions(score,t)
            end = perf_counter_ns()
            timers['threshold_output'] = end-threshold_start
            timers['prepared_pair'] = end-start
            timers['overlay_gather_checks'] = timers['neural_inputs_outputs_total'] - sum(
                timers[k] for k in ('r1_validation_and_scatter','r2_validation','host_to_device',
                                    'neural_forward','device_to_host'))
            timers['score_fusion'] = timers['geometry_and_logit_total']-timers['tile_floor_and_point_alignment']
            for k,value in timers.items():
                traces[k].append(value/1e6)
    report = dict(samples=[{k:r[k] for k in (*profile.IDENTITY,'sha256','valid_points')} for r in rows],
                  checkpoint_sha256=freeze['candidate_sha256'], manifest_sha256=profile.digest(args.manifest),
                  profiler_sha256=profile.digest(__file__), command=sys.argv[1:], spec=spec,
                  stage_ms={k:profile.percentiles(v[2:]) for k,v in traces.items()}, frames=len(rows)//2,
                  note='Tile suppression with R1 image reuse, extra CUDA barriers. Nested stage medians.')
    with args.output.open('x') as f:
        json.dump(report,f,indent=2)
        f.write('\n')


if __name__ == '__main__':
    import sys
    if sys.argv[1:2] == ['tile-profile']:
        profile_tile()
    else:
        # This separate worker uses the identical allocator, timers, checksums and
        # process sampler. Only the candidate's inference function changes.
        from unittest.mock import patch
        from . import c16_100_diagnostics, c16_100_profile
        run = c16_100_profile.timed_replay

        def measure_reuse(args, rows, spec):
            if args.method not in ('context_calibrated', 'tile_suppression'):
                raise ValueError('Buffer reuse supports the two contextual candidate configurations')
            result = run(args, rows, spec)
            result.update(runtime_backend='retained_first_return_image',
                          inference_source_sha256=c16_100_profile.digest(__file__))
            return result

        with patch.object(c16_100_diagnostics, 'predict_candidate_pair', predict_candidate_reuse), \
             patch.object(c16_100_profile, 'timed_replay', measure_reuse):
            c16_100_profile.main()
