"""Batch-one C16 inference on the two echoes of one motion-compensated TOP frame."""
import argparse
import json
from pathlib import Path

import numpy as np

from learned.preprocessing import prepare_input, validate_sample
from .fusion import decisions, rule_evidence
from .geometry import geometry_features
from .predict import TorchRunner, digest, identity, load_inputs, point_logits


def validate_pair(first, second):
    key, other = identity(first), identity(second)
    if key[:3] != other[:3] or (key[3], other[3]) != (1, 2):
        raise ValueError('Expected return 1 and return 2 of the same TOP frame')
    if not np.array_equal(first['shape'], second['shape']):
        raise ValueError('Echoes must use the same beam grid')


def context_logits(runner, first, second):
    """Place R2 hits over a dense R1 background and read back only physical R2 hits."""
    validate_pair(first, second)
    buffer = prepare_input(first, runner.config, runner.input_buffer)
    xyz, pixels = validate_sample(second, runner.config)
    r, c = pixels.T
    buffer[:3, r, c] = (xyz / runner.config.xyz_scale).T
    buffer[3, r, c] = 1
    dense = np.asarray(runner.infer())
    if dense.shape != (1, 1, runner.config.height, runner.config.width):
        raise ValueError('Expected one dense score per beam')
    scores = dense[0, 0, r, c].astype(np.float32, copy=False)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite contextual logit')
    return scores


def close_echo_logits(first, second, first_logits, second_logits):
    """Borrow the first logit only at a shared beam within 1 m in vehicle XYZ."""
    validate_pair(first, second)
    width = int(second['shape'][1])
    a, b = (np.asarray(s['pixel_indices'], dtype=np.int64) for s in (first, second))
    first_ids, second_ids = (p[:, 0] * width + p[:, 1] for p in (a, b))
    _, i, j = np.intersect1d(first_ids, second_ids, assume_unique=True, return_indices=True)
    close = np.linalg.norm(first['points'][i] - second['points'][j], axis=1) <= 1
    result = second_logits.copy()
    result[j[close]] = first_logits[i[close]]
    return result


def corrected(logits, sample, weight, geometry):
    if weight == 0:
        return logits
    evidence = rule_evidence(geometry_features(sample['points'], **geometry))
    return logits + weight * evidence


def predict_pair(runner, first, second, spec):
    validate_pair(first, second)
    first_logits = point_logits(runner, first)
    mode = spec['second_input']
    if mode == 'context':
        second_logits = context_logits(runner, first, second)
    elif mode in ('independent', 'close'):
        second_logits = point_logits(runner, second)
        if mode == 'close':
            second_logits = close_echo_logits(first, second, first_logits, second_logits)
    else:
        raise ValueError(f'Unsupported second-return input {mode!r}')
    return tuple(corrected(base, sample, weight, spec['geometry'])
                 for base, sample, weight in zip((first_logits, second_logits),
                                                 (first, second), spec['weights']))


def _read_spec(path, checkpoint_sha256):
    spec = json.loads(Path(path).read_text())
    if (spec['schema'] != 1 or spec['policy'] != 'road-v1'
            or spec['second_input'] not in ('independent', 'context', 'close')
            or not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64
            or checkpoint_sha256 != spec['checkpoint_sha256']
            or len(spec['weights']) != 2 or len(spec['thresholds']) != 2
            or not all(np.isfinite(w) and w >= 0 for w in spec['weights'])
            or not all(0 < t < 1 for t in spec['thresholds'])):
        raise ValueError('Invalid paired rule or checkpoint identity')
    return spec


def read_spec(path, checkpoint):
    return _read_spec(path, digest(checkpoint))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    backend = p.add_mutually_exclusive_group(required=True)
    backend.add_argument('--checkpoint')
    backend.add_argument('--engine', help='Probed TensorRT engine with source checkpoint digest in metadata')
    for name in ('frozen', 'first', 'second', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    samples = (load_inputs(args.first), load_inputs(args.second))
    if args.engine:
        from learned.tensorrt_runtime import TensorRTRunner
        metadata = json.loads(Path(args.engine + '.json').read_text())
        spec = _read_spec(args.frozen, metadata.get('checkpoint_sha256'))
        runner = TensorRTRunner(args.engine)
    else:
        spec = read_spec(args.frozen, args.checkpoint)
        runner = TorchRunner(args.checkpoint, args.device)
        runner.torch.backends.cudnn.allow_tf32 = False
        runner.torch.backends.cuda.matmul.allow_tf32 = False
    try:
        scores = predict_pair(runner, *samples, spec)
        key = identity(samples[0])
        result = dict(segment=key[0], timestamp=key[1], laser=key[2], policy=spec['policy'])
        for ret, (sample, score, threshold) in enumerate(zip(samples, scores, spec['thresholds']), 1):
            result[f'pixel_indices_{ret}'] = sample['pixel_indices']
            result[f'road_logit_{ret}'] = score
            result[f'road_prediction_{ret}'] = decisions(score, threshold)
        np.savez(args.output, **result)
    finally:
        runner.close()


if __name__ == '__main__':
    main()
