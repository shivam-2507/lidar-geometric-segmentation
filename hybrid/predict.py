"""Batch-one hybrid road inference for a calibrated TOP scan archive."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from learned.preprocessing import prepare_input
from learned.predict import TorchRunner
from .fusion import LogisticFusion, decisions, fused_logits, sigmoid
from .geometry import geometry_features


IDENTITY = ('segment', 'timestamp', 'laser', 'return_index')
INPUT_KEYS = (*IDENTITY, 'points', 'shape', 'pixel_indices', 'motion_compensated')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_inputs(path):
    """Allow-list inference inputs so unlabelled archives work identically."""
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in INPUT_KEYS}


def identity(sample):
    key = tuple(np.asarray(sample[k]).item() for k in IDENTITY)
    segment, timestamp, laser, ret = key
    motion = np.asarray(sample['motion_compensated'])
    if (not isinstance(segment, str) or not segment or type(timestamp) is not int
            or type(laser) is not int or laser != 1 or type(ret) is not int or ret not in (1, 2)
            or motion.shape != () or motion.dtype != np.bool_ or not motion.item()):
        raise ValueError('Expected identified, motion-compensated Waymo TOP return')
    return key


def point_logits(runner, sample):
    identity(sample)
    prepare_input(sample, runner.config, out=runner.input_buffer)
    dense = np.asarray(runner.infer())
    if dense.shape != (1, 1, runner.config.height, runner.config.width):
        raise ValueError('Expected dense batch-one, one-channel logits')
    r, c = sample['pixel_indices'].T
    logits = dense[0, 0, r, c].astype(np.float32, copy=False)
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite point logits')
    return logits


def read_freeze(path, checkpoint):
    spec = json.loads(Path(path).read_text())
    if (spec['schema_version'] != 1 or spec['policy'] != 'road-v1'
            or spec['checkpoint_sha256'] != digest(checkpoint)):
        raise ValueError('Fusion configuration/checkpoint mismatch')
    return spec


def predict(runner, sample, method='ml', threshold=None, weight=1.0, model=None,
            geometry_params=None):
    """Return scores on every valid pixel, using the exact same XYZ for both branches."""
    if method not in ('ml', 'binary', 'pca', 'height', 'rule', 'learned') or not np.isfinite(weight) or weight < 0:
        raise ValueError('Unsupported fusion method or weight')
    base = point_logits(runner, sample)
    threshold = runner.config.threshold if threshold is None else threshold
    needs_geo = method != 'ml' and (method == 'learned' or weight != 0)
    geo = geometry_features(sample['points'], **(geometry_params or {})) if needs_geo else None
    score = fused_logits(base, geo, method=method if needs_geo else 'ml', weight=weight, model=model)
    return dict(**dict(zip(IDENTITY, identity(sample))), pixel_indices=sample['pixel_indices'],
                road_logit=base, road_probability=sigmoid(base), fused_logit=score,
                road_score=sigmoid(score), road_prediction=decisions(score, threshold),
                decision_valid=np.ones(len(base), bool), policy=runner.config.policy,
                threshold=threshold, method=method, geometry_executed=needs_geo,
                geometric_evidence_valid=geo['fit_valid'] if needs_geo else np.zeros(len(base), bool))


def settings(spec, method):
    params = spec['candidates'][method]
    model = LogisticFusion.from_dict(spec['model']) if method == 'learned' else None
    return dict(method='ml' if method == 'ml_default' else method, model=model, **params,
                geometry_params=spec['geometry'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--sample', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--frozen', help='Apply the validation-selected configuration')
    parser.add_argument('--disable-fusion', action='store_true',
                        help='Use checkpoint threshold and skip geometry entirely')
    args = parser.parse_args()
    params = {}
    if args.frozen and not args.disable_fusion:
        spec = read_freeze(args.frozen, args.checkpoint)
        params = settings(spec, spec['selected'])
    runner = TorchRunner(args.checkpoint, args.device)
    try:
        result = predict(runner, load_inputs(args.sample), **params)
        np.savez(args.output, **result)
    finally:
        runner.close()


if __name__ == '__main__':
    main()
