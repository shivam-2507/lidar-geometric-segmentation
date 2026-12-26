"""Compare live paired inference to the C16-100 validation evidence, point by point."""
import argparse
from pathlib import Path

import numpy as np
import torch

from learned.legacy.compare_100 import CANDIDATE, RUN, read
from .c16_100_frozen import cohort
from .fusion import decisions
from .paired_return import context_logits
from .paired_study import load_row, write_json
from .predict import TorchRunner, digest, point_logits
from .verify_pair import OnnxRunner


def accumulate(entry, expected, received, threshold):
    changed = decisions(expected, threshold) != decisions(received, threshold)
    entry['changed'] += int(changed.sum())
    if changed.any():
        cutoff = np.log(threshold / (1 - threshold))
        margin = np.maximum(np.abs(expected[changed]-cutoff), np.abs(received[changed]-cutoff)).max()
        entry['max_changed_distance_from_logit_cutoff'] = max(
            entry['max_changed_distance_from_logit_cutoff'], float(margin))


def verify(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    freeze, rows, _ = cohort('validation')
    settings = read(args.evidence / 'config.json')
    metrics = read(args.evidence / 'metrics.json')
    if (settings['checkpoint_sha256'] != freeze['candidate_sha256'] or settings['device'] != 'cpu'
            or settings['cohort'] != 'validation'
            or metrics['config_sha256'] != digest(args.evidence / 'config.json')
            or metrics['index_sha256'] != digest(args.evidence / 'index.json')):
        raise ValueError('Expected completed FP32 CPU validation reference')
    index = read(args.evidence / 'index.json')
    if [r['sha256'] for r in rows] != [item['sha256'] for item in index]:
        raise ValueError('Point reference belongs to a different cohort')

    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    native = TorchRunner(CANDIDATE, 'cuda' if args.backend == 'cuda' else 'cpu')
    runner = native
    onnx = RUN / 'road-c16.onnx'
    if args.backend == 'onnx':
        metadata = read(Path(str(onnx) + '.json'))
        if metadata['checkpoint_sha256'] != digest(CANDIDATE) or metadata['onnx_sha256'] != digest(onnx):
            raise ValueError('ONNX export does not match the selected checkpoint')
        runner = OnnxRunner(str(onnx), native)
    max_error = {'ml_logit': 0., 'context_logit': 0.}
    candidates = {}
    if args.lock:
        from .c16_100_replay import load_specs
        from .c16_100_diagnostics import candidate_scores
        candidates = load_specs(args.lock)
    differences = {name: {ret: dict(changed=0, max_changed_distance_from_logit_cutoff=0.)
                          for ret in (1, 2)} for name in (*settings['methods'], *candidates)}
    point_counts = {1: 0, 2: 0}
    try:
        for begin in range(0, len(rows), 2):
            first, second = (load_row(row)[0] for row in rows[begin:begin + 2])
            pair_reference, pair_live = [], []
            for offset, sample in enumerate((first, second)):
                row = index[begin + offset]
                path = args.evidence / row['file']
                if digest(path) != row['cache_sha256']:
                    raise ValueError('Corrupt point reference')
                ret = offset + 1
                logits = point_logits(runner, sample)
                context = context_logits(runner, first, second) if offset else logits
                point_counts[ret] += len(logits)
                with np.load(path, allow_pickle=False) as ref:
                    np.testing.assert_array_equal(sample['points'], ref['points'])
                    np.testing.assert_array_equal(sample['pixel_indices'], ref['pixel_indices'])
                    scores = {'ml_logit': logits, 'context_logit': context}
                    for field, score in scores.items():
                        other = ref[field]
                        # CPU ONNX and cuDNN FP32 kernels can use different summation orders.
                        np.testing.assert_allclose(score, other, rtol=1e-4, atol=5e-5)
                        max_error[field] = max(max_error[field], float(np.abs(score - other).max(initial=0)))
                    if candidates:
                        pair_reference.append(ref['context_logit'])
                        pair_live.append(context)
                    evidence = ref['evidence']
                    for name, spec in settings['methods'].items():
                        field = 'context_logit' if offset and spec['second_input'] == 'context' else 'ml_logit'
                        threshold, w = spec['thresholds'][offset], spec['weights'][offset]
                        a = ref[field] + w * evidence
                        b = scores[field] + w * evidence
                        reference_prediction = decisions(a, threshold)
                        np.testing.assert_array_equal(ref[name], reference_prediction)
                        accumulate(differences[name][ret], a, b, threshold)
            for name, spec in candidates.items():
                expected = candidate_scores(first, second, pair_reference, spec)
                live = candidate_scores(first, second, pair_live, spec)
                for ret, (a, b, t) in enumerate(zip(expected, live, spec['thresholds']), 1):
                    accumulate(differences[name][ret], a, b, t)
    finally:
        native.close()

    return dict(backend=args.backend, reference='PyTorch CPU FP32', tf32=False,
                checkpoint_sha256=digest(CANDIDATE), onnx_sha256=digest(onnx) if args.backend == 'onnx' else None,
                reference_index_sha256=metrics['index_sha256'], points_by_return=point_counts,
                max_abs_logit_error=max_error, abs_tolerance=5e-5, relative_tolerance=1e-4,
                selection_sha256=digest(args.lock) if args.lock else None, methods=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--lock', type=Path, help='Also check validation-frozen candidate decisions')
    parser.add_argument('--backend', choices=['onnx', 'cuda'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, verify(args))


if __name__ == '__main__':
    main()
