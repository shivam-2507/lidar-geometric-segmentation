"""Verify the exported C16 and public paired predictor against the saved validation replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from learned.metrics import BinaryMetrics
from learned.targets import build_road_targets
from .fusion import decisions
from .paired_return import predict_pair, read_spec
from .paired_study import frames, load_row, write_json
from .predict import TorchRunner, digest


class OnnxRunner:
    def __init__(self, path, torch_runner):
        self.config = torch_runner.config
        self.input_buffer = np.empty_like(torch_runner.input_buffer)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path, sess_options=options, providers=['CPUExecutionProvider'])

    def infer(self):
        return self.session.run(['logits'], {'features': self.input_buffer[None]})[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'checkpoint', 'onnx', 'frozen', 'reference', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--example', help='Optional figure inputs from first validation frame in key order')
    args = p.parse_args()
    torch.set_num_threads(1)
    spec = read_spec(args.frozen, args.checkpoint)
    meta = json.loads(Path(args.onnx + '.json').read_text())
    if meta['checkpoint_sha256'] != digest(args.checkpoint) or meta['onnx_sha256'] != digest(args.onnx):
        raise ValueError('Export provenance mismatch')
    ref = json.loads(Path(args.reference).read_text())
    if (ref['stage'] != 'select' or ref['freeze_sha256'] != digest(args.frozen)
            or ref['checkpoint_sha256'] != meta['checkpoint_sha256']):
        raise ValueError('Wrong reference evaluation')
    native = TorchRunner(args.checkpoint, 'cpu')
    onnx = OnnxRunner(args.onnx, native)
    neural = dict(spec, weights=[0, 0], thresholds=[0.5, 0.5], second_input='independent')
    matched = dict(spec, weights=[0, 0])
    pool = BinaryMetrics()
    matched_control = BinaryMetrics()
    max_abs, flips, n = 0., 0, 0
    flip_examples = []
    paths = []
    for idx, (key, pair) in enumerate(frames(args.manifest, 'val', spec['selected_on'])):
        rows = [load_row(row) for row in pair]
        samples = [s for s, _ in rows]
        outputs = [predict_pair(r, *samples, spec) for r in (native, onnx)]
        ablation = predict_pair(native, *samples, matched)
        if idx == 0 and args.example:
            control = predict_pair(native, *samples, neural)
            example = dict(segment=key[0], timestamp=key[1])
        for ret, ((sample, labels), t, a, b) in enumerate(zip(rows, spec['thresholds'], *outputs)):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
            max_abs = max(max_abs, float(np.max(np.abs(a-b), initial=0)))
            pred, other = decisions(a, t), decisions(b, t)
            changed = np.flatnonzero(pred != other)
            flips += len(changed)
            for i in changed[:max(0, 8 - len(flip_examples))]:
                flip_examples.append(dict(segment=key[0], timestamp=key[1], return_index=ret + 1,
                    pixel=sample['pixel_indices'][i].tolist(), semantic_id=int(labels[i]),
                    cutoff=float(np.log(t / (1 - t))), pytorch_logit=float(a[i]), onnx_logit=float(b[i])))
            n += len(a)
            target, _ = build_road_targets(labels)
            pool.update(pred, target)
            matched_control.update(decisions(ablation[ret], t), target)
            if idx == 0 and args.example:
                suffix = str(ret + 1)
                example.update({'xy'+suffix: sample['points'][:, :2], 'target'+suffix: target,
                                'ml'+suffix: decisions(control[ret], 0.5), 'paired'+suffix: pred})
        if idx == 0 and args.example:
            Path(args.example).parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.example, **example)
        paths.extend(r['sha256'] for r in pair)
    native.close()
    if ref['archive_sha256'] != paths or pool.compute() != ref['methods']['selected']:
        raise ValueError('Public prediction path and validation study disagree')
    write_json(args.output, dict(onnxruntime=ort.__version__, torch=torch.__version__,
               onnx_sha256=meta['onnx_sha256'], checkpoint_sha256=meta['checkpoint_sha256'],
               frozen_sha256=digest(args.frozen), precision='CPU FP32', returns=len(paths),
               points=n, max_abs_fused_logit_error=max_abs, changed_decisions=flips, flip_examples=flip_examples,
               public_predictor=pool.compute(), matched_thresholds_context_without_geometry=matched_control.compute()))


if __name__ == '__main__':
    main()
