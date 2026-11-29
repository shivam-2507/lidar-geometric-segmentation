"""Export fixed batch-one ONNX, check numerics and write deployment metadata."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .config import ModelConfig
from .model import RangeNet
from .train import load_checkpoint


# Fused FP32 convolutions can accumulate differently near a zero logit.
# Bound logit drift and absolute road-probability drift separately on both probes.
LOGIT_RTOL = 1e-4
LOGIT_ATOL = 5e-5
# Cap probability drift at the absolute logit floor times the maximum sigmoid slope.
PROBABILITY_ATOL = 0.25 * LOGIT_ATOL


def check_probe(actual, expected, threshold):
    if actual.shape != expected.shape or actual.dtype != np.float32 or expected.dtype != np.float32:
        raise ValueError('Expected matching FP32 logit tensors')
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Nonfinite export probe logits')
    np.testing.assert_allclose(actual, expected, rtol=LOGIT_RTOL, atol=LOGIT_ATOL)
    actual_prob = torch.from_numpy(actual).double().sigmoid().numpy()
    expected_prob = torch.from_numpy(expected).double().sigmoid().numpy()
    np.testing.assert_allclose(actual_prob, expected_prob, rtol=0, atol=PROBABILITY_ATOL)
    return dict(max_abs_logit_error=float(np.max(np.abs(actual - expected))),
                max_abs_probability_error=float(np.max(np.abs(actual_prob - expected_prob))),
                changed_decisions=int(np.count_nonzero((actual_prob >= threshold) != (expected_prob >= threshold))))


def export_bundle(model, config, checkpoint, out):
    import onnx
    import onnxruntime as ort

    x = torch.randn(1, 4, config.height, config.width)
    x[:, 3] = (x[:, 3] > 0).float()
    x[:, :3] *= x[:, 3:4]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        graph = Path(tmp) / out.name
        torch.onnx.export(model, x, str(graph), input_names=['features'], output_names=['logits'],
                          opset_version=17, dynamo=False, external_data=False)
        onnx.checker.check_model(onnx.load(str(graph)))
        session = ort.InferenceSession(str(graph), providers=['CPUExecutionProvider'])
        probes = {}
        for name, features in [('masked', x), ('empty', torch.zeros_like(x))]:
            with torch.inference_mode():
                expected = model(features).numpy()
            actual = session.run(['logits'], {'features': features.numpy()})[0]
            probes[name] = check_probe(actual, expected, config.threshold)
            if name == 'masked':
                np.savez(str(graph) + '.validation.npz', features=features.numpy(), logits=expected)

        metadata = dict(config=asdict(config), trained=bool(checkpoint),
            checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else None,
            onnx_sha256=hashlib.sha256(graph.read_bytes()).hexdigest(),
            torch=str(torch.__version__), onnx=str(onnx.__version__), onnxruntime=ort.__version__, opset=17,
            max_abs_error=probes['masked']['max_abs_logit_error'], probes=probes,
            probe_tolerances=dict(logit_rtol=LOGIT_RTOL, logit_atol=LOGIT_ATOL, probability_atol=PROBABILITY_ATOL))
        Path(str(graph) + '.json').write_text(json.dumps(metadata, indent=2) + '\n')
        # Publish only validated artifacts. The metadata commits the graph digest last.
        for suffix in ('', '.validation.npz', '.json'):
            Path(str(graph) + suffix).replace(str(out) + suffix)
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint')
    source.add_argument('--config', help='Untrained graph for early Jetson compatibility/latency tests only')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    torch.manual_seed(0)
    if args.checkpoint:
        model, config, _ = load_checkpoint(args.checkpoint)
    else:
        config = ModelConfig.load(args.config)
        model = RangeNet(config).eval()
    metadata = export_bundle(model, config, args.checkpoint, Path(args.output))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
