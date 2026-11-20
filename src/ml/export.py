"""Export fixed batch-one ONNX, check numerics and write deployment metadata."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .config import ModelConfig
from .model import RangeNet
from .train import load_checkpoint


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
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.randn(1, 4, config.height, config.width)
    x[:, 3] = (x[:, 3] > 0).float()
    x[:, :3] *= x[:, 3:4]
    torch.onnx.export(model, x, str(out), input_names=['features'], output_names=['logits'],
                      opset_version=17, dynamo=False, external_data=False)
    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(onnx.load(str(out)))
    session = ort.InferenceSession(str(out), providers=['CPUExecutionProvider'])
    with torch.inference_mode():
        expected = model(x).numpy()
    actual = session.run(['logits'], {'features': x.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    # Separate deterministic zero-input case catches masked/empty-frame export issues.
    with torch.inference_mode():
        zero_expected = model(torch.zeros_like(x)).numpy()
    np.testing.assert_allclose(session.run(None, {'features': np.zeros_like(x.numpy())})[0],
                               zero_expected, rtol=1e-4, atol=1e-5)
    metadata = dict(config=asdict(config), trained=bool(args.checkpoint),
        onnx_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        torch=str(torch.__version__), onnx=str(onnx.__version__), opset=17,
        max_abs_error=float(np.max(np.abs(actual-expected))))
    Path(str(out) + '.json').write_text(json.dumps(metadata, indent=2) + '\n')
    np.savez(str(out) + '.validation.npz', features=x.numpy(), logits=expected)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
