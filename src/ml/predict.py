"""Point-aligned CPU/CUDA PyTorch or TensorRT predictions from a prepared scan."""
import argparse
import numpy as np
from .preprocessing import prepare_input, point_predictions


def load_sample(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


class TorchRunner:
    def __init__(self, checkpoint, device='cpu'):
        import torch
        from .train import load_checkpoint
        self.torch = torch
        self.model, self.config, _ = load_checkpoint(checkpoint, device)
        self.device = device
        self.input_buffer = np.empty((4, self.config.height, self.config.width), np.float32)

    def infer(self):
        with self.torch.inference_mode():
            return self.model(self.torch.from_numpy(self.input_buffer[None]).to(self.device)).cpu().numpy()

    def close(self):
        pass


def predict_sample(runner, sample):
    prepare_input(sample, runner.config, out=runner.input_buffer)
    logits = runner.infer()
    return point_predictions(logits, sample, runner.config)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument('--checkpoint')
    model.add_argument('--engine')
    p.add_argument('--sample', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    if args.engine:
        from .tensorrt_runtime import TensorRTRunner
        runner = TensorRTRunner(args.engine)
    else:
        runner = TorchRunner(args.checkpoint, args.device)
    try:
        sample = load_sample(args.sample)
        prediction = predict_sample(runner, sample)
        np.savez(args.output, prediction=prediction, pixel_indices=sample['pixel_indices'],
                 policy=runner.config.policy, threshold=runner.config.threshold)
        print(f'Wrote {len(prediction)} point predictions')
    finally:
        runner.close()


if __name__ == '__main__':
    main()
