"""Score a checkpoint on a segment-disjoint manifest split."""
import argparse
import json
from pathlib import Path
from torch.utils.data import DataLoader
from .dataset import ScanDataset
from .train import load_checkpoint, evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    model, config, _ = load_checkpoint(args.checkpoint, args.device)
    data = ScanDataset(args.manifest, args.split, config)
    metrics = evaluate(model, DataLoader(data, batch_size=1), args.device, config)
    result = dict(split=args.split, samples=len(data), segments=len({r['segment'] for r in data.rows}),
                  policy=config.policy, threshold=config.threshold, metrics=metrics)
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
