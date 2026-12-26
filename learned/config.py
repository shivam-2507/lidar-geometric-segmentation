"""Serializable inference contract shared by training and deployment."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import math


@dataclass(frozen=True)
class ModelConfig:
    height: int
    width: int
    channels: int = 16
    xyz_scale: float = 75.0
    threshold: float = 0.5
    policy: str = 'road-v1'
    schema: int = 1

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in (self.height, self.width, self.channels)):
            raise ValueError('Image dimensions and channels must be positive integers')
        if self.height < 4 or self.width < 4:
            raise ValueError('Image dimensions must be at least four')
        if not math.isfinite(self.xyz_scale) or self.xyz_scale <= 0:
            raise ValueError('xyz_scale must be positive and finite')
        if not 0 < self.threshold < 1 or self.policy != 'road-v1' or self.schema != 1:
            raise ValueError('Unsupported threshold, policy or schema')

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + '\n')

    @classmethod
    def from_dict(cls, values):
        # The expanded-cohort trainer serialized these optional feature settings
        # even for the original four-channel input contract.
        values = dict(values)
        if values.pop('extra_features', []) not in ([], ()) or values.pop('z_scale', None) is not None:
            raise ValueError('This runtime requires the four-channel XYZ/valid checkpoint')
        return cls(**values)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


def main():
    import argparse
    import numpy as np
    p = argparse.ArgumentParser(description='Derive static image dimensions from one prepared scan')
    p.add_argument('--sample', required=True)
    p.add_argument('--channels', type=int, default=16)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    with np.load(args.sample, allow_pickle=False) as sample:
        height, width = map(int, sample['shape'])
    ModelConfig(height, width, channels=args.channels).save(args.output)


if __name__ == '__main__':
    main()
