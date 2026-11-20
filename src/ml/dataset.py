"""SDK-free training from prepared, calibrated, organized scan archives."""
import torch
from torch.utils.data import Dataset
from .preprocessing import prepare_input, prepare_target
from .splits import load_manifest
from .predict import load_sample


class ScanDataset(Dataset):
    def __init__(self, manifest, split, config):
        self.rows = [r for r in load_manifest(manifest) if r['split'] == split]
        if not self.rows:
            raise ValueError(f'No samples in {split}')
        self.config = config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        sample = load_sample(row['path'])
        if str(sample['segment'].item()) != row['segment']:
            raise ValueError('Archive segment disagrees with manifest')
        return (torch.from_numpy(prepare_input(sample, self.config)),
                torch.from_numpy(prepare_target(sample, self.config)))
