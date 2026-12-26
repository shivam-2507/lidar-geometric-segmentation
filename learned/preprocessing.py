"""Vectorized calibrated XYZ -> fixed organized image, preserving point order."""
import numpy as np
from .targets import build_road_targets


def validate_sample(sample, config):
    xyz = np.asarray(sample['points'])
    pixels = np.asarray(sample['pixel_indices'])
    shape = tuple(np.asarray(sample['shape']).tolist())
    if shape != (config.height, config.width):
        raise ValueError(f'Expected {(config.height, config.width)}, got {shape}; do not resize scans')
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Expected finite N x 3 calibrated XYZ')
    if pixels.shape != (len(xyz), 2) or not np.issubdtype(pixels.dtype, np.integer):
        raise ValueError('Expected integer N x 2 pixel indices aligned with XYZ')
    if np.any(pixels < 0) or np.any(pixels[:, 0] >= shape[0]) or np.any(pixels[:, 1] >= shape[1]):
        raise ValueError('Pixel indices out of bounds')
    flat = pixels[:, 0].astype(np.int64) * shape[1] + pixels[:, 1].astype(np.int64)
    if len(flat) > 1 and np.any(flat[1:] <= flat[:-1]):
        raise ValueError('Pixels must be unique and in row-major order')
    return xyz, pixels


def prepare_input(sample, config, out=None):
    xyz, pixels = validate_sample(sample, config)
    if out is None:
        out = np.empty((4, config.height, config.width), dtype=np.float32)
    if out.shape != (4, config.height, config.width) or out.dtype != np.float32:
        raise ValueError('Invalid reusable input buffer')
    out.fill(0)
    r, c = pixels.T
    out[:3, r, c] = (xyz / config.xyz_scale).T
    out[3, r, c] = 1.0
    return out


def prepare_target(sample, config):
    _, pixels = validate_sample(sample, config)
    labels = sample['semantic_labels']
    if np.asarray(labels).shape != (len(pixels),):
        raise ValueError('Semantic labels must align with points')
    targets, _ = build_road_targets(labels)
    image = np.full((config.height, config.width), -1, dtype=np.int64)
    image[pixels[:, 0], pixels[:, 1]] = targets
    return image


def point_predictions(logits, sample, config):
    """Binary policy predictions, in the exact input point order (including unlabeled)."""
    _, pixels = validate_sample(sample, config)
    logits = np.asarray(logits).reshape(config.height, config.width)
    cutoff = np.log(config.threshold / (1 - config.threshold))
    return (logits[pixels[:, 0], pixels[:, 1]] >= cutoff).astype(np.uint8)
