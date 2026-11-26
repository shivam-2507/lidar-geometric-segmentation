"""Point-aligned log-odds corrections for the Waymo road-v1 classifier."""
from dataclasses import dataclass

import numpy as np


# Column zero is a fixed offset. All other columns are multiplied by fit
# confidence, including the conditional intercept and neural-score terms.
FEATURE_NAMES = (
    'base_logit', 'fit_confidence', 'logit_scaled', 'road_probability',
    'ground_flag', 'normal_x', 'normal_y', 'normal_z', 'surface_variation',
    'slope', 'local_plane_distance', 'inlier_fraction', 'voxel_support',
    'height_valid', 'signed_height', 'has_region', 'region_support',
)


def _logits(values):
    values = np.asarray(values)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError('Expected one finite neural logit per point')
    return values.astype(np.result_type(values.dtype, np.float32), copy=False)


def sigmoid(logits):
    """Stable probability conversion without clipping the source log odds."""
    x = np.asarray(logits)
    if not np.isfinite(x).all():
        raise ValueError('Expected finite logits')
    t = np.exp(-np.abs(x.astype(np.result_type(x.dtype, np.float32), copy=False)))
    return np.where(x >= 0, 1 / (1 + t), t / (1 + t))


def decisions(logits, threshold=0.5):
    if not 0 < threshold < 1:
        raise ValueError('Threshold must be inside (0, 1)')
    return (_logits(logits) >= np.log(threshold / (1 - threshold))).astype(np.uint8)


def retained_mask(logits, margin=0.0, threshold=0.5):
    """Retain points at least margin probability units from the cutoff."""
    if not 0 < threshold < 1 or not 0 <= margin <= 1:
        raise ValueError('Invalid decision threshold or rejection margin')
    return np.abs(sigmoid(_logits(logits)) - threshold) >= margin


def _mask(g, key, n):
    values = np.asarray(g[key])
    if values.shape != (n,) or values.dtype != np.bool_:
        raise ValueError(f'Expected a point-aligned boolean {key} mask')
    return values


def _field(g, key, valid):
    """Convert a masked scalar diagnostic to dense float32 with neutral zero."""
    values = np.asarray(g[key], np.float32)
    if values.shape != valid.shape or not np.all(np.isfinite(values) | ~valid):
        raise ValueError(f'Invalid or misaligned geometry field {key}')
    return np.where(valid, values, np.float32(0))


def _confidence(g, valid):
    confidence = _field(g, 'geometry_confidence', valid)
    if np.any((confidence < 0) | (confidence > 1)):
        raise ValueError('Geometry confidence must be in [0,1]')
    return confidence


def _region_support(g, valid):
    size = _field(g, 'region_size', valid)
    if np.any(size[valid] < 1):
        raise ValueError('Region sizes must be positive at member points')
    return np.minimum(np.log1p(size) / np.float32(np.log(33)), 1)


def rule_evidence(geometry, method='rule'):
    """Bounded signed corrections, evaluated on the same original point rows.

    The binary ablation deliberately gives equal weight to every valid tilt
    classification. The continuous scores use the independent fit reliability.
    Thresholds, positive/negative balance and scales are design constants;
    they are hypotheses to evaluate, not calibrated likelihood ratios.
    """
    n = len(geometry['fit_valid'])
    valid = _mask(geometry, 'fit_valid', n)
    if method == 'binary':
        ground = _mask(geometry, 'ground_flag', n)
        return np.where(valid, np.where(ground, 1, -1), 0).astype(np.float32)
    if method not in ('pca', 'height', 'rule'):
        raise ValueError(f'Unknown evidence method {method!r}')
    confidence = _confidence(geometry, valid)
    if method in ('pca', 'rule'):
        slope = _field(geometry, 'slope_deg', valid)
        residual = _field(geometry, 'plane_distance_m', valid)
        tilt = np.clip((slope - 10) / 35, 0, 1)
        distance = np.clip((residual - 0.10) / 0.30, 0, 1)
        surface_support = (1 - tilt) * (1 - distance)
        surface_penalty = np.maximum(tilt, distance)
        if method == 'pca':
            return confidence * (0.25 * surface_support - surface_penalty)
    if method in ('height', 'rule'):
        height_valid = _mask(geometry, 'height_valid', n) & valid
        height = _field(geometry, 'height_residual_m', height_valid)
        departure = np.clip((np.abs(height) - 0.15) / 0.60, 0, 1)
        connected = _region_support(geometry, _mask(geometry, 'has_region', n) & valid)
        height_support = height_valid * connected * (1 - departure)
        if method == 'height':
            return confidence * (0.25 * height_support - departure)
    return confidence * (0.25 * surface_support * height_support -
                         np.maximum(surface_penalty, departure))


def design_matrix(logits, geometry):
    """Fixed physical scales. No statistics or labels are read from evaluation rows.

    Sign convention for normals is z-up (set by the geometry extractor).
    Support counts saturate at 32. Absolute residuals saturate at 0.4 m,
    signed height at ±0.75 m, and slope at 90 degrees. The eigenvalue ratio
    lambda_min / sum(lambda) lies in [0,1/3]. Continuous ML terms include a
    clipped logit divided by 8 and the original sigmoid probability.
    """
    logits = _logits(logits)
    n = len(logits)
    valid = _mask(geometry, 'fit_valid', n)
    confidence = _confidence(geometry, valid)
    height_valid = _mask(geometry, 'height_valid', n) & valid
    region = _mask(geometry, 'has_region', n) & valid
    normal = np.asarray(geometry['normal'], np.float32)
    if normal.shape != (n, 3) or not np.all(np.isfinite(normal) | ~valid[:, None]):
        raise ValueError('Invalid or misaligned plane normals')
    x = np.empty((n, len(FEATURE_NAMES)), np.float32)
    x[:, 0] = logits
    x[:, 1] = 1
    x[:, 2] = np.clip(logits / 8, -1, 1)
    x[:, 3] = sigmoid(logits)
    x[:, 4] = _mask(geometry, 'ground_flag', n)
    x[:, 5:8] = np.where(valid[:, None], normal, 0)
    x[:, 8] = np.clip(3 * _field(geometry, 'surface_variation', valid), 0, 1)
    x[:, 9] = np.clip(_field(geometry, 'slope_deg', valid) / 90, 0, 1)
    x[:, 10] = np.clip(_field(geometry, 'plane_distance_m', valid) / 0.4, 0, 1)
    x[:, 11] = np.clip(_field(geometry, 'inlier_fraction', valid), 0, 1)
    count = _field(geometry, 'point_count', valid)
    x[:, 12] = np.log1p(np.clip(count, 0, 32)) / np.log(33)
    x[:, 13] = height_valid
    x[:, 14] = np.clip(_field(geometry, 'height_residual_m', height_valid) / 0.75, -1, 1)
    x[:, 15] = region
    x[:, 16] = _region_support(geometry, region)
    x[:, 1:] *= confidence[:, None]
    return x


@dataclass(frozen=True)
class LogisticFusion:
    coefficients: np.ndarray

    def __post_init__(self):
        coef = np.asarray(self.coefficients, np.float64)
        if coef.shape != (len(FEATURE_NAMES) - 1,) or not np.isfinite(coef).all():
            raise ValueError('Invalid logistic coefficients')
        object.__setattr__(self, 'coefficients', coef)

    def to_dict(self):
        return dict(schema=1, features=list(FEATURE_NAMES), coefficients=self.coefficients.tolist())

    @classmethod
    def from_dict(cls, data):
        if data['schema'] != 1 or tuple(data['features']) != FEATURE_NAMES:
            raise ValueError('Unsupported fusion model schema')
        return cls(data['coefficients'])


def fit_logistic(x, targets, l2=0.01, max_iter=40):
    """Fit an L2-regularized log-odds correction on disjoint fusion-training rows.

    The caller enforces segment provenance before constructing this matrix.
    Ignore index -1 carries no supervision. Newton steps use the exact
    penalized Hessian and objective-decreasing backtracking.
    """
    x = np.asarray(x)
    targets = np.asarray(targets)
    if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or not np.isfinite(x).all():
        raise ValueError('Expected a finite fusion design matrix')
    if targets.shape != (len(x),) or not np.isin(targets, [-1, 0, 1]).all():
        raise ValueError('Expected aligned road-v1 targets')
    if not np.isfinite(l2) or l2 <= 0 or max_iter < 1:
        raise ValueError('Expected positive regularization and iterations')
    keep = targets != -1
    y = targets[keep].astype(np.float64)
    if len(np.unique(y)) != 2:
        raise ValueError('Both labeled classes are required for fitting')
    x = np.ascontiguousarray(x[keep], dtype=np.float64)
    offset, features = x[:, 0], x[:, 1:]
    w = np.zeros(features.shape[1])
    ridge = l2 * np.eye(len(w))

    def loss(coef, scores):
        # For y=1, softplus(-scores); for y=0, softplus(scores).
        return np.logaddexp(0, (1 - 2 * y) * scores).mean() + l2 * np.dot(coef, coef) / 2

    scores = offset.copy()
    for _ in range(max_iter):
        p = sigmoid(scores)
        gradient = (features.T @ (p - y)) / len(y) + l2 * w
        if np.max(np.abs(gradient)) < 1e-7:
            break
        hessian = features.T @ ((p * (1 - p))[:, None] * features) / len(y) + ridge
        step = np.linalg.solve(hessian, gradient)
        delta = features @ step
        initial = loss(w, scores)
        scale = 1.0
        while loss(w - scale * step, scores - scale * delta) > initial:
            scale *= 0.5
            if scale < 1e-10:
                raise RuntimeError('Logistic line search failed')
        w -= scale * step
        scores -= scale * delta
    return LogisticFusion(w)


def fused_logits(logits, geometry=None, method='ml', weight=1.0, model=None):
    """Return logits in point order. The ML-only path needs no geometry."""
    logits = _logits(logits)
    if method == 'ml':
        return logits
    if geometry is None or np.shape(geometry['fit_valid']) != logits.shape:
        raise ValueError('Geometry and logits must share the same point order and length')
    if method == 'learned':
        if not isinstance(model, LogisticFusion):
            raise ValueError('Learned fusion requires a fitted LogisticFusion')
        x = design_matrix(logits, geometry)
        correction = x[:, 1:] @ model.coefficients.astype(x.dtype)
        return logits + correction
    if not np.isfinite(weight) or weight < 0:
        raise ValueError('Expected a finite, nonnegative geometry weight')
    return logits + weight * rule_evidence(geometry, method)
