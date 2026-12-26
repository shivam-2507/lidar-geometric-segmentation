"""Replay C16-100 point-aligned disagreements on the three reserved validation scenes."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from learned.config import ModelConfig
from learned.preprocessing import validate_sample
from learned.targets import build_road_targets
from .analysis import OBJECT_SLICES
from .fusion import decisions
from .paired_return import predict_pair

DEFAULT_CACHE = Path('runs/c16-100-hybrid/frozen')
DEFAULT_OUTPUT = Path('runs/c16-100-hybrid/diagnostics')
PUBLIC_INDEX = Path('experiments/rtx5090/configs/hybrid/release-archives.json')
FREEZE = Path('runs/road-c16-100/freeze.json')
CHECKPOINT = '533e0f18eeeff700efd1933d2aabc38f59d824d71b44edf0c67cc76f28bffa7d'
CONFIG = ModelConfig(height=64, width=2650)
CUTS = (20, 40, 60)
BANDS = ('0-20', '20-40', '40-60', '60+')
METHODS = ('ml', 'original', 'independent', 'paired')
DEFINITIONS = {
    'eligible': 'road-v1 targets include semantic IDs 18/19 as positive and ignore IDs 0/20.',
    'sidewalk': 'Waymo semantic ID 22.',
    'curb': 'Waymo semantic ID 17.',
    'boundary_proxy': 'Both sides of a labeled road/nonroad transition between adjacent valid beams of the same return within 1 m in vehicle XYZ, including the azimuth seam.',
    **{k: f'Waymo semantic IDs {list(v)}.' for k, v in OBJECT_SLICES.items()},
    'inclined_surface_proxy': 'Plane-fit inclination 5 through 20 degrees from horizontal, fit valid, geometry confidence >= 0.05. Includes nonroad. Local fit can reflect an object or vehicle attitude.',
    'inclined_road_proxy': 'The inclined-surface proxy restricted to labeled road/lane points.',
    'distant': 'Vehicle-frame horizontal radius >= 60 m, both classes.',
    'distant_road': 'Road/lane subset of distant points.',
    'sparse_second': 'Return 2 points with at most one occupied beam among four immediate neighbors on its own return grid.',
    'invalid_fit': 'No usable voxel consensus plane.',
    'weak_valid_fit': 'Valid voxel plane with confidence < 0.05.',
    'geometry_up_against_ml': 'ML nonroad and signed continuous evidence q > 0.',
    'geometry_down_against_ml': 'ML road and signed continuous evidence q < 0.',
    'shared_beam_close': 'R2 and R1 at identical beam, physical XYZ separation <= 1 m.',
    'shared_beam_far': 'R2 and R1 at identical beam, physical XYZ separation > 1 m.',
    'no_first_beam': 'R2 beam without any R1 measurement at the same beam.',
}


def grid_slices(points, pixels, bounds, target):
    """Return point-order boundary and local support using real adjacent rays."""
    h, w = bounds
    idx = np.arange(len(points))
    row, col = pixels.T
    grid = np.full((h, w), -1, dtype=np.int32)
    grid[row, col] = idx
    boundary = np.zeros(len(idx), bool)
    support = np.zeros(len(idx), np.int8)
    for dy, dx in ((0, 1), (1, 0)):
        inside = row + dy < h
        a = idx[inside]
        b = grid[row[inside] + dy, (col[inside] + dx) % w]
        a, b = a[b >= 0], b[b >= 0]
        support[a] += 1
        support[b] += 1
        flip = (target[a] >= 0) & (target[b] >= 0) & (target[a] != target[b])
        a, b = a[flip], b[flip]
        delta = points[a] - points[b]
        near = np.einsum('ij,ij->i', delta, delta) <= 1.
        boundary[a[near]] = True
        boundary[b[near]] = True
    return boundary, support


def pair_slices(first, second):
    """Match identifiers, then measure separation using each return's own XYZ."""
    if (any(first[k].item() != second[k].item() for k in ('segment', 'timestamp', 'laser'))
            or (first['return_index'].item(), second['return_index'].item()) != (1, 2)
            or not np.array_equal(first['shape'], second['shape'])):
        raise ValueError('Mismatched physical return pair')
    w = int(first['shape'][1])
    ids = [p[:, 0].astype(np.int64) * w + p[:, 1] for p in (first['pixel_indices'], second['pixel_indices'])]
    _, a, b = np.intersect1d(*ids, return_indices=True, assume_unique=True)
    distance = np.full(len(ids[1]), np.nan)
    distance[b] = np.linalg.norm(first['points'][a] - second['points'][b], axis=1)
    return {'shared_beam_close': distance <= 1, 'shared_beam_far': distance > 1,
            'no_first_beam': ~np.isfinite(distance)}


def categories(s, target, pair):
    points, pixels = validate_sample(s, CONFIG)
    is_road = target == 1
    ml = s['ml'].astype(bool)
    valid = s['fit_valid']
    conf = s['geometry_confidence']
    slope = s['slope_deg']
    inclined = valid & (conf >= .05) & (slope >= 5.) & (slope <= 20.)
    radius = np.hypot(points[:, 0], points[:, 1])
    band = np.digitize(radius, CUTS)
    boundary, support = grid_slices(points, pixels, tuple(s['shape']), target)
    return {
        'eligible': np.ones(len(points), bool), 'sidewalk': s['semantic'] == 22,
        'curb': s['semantic'] == 17, 'boundary_proxy': boundary,
        **{name: np.isin(s['semantic'], ids) for name, ids in OBJECT_SLICES.items()},
        'inclined_surface_proxy': inclined, 'inclined_road_proxy': inclined & is_road,
        'distant': radius >= 60., 'distant_road': (radius >= 60.) & is_road,
        'sparse_second': (s['return_index'] == 2) & (support <= 1),
        'invalid_fit': ~valid, 'weak_valid_fit': valid & (conf < .05),
        'geometry_up_against_ml': (~ml) & (s['evidence'] > 0.),
        'geometry_down_against_ml': ml & (s['evidence'] < 0.),
        **{f'distance/{name}': band == i for i, name in enumerate(BANDS)},
        **pair,
    }


def summarize(counts):
    """Cell order is ground truth, original ML decision, compared decision."""
    c = counts.reshape(2, 2, 2)
    tn, fp, fn, tp = map(int, c.sum(axis=1).ravel())
    def ratio(a, b):
        return a / b if b else None
    return dict(labeled_points=int(c.sum()), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                road_iou=ratio(tp, tp+fp+fn), f1=ratio(2*tp, 2*tp+fp+fn),
                fpr=ratio(fp, fp+tn), recovered_true_road=int(c[1, 0, 1]),
                new_false_road=int(c[0, 0, 1]), corrected_false_road=int(c[0, 1, 0]),
                lost_true_road=int(c[1, 1, 0]))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_for_validation(cache):
    index = json.loads((cache / 'index.json').read_text())
    freeze = json.loads(FREEZE.read_text())
    config = json.loads((cache / 'config.json').read_text())
    expected = json.loads(PUBLIC_INDEX.read_text())['val']
    identities = [[r['segment'], r['timestamp'], r['return_index'], r['sha256']] for r in index]
    if (freeze['candidate_sha256'] != CHECKPOINT or config['checkpoint_sha256'] != CHECKPOINT
        or config['cohort'] != 'validation' or sorted(identities) != sorted(expected)
        or len(set(map(tuple, identities))) != len(identities)
        or {i[0] for i in identities} != set(freeze['val'])):
        raise ValueError('Require all identified C16-100 validation rows in the published cohort')
    return sorted(index, key=lambda r: (r['segment'], r['timestamp'], r['return_index']))


def load_evidence(cache, row):
    fields = ('shape', 'segment', 'timestamp', 'laser', 'return_index', 'points', 'pixel_indices',
              'ml_logit', 'context_logit', 'semantic', 'fit_valid', 'geometry_confidence',
              'slope_deg', 'evidence', *METHODS)
    path = cache / row['file']
    if digest(path) != row['cache_sha256']:
        raise ValueError(f'Changed point evidence: {path}')
    with np.load(path, allow_pickle=False) as f:
        sample = {k: f[k] for k in fields}
    if (any(sample[k].item() != row[k] for k in ('segment', 'timestamp', 'return_index'))
            or sample['laser'].item() != 1):
        raise ValueError('Cache identity differs from validation manifest')
    n = len(validate_sample(sample, CONFIG)[0])
    if any(sample[k].shape != (n,) for k in fields[7:]):
        raise ValueError('Misaligned semantic labels, scores or geometry')
    if any(not np.isfinite(sample[k]).all() for k in ('ml_logit', 'context_logit', 'evidence')):
        raise ValueError('Nonfinite scores')
    if sample['fit_valid'].dtype != np.bool_ or np.any(sample['evidence'][~sample['fit_valid']] != 0):
        raise ValueError('Invalid fits must have neutral evidence')
    return sample


def controls(s):
    """Isolate paired input at fixed weights/thresholds from changed operating points."""
    r2 = s['return_index'].item() == 2
    z, context, q = s['ml_logit'], s['context_logit'], s['evidence']
    return {
        'context_only_050': decisions(context, .5),
        'independent_at_paired_cutoffs': decisions(z + 4*q, .7 if r2 else .4),
        'paired_without_geometry': decisions(context, .7 if r2 else .4),
    }



TILE_CONFIG = dict(cell_m=2., half_extent_m=128., min_points=3, min_neighbors=3,
                   clearance_m=.15, transition_m=.60, max_logit_penalty=1.)


def tile_penalties(first_points, second_points, spec):
    """Estimate a background elevation from the median of adjacent supported R1 tile minima."""
    if spec != TILE_CONFIG:
        raise ValueError('Expected frozen local-height configuration')
    cell, extent = spec['cell_m'], spec['half_extent_m']
    side = int(2 * extent / cell)
    arrays = [np.asarray(first_points), np.asarray(second_points)]
    locations = []
    for xyz in arrays:
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError('Require finite vehicle-frame point positions')
        xy = xyz[:, :2]
        inside = ((xy[:, 0] >= -extent) & (xy[:, 0] < extent)
                  & (xy[:, 1] >= -extent) & (xy[:, 1] < extent))
        ij = np.floor(xy[inside] / cell).astype(np.int32) + side // 2
        locations.append((inside, ij[:, 0]*side + ij[:, 1]))
    inside, keys = locations[0]
    minima = np.full(side*side, np.inf, np.float32)
    np.minimum.at(minima, keys, arrays[0][inside, 2])
    support = np.bincount(keys, minlength=side*side)
    minima[support < spec['min_points']] = np.inf
    grid = np.pad(minima.reshape(side, side), 1, constant_values=np.inf)
    neighbors = np.stack([grid[i:i+side, j:j+side] for i in range(3) for j in range(3)
                          if (i, j) != (1, 1)], axis=-1).reshape(-1, 8)
    neighbors.sort(axis=1)
    count = np.isfinite(neighbors).sum(axis=1)
    # Lower median for even support. Infinity makes unsupported query tiles neutral.
    reference = neighbors[np.arange(side*side), np.maximum(0, (count-1)//2)]
    reference[count < spec['min_neighbors']] = np.inf
    output = []
    for xyz, (inside, keys) in zip(arrays, locations):
        penalty = np.zeros(len(xyz), dtype=np.float32)
        height = xyz[inside, 2] - reference[keys]
        penalty[inside] = np.clip((height-spec['clearance_m'])/spec['transition_m'], 0, 1)
        output.append(penalty)
    return tuple(output)


def candidate_scores(first, second, base_logits, spec):
    """Correct an independent R1 and contextual R2 point score at their own XYZ."""
    if spec['method'] == 'context_calibrated':
        return tuple(base_logits)
    if spec['method'] != 'tile_suppression':
        raise ValueError('Unknown C16-100 candidate')
    params = spec['tile']
    penalty = tile_penalties(first['points'], second['points'], params)
    if len(base_logits) != 2 or any(z.shape != q.shape or not np.isfinite(z).all()
                                    for z, q in zip(base_logits, penalty)):
        raise ValueError('Expected finite point-aligned logits for each return')
    return tuple(z - params['max_logit_penalty']*q for z, q in zip(base_logits, penalty))


def predict_candidate_pair(runner, first, second, spec):
    """Live inference including point validation, R2 overlay and the frozen correction."""
    if (spec.get('schema') != (2 if spec.get('method') == 'tile_suppression' else 1)
            or spec['policy'] != 'road-v1' or spec['second_input'] != 'context'
            or spec['weights'] != [0, 0] or spec['thresholds'] != [.5, .7]):
        raise ValueError('Unexpected C16-100 candidate operating point')
    base = predict_pair(runner, first, second, spec)
    return candidate_scores(first, second, base, spec)


def study_specs(cache):
    common = dict(schema=1, checkpoint_sha256=CHECKPOINT, policy='road-v1',
                  selected_on=json.loads(FREEZE.read_text())['val'],
                  cohort_index_sha256=digest(cache/'index.json'), second_input='context',
                  weights=[0, 0], thresholds=[.5, .7], geometry={})
    return {
        'context_calibrated': dict(**common, method='context_calibrated'),
        'tile_suppression': dict(common, schema=2, method='tile_suppression', tile=TILE_CONFIG),
    }


def candidate_predictions(pair, specs):
    first, second = pair
    base = (first['ml_logit'], second['context_logit'])
    results = [{}, {}]
    for name, spec in specs.items():
        for ret, score in enumerate(candidate_scores(first, second, base, spec)):
            results[ret][name] = decisions(score, spec['thresholds'][ret])
    for ret, s in enumerate(pair):
        for name, thresholds in [('independent_ml_050_070', (.5, .7)),
                                 ('independent_ml_040_040', (.4, .4))]:
            results[ret][name] = decisions(s['ml_logit'], thresholds[ret])
    return results

def run(args):
    cache, out = args.cache, args.output
    rows = rows_for_validation(cache)
    candidate = args.stage == 'candidates'
    specs = study_specs(cache) if candidate else {}
    counts = defaultdict(lambda: defaultdict(lambda: np.zeros(8, np.int64)))
    for pos in range(0, len(rows), 2):
        pair = [load_evidence(cache, r) for r in rows[pos:pos+2]]
        matches = pair_slices(*pair)
        candidate_masks = candidate_predictions(pair, specs) if candidate else ({}, {})
        for r, s, study_masks in zip(rows[pos:pos+2], pair, candidate_masks):
            target, scored = build_road_targets(s['semantic'])
            ret = r['return_index']
            masks = categories(s, target, matches if ret == 2 else {})
            masks.update({f'segment/{r["segment"]}': masks['eligible'],
                          f'return/{ret}': masks['eligible'],
                          f'segment_return/{r["segment"]}/{ret}': masks['eligible']})
            masks = {name: mask & scored for name, mask in masks.items()}
            if candidate:
                pred = study_masks
            else:
                pred = {name: s[name] for name in METHODS}
                pred.update(controls(s))
            for method, decision in pred.items():
                code = 4 * target + 2 * s['ml'].astype(np.int64) + decision
                for name, mask in masks.items():
                    counts[method][name] += np.bincount(code[mask], minlength=8)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(scope='validation', checkpoint_sha256=CHECKPOINT, split_manifest_sha256=digest(PUBLIC_INDEX),
                  index_sha256=digest(cache / 'index.json'), eligible_slices_overlap=True,
                  definitions=DEFINITIONS, rows=rows, controls={
                      'context_only_050': 'R1 independent / R2 context, weights 0/0, cutoffs .5/.5',
                      'independent_at_paired_cutoffs': 'independent, weights 4/4, cutoffs .4/.7',
                      'paired_without_geometry': 'context, weights 0/0, cutoffs .4/.7'},
                  methods={m: {k: summarize(v) for k, v in slices.items()} for m, slices in counts.items()})
    if candidate:
        report['controls'] = {'independent_ml_050_070': 'independent, weights 0/0, cutoffs .5/.7',
                              'independent_ml_040_040': 'independent, weights 0/0, cutoffs .4/.4'}
        report['candidate_configurations'] = specs
        for name, spec in specs.items():
            with (out / f'{name}.json').open('x') as f:
                json.dump(spec, f, indent=2)
                f.write('\n')
    filename = 'candidates.json' if candidate else 'failure_modes.json'
    with (out / filename).open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['diagnose', 'candidates'], default='diagnose')
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args())
