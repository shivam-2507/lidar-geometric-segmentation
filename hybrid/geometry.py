"""Deterministic voxel RANSAC/PCA evidence on a single calibrated return.

All output rows retain the input point order. Coordinates are vehicle-frame
meters (+z up). Absent continuous measurements use NaN, absent support uses
zero. Confidence is a fit-quality weight, not a calibrated road probability.
"""
from itertools import combinations
from math import comb

import numpy as np

from geometric.region_growing import VoxelUF
from geometric.voxelizer import voxelize


def _triplets(rng, groups, count, iterations):
    """Enumerate small sets, otherwise draw independent uniform distinct triples."""
    if comb(count, 3) <= iterations:
        choices = np.array(list(combinations(range(count), 3)))
        return np.broadcast_to(choices, (groups, *choices.shape))
    shape = (groups, iterations)
    first = rng.integers(count, size=shape)
    second = rng.integers(count - 1, size=shape)
    second += second >= first
    third = rng.integers(count - 2, size=shape)
    third += third >= np.minimum(first, second)
    third += third >= np.maximum(first, second)
    return np.stack((first, second, third), axis=-1)


def _fit_planes(xyz, rng, iterations, distance_threshold):
    # Translate before projecting to keep numerical precision away from the origin.
    groups, count, _ = xyz.shape
    local = xyz - xyz[:, :1]
    sample = _triplets(rng, groups, count, iterations)
    triples = local[np.arange(groups)[:, None, None], sample]
    a = triples[:, :, 1] - triples[:, :, 0]
    b = triples[:, :, 2] - triples[:, :, 0]
    normals = np.cross(a, b)
    magnitude = np.linalg.norm(normals, axis=-1)
    usable = magnitude > 1e-10 * np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    normals /= np.where(usable, magnitude, 1.0)[:, :, None]
    offset = np.einsum('gsi,gsi->gs', normals, triples[:, :, 0])
    distances = np.einsum('gsi,gpi->gsp', normals, local) - offset[:, :, None]
    consensus = (np.abs(distances) < distance_threshold) & usable[:, :, None]
    best = np.argmax(consensus.sum(axis=-1), axis=1)
    inliers = consensus[np.arange(groups), best]
    n = inliers.sum(axis=1)
    center = np.einsum('gp,gpi->gi', inliers, local) / np.maximum(n[:, None], 1)
    centered = (local - center[:, None]) * inliers[:, :, None]
    covariance = np.einsum('gpi,gpj->gij', centered, centered) / np.maximum(n[:, None, None] - 1, 1)
    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(values, 0)
    valid = (n >= 3) & (values[:, 1] > 1e-12 * values[:, 2])
    normal = vectors[:, :, 0].copy()
    # Choose upward normal, breaking ties lexicographically for exactly vertical planes.
    flip = ((normal[:, 2] < 0) | ((normal[:, 2] == 0) &
            ((normal[:, 1] < 0) | ((normal[:, 1] == 0) & (normal[:, 0] < 0)))))
    normal[flip] *= -1
    return valid, n, center + xyz[:, 0], normal, values


def _regions(keys, ground):
    size = np.zeros(len(keys), dtype=np.int32)
    ids = np.flatnonzero(ground)
    cells = [tuple(row) for row in keys[ids].tolist()]
    membership = VoxelUF().group_voxels({key: {'is_ground': True} for key in cells})
    counts = {}
    for root in membership.values():
        counts[root] = counts.get(root, 0) + 1
    size[ids] = [counts[membership[key]] for key in cells]
    return size


def _height_residual(points, center, normal, anchor):
    """Use a lower-quartile predicted elevation from >=3 surrounding 2 m tiles."""
    result = np.full(len(points), np.nan, dtype=np.float32)
    ids = np.flatnonzero(anchor)
    if not len(ids):
        return result
    edge = 2.0
    tile = np.floor(center[ids, :2] / edge).astype(np.int64)
    # Select the lowest supported plane in each tile at the common tile center.
    dz_dxy = -normal[ids, :2] / normal[ids, 2:3]
    height = center[ids, 2] + np.einsum('ij,ij->i', (tile + 0.5) * edge - center[ids, :2], dz_dxy)
    order = np.argsort(height, kind='stable')
    tile_keys, first = np.unique(tile[order], axis=0, return_index=True)
    lookup = {tuple(key): int(ids[order[i]]) for key, i in zip(tile_keys.tolist(), first)}
    point_tiles, inverse = np.unique(np.floor(points[:, :2] / edge).astype(np.int64),
                                     axis=0, return_inverse=True)
    offsets = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    neighbors = np.array([[lookup.get((x + dx, y + dy), -1) for dx, dy in offsets]
                          for x, y in point_tiles.tolist()], dtype=np.int64)
    count = (neighbors >= 0).sum(axis=1)
    inverse = inverse.reshape(-1)
    for start in range(0, len(points), 8192):
        rows = np.arange(start, min(start + 8192, len(points)))
        rows = rows[count[inverse[rows]] >= 3]
        tile_id = inverse[rows]
        refs = neighbors[tile_id]
        # Use each anchor's plane at the query point, so a sloping road stays continuous.
        ref_id = np.where(refs >= 0, refs, ids[0])
        xy_delta = points[rows, None, :2] - center[ref_id, :2]
        dz = -np.einsum('pri,pri->pr', xy_delta, normal[ref_id, :2]) / normal[ref_id, 2]
        z = np.where(refs >= 0, center[ref_id, 2] + dz, np.inf)
        z.sort(axis=1)
        rank = (count[tile_id] - 1) // 4
        result[rows] = points[rows, 2] - z[np.arange(len(rows)), rank]
    return result


def geometry_features(points, *, voxel_size=0.5, iterations=100, distance_threshold=0.1,
                      angle_threshold=10.0, seed=0):
    """Compute label-free geometry for every point, including invalid fits.

    The consensus tie-break is the first candidate. Candidate triplets never
    repeat indices. Within each voxel points are lexicographically ordered so
    input permutations preserve the fit. PCA uses the pre-refinement consensus.
    """
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('points must be finite [N,3] vehicle-frame XYZ')
    if not (np.isfinite(voxel_size) and voxel_size > 0 and
            np.isfinite(distance_threshold) and distance_threshold > 0 and
            np.isfinite(angle_threshold) and 0 <= angle_threshold <= 90 and
            isinstance(iterations, (int, np.integer)) and iterations > 0):
        raise ValueError('invalid geometry settings')
    keys, inverse, counts = np.unique(voxelize(xyz, voxel_size), axis=0,
                                      return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0], inverse))
    starts = np.cumsum(counts) - counts
    n_cells = len(keys)
    fit_valid = np.zeros(n_cells, dtype=bool)
    center = np.full((n_cells, 3), np.nan)
    normal = np.full((n_cells, 3), np.nan)
    eigenvalues = np.full((n_cells, 3), np.nan)
    inlier_count = np.zeros(n_cells, dtype=int)
    rng = np.random.default_rng(seed)
    for count in np.unique(counts[counts >= 3]):
        cells = np.flatnonzero(counts == count)
        # Bound the temporary [groups,candidates,points] consensus matrix.
        batch = max(1, 300000 // (int(count) * min(iterations, comb(int(count), 3))))
        for start in range(0, len(cells), batch):
            chosen = cells[start:start + batch]
            point_ids = order[starts[chosen, None] + np.arange(count)]
            valid, n, c, v, eig = _fit_planes(xyz[point_ids], rng, iterations, distance_threshold)
            good = chosen[valid]
            fit_valid[good] = True
            center[good], normal[good] = c[valid], v[valid]
            eigenvalues[good], inlier_count[good] = eig[valid], n[valid]

    angle = np.degrees(np.arccos(np.clip(normal[:, 2], 0, 1)))
    ground = fit_valid & (angle < angle_threshold)
    fraction = np.where(fit_valid, inlier_count / counts, np.nan)
    variation = eigenvalues[:, 0] / eigenvalues.sum(axis=1)
    planarity = (eigenvalues[:, 1] - eigenvalues[:, 0]) / eigenvalues[:, 2]
    support = np.minimum(1.0, np.maximum(0, inlier_count - 2) / 6.0)
    confidence = np.where(fit_valid, fraction * planarity * support, 0)
    region_size = _regions(keys, ground)
    anchor = ground & (inlier_count >= 6) & (fraction >= 0.7) & (confidence >= 0.05)
    height = _height_residual(xyz, center, normal, anchor)
    distance = np.abs(np.einsum('ij,ij->i', xyz - center[inverse], normal[inverse]))
    return {
        'fit_valid': fit_valid[inverse],
        'ground_flag': ground[inverse],
        'normal': normal[inverse].astype(np.float32),
        'surface_variation': variation[inverse].astype(np.float32),
        'slope_deg': angle[inverse].astype(np.float32),
        'plane_distance_m': distance.astype(np.float32),
        'inlier_fraction': fraction[inverse].astype(np.float32),
        'geometry_confidence': confidence[inverse].astype(np.float32),
        'height_residual_m': height,
        'height_valid': np.isfinite(height),
        'has_region': ground[inverse],
        'region_size': region_size[inverse],
        'point_count': counts[inverse].astype(np.int32),
    }
