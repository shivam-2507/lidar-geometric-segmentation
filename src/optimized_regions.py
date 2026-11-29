"""Exact radius-two connected components for a fresh integer voxel grid."""
from itertools import product
from math import prod

import numpy as np


def indexed_regions(cells):
    """Return the reference union roots, or None for unsupported coordinates.

    Sorting voxel addresses enables vectorized search for each neighbor offset.
    Process each undirected edge at the first endpoint in *insertion* order,
    retaining that endpoint's root, as in VoxelUF's original union traversal.
    """
    if not cells:
        return {}
    keys = np.asarray(cells)
    if keys.shape != (len(cells), 3) or keys.dtype.kind != 'i':
        return None
    low = keys.min(axis=0)
    # Two empty layers at each boundary prevent integer address wraparound.
    # Check in Python integers before performing array arithmetic in int64.
    widths = [int(hi) - int(lo) + 5 for lo, hi in zip(low, keys.max(axis=0))]
    if prod(widths) >= np.iinfo(np.int64).max:
        return None
    x, y, z = (keys.astype(np.int64, copy=False) - low + 2).T
    stride_x, stride_y = widths[1] * widths[2], widths[2]
    addresses = x * stride_x + y * stride_y + z
    order = np.argsort(addresses)
    sorted_addresses = np.append(addresses[order], np.iinfo(np.int64).max)
    starts, ends = [], []
    for dx, dy, dz in product(range(-2, 3), repeat=3):
        if (dx, dy, dz) <= (0, 0, 0):
            continue
        targets = sorted_addresses[:-1] + (dx * stride_x + dy * stride_y + dz)
        positions = np.searchsorted(sorted_addresses, targets)
        hits = np.flatnonzero(sorted_addresses[positions] == targets)
        left, right = order[hits], order[positions[hits]]
        starts.append(np.minimum(left, right))
        ends.append(np.maximum(left, right))

    starts, ends = np.concatenate(starts), np.concatenate(ends)
    traversal = np.argsort(starts, kind='stable')
    parent = list(range(len(cells)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(starts[traversal].tolist(), ends[traversal].tolist()):
        parent[root(b)] = root(a)
    return {cell: cells[root(i)] for i, cell in enumerate(cells)}
