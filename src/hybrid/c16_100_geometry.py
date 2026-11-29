"""Optional exact integer-row indexing for the source-pinned voxel geometry."""
from importlib.util import module_from_spec, spec_from_file_location
from math import prod

import numpy as np

from . import geometry


def unique_grid_rows(rows, *, return_index=False, return_inverse=False, return_counts=False,
                     axis=None):
    """Pack in lexicographic order when every row address fits signed int64."""
    options = dict(return_index=return_index, return_inverse=return_inverse,
                   return_counts=return_counts)
    if axis != 0 or rows.ndim != 2 or not rows.size or rows.dtype.kind != 'i':
        return np.unique(rows, axis=axis, **options)
    low, high = rows.min(axis=0), rows.max(axis=0)
    widths = [int(b) - int(a) + 1 for a, b in zip(low, high)]
    if prod(widths) > np.iinfo(np.int64).max:
        return np.unique(rows, axis=axis, **options)
    columns = rows.astype(np.int64, copy=False).T
    addresses = columns[0] - low[0]
    for col, width, minimum in zip(columns[1:], widths[1:], low[1:]):
        addresses *= width
        addresses += col - minimum
    # NumPy's first-occurrence and inverse semantics preserve the RANSAC RNG order.
    _, first, *extras = np.unique(addresses, return_index=True,
                                  return_inverse=return_inverse, return_counts=return_counts)
    keys = rows[first]
    result = (keys, first, *extras) if return_index else (keys, *extras)
    return result if any(options.values()) else keys


class _GridNumpy:
    unique = staticmethod(unique_grid_rows)

    def __getattr__(self, name):
        return getattr(np, name)


def _indexed_geometry():
    # Historical freeze files hash geometry.py byte-for-byte. Import that implementation
    # into a private namespace so only its integer unique calls use the new kernel.
    # All existing callers, including concurrent reference calls, keep their NumPy.
    spec = spec_from_file_location(__package__ + '._indexed_geometry', geometry.__file__)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.np = _GridNumpy()
    return module.geometry_features


geometry_features = _indexed_geometry()
