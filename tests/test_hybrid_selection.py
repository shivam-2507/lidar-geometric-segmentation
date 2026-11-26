"""The validation threshold sweep must count exactly the deployed decisions."""
import numpy as np

from src.hybrid.experiment import grid_cutoffs
from src.hybrid.fusion import decisions


def test_threshold_sweep_at_float32_boundaries():
    thresholds = [.3, .4, .5, .6, .7]
    cuts = grid_cutoffs(thresholds, np.float32)
    x = np.r_[np.nextafter(cuts, np.float32(-np.inf)), cuts, np.nextafter(cuts, np.float32(np.inf))]
    bins = np.searchsorted(cuts, x, side='right')
    for i, threshold in enumerate(thresholds):
        np.testing.assert_array_equal(bins > i, decisions(x, threshold))
