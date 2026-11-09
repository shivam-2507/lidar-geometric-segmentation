# Placeholder for constructing supervised targets from original semantic labels.
# Define an explicit ground-class policy before producing binary targets.
# Semantic ID 0 is unlabeled, not non-ground; apply the same labeled_mask to
# supervised inputs and labels. No semantic-to-ground mapping is defined here.
import numpy as np


ROAD_IDS = (18, 19)
IGNORE_IDS = (0, 20)
IGNORE_INDEX = -1


def build_road_targets(semantic_labels):
    """Return road/non-road targets and a mask of usable supervision.

    Targets:
         1 = road
         0 = non-road
        -1 = ignored

    Both returned arrays preserve the original point order.
    """
    labels = np.asarray(semantic_labels)

    if labels.ndim != 1:
        raise ValueError("Expected one semantic label per point.")

    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError("Semantic labels must be integer Waymo IDs.")

    if np.any((labels < 0) | (labels > 22)):
        raise ValueError("Found an unexpected Waymo semantic ID.")

    supervision_mask = ~np.isin(labels, IGNORE_IDS)

    targets = np.full(labels.shape, IGNORE_INDEX, dtype=np.int64)

    targets[supervision_mask] = np.isin(
        labels[supervision_mask], ROAD_IDS
    ).astype(np.int64)

    return targets, supervision_mask