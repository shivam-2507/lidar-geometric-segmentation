"""Run on a CUDA host before collecting primary scores."""

from gpu import GPU
from src.hybrid.geometry import geometry_features
from engine import cfg
import numpy as np


def main():
    rng = np.random.default_rng(271)
    xy = rng.uniform(-2.5, 2.5, (2400, 2))
    plane = np.column_stack([xy, 0.025 * xy[:, 0]])
    cases = {
        "isolated": [[0, 0, 0], [5, 2, 2]],
        "duplicates": np.zeros((20, 3)),
        "collinear": [[0.01 * i, 0.01 * i, 0.01 * i] for i in range(25)],
        "vertical": np.column_stack([np.zeros(len(xy)), xy]),
        "inclined": plane,
        "outliers": np.vstack([plane, rng.uniform(-2, 2, (900, 3))]),
        "boundaries": np.array(
            [
                [x, y, 0]
                for x in [-0.5, -0.25, 0, 0.25, 0.5, 0.75]
                for y in [0, 0.25, 0.5, 0.75]
            ]
        ),
    }
    gpu = GPU(False)
    for name, x in cases.items():
        points = np.asarray(x, dtype=np.float32)
        ref = geometry_features(points, **cfg["geometry"])
        result = gpu.predict(dict(points=points), False, 1)
        np.testing.assert_array_equal(ref["ground_flag"], result)
        print(name, len(points), result.sum(), "passed")


if __name__ == "__main__":
    main()
