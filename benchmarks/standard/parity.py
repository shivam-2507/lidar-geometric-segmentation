import json
import sys
from collections import defaultdict
import numpy as np
from engine import base, cfg


def compare(group, left, right, method):
    a = base / left / (group + ("-torch" if left == "torch" else "-fp16"))
    b = base / right / (group + "-fp16")
    if left == "torch":
        a = base / (group + "-torch")

    def read(folder):
        return [
            r
            for r in json.loads((folder / "scores.json").read_text())
            if r["method"] == method
        ]

    one, two = read(a), read(b)
    assert len(one) == len(two) > 0
    count = changes = 0
    absolute = peak = probability = maximum_probability = 0
    margins = []
    for i, (x, y) in enumerate(zip(one, two)):
        assert all(x[k] == y[k] for k in ("scene", "time", "ret", "labels"))
        assert sum(x["counts"]) == sum(y["counts"])
        with np.load(a / f"{i}.npz") as f, np.load(b / f"{i}.npz") as g:
            p, q = f[method].astype(float), g[method].astype(float)
        assert p.shape == q.shape
        delta = np.abs(p - q)
        count += p.size
        peak = max(peak, float(delta.max(initial=0)))
        absolute += delta.sum()
        if method == "geometry":
            changes += int(np.sum(delta))
        else:
            flipped = (p >= 0) != (q >= 0)
            changes += int(flipped.sum())
            if flipped.any():
                margins.append(np.maximum(np.abs(p[flipped]), np.abs(q[flipped])))
            probs = np.abs(1 / (1 + np.exp(-p)) - 1 / (1 + np.exp(-q)))
            probability += probs.sum()
            maximum_probability = max(maximum_probability, float(probs.max(initial=0)))

    def iou(records):
        tn, fp, fn, tp = np.sum([r["counts"] for r in records], axis=0)
        return 100 * tp / (tp + fp + fn)

    diff = iou(two) - iou(one)
    limits = cfg["limits"]
    passed = (
        changes / count
        <= limits["geometry_fraction" if method == "geometry" else "mask_fraction"]
        and abs(diff) <= limits["iou_pp"]
        and probability / count <= limits["mean_probability_error"]
    )
    margin = np.concatenate(margins) if margins else np.zeros(1)
    deviation = 1 / (1 + np.exp(-margin)) - 0.5
    return dict(
        changed_max_distance_from_half=float(deviation.max()) if margins else None,
        changed_p95_distance_from_half=(
            float(np.percentile(deviation, 95)) if margins else None
        ),
        group=group,
        left=left or "rtx",
        right=right or "rtx",
        method=method,
        count=count,
        changes=changes,
        fraction=changes / count,
        mean_abs=absolute / count,
        max_abs=peak,
        mean_probability=probability / count,
        max_probability=maximum_probability,
        iou_delta_pp=diff,
        passed=bool(passed),
    )


group = sys.argv[1]
if "--reference" in sys.argv:
    row = compare(group, "torch", "", "cnn")
    (base / (group + "-reference.json")).write_text(json.dumps([row], indent=2))
    assert row["passed"]
    sys.exit(0)
results = []
for left, right, methods in [
    ("torch", "", ["cnn"]),
    ("torch", "jetson", ["cnn"]),
    ("", "jetson", ["geometry", "cnn", "hybrid"]),
]:
    for method in methods:
        result = compare(group, left, right, method)
        print(result, flush=True)
        results.append(result)
(base / (group + "-parity.json")).write_text(json.dumps(results, indent=2))
assert all(r["passed"] for r in results)
