import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from engine import base, cfg, Runner, sha
from src.hybrid.predict import load_inputs, point_logits
from src.hybrid.geometry import geometry_features
from src.hybrid.fusion import fused_logits
from src.ml.targets import build_road_targets
from src.ml.predict import TorchRunner


def rows(group):
    if group in ("primary", "conditions"):
        folder = base / ("data" if group == "primary" else group)
        manifest = folder / "frozen.json"
    else:
        folder = Path(".cache/codex-road-b32/final")
        manifest = folder / "benchmark-rows.json"
    items = json.loads(manifest.read_text())
    assert items and len(items) % 2 == 0
    if group != "conditions":
        assert len(items) == (1344 if group == "primary" else 64)
    for row in items:
        row["file"] = folder / "samples" / Path(row["path"]).name
    for a, b in zip(items[::2], items[1::2]):
        assert a["segment"] == b["segment"] and a["timestamp"] == b["timestamp"]
        assert [a["return_index"], b["return_index"]] == [1, 2]
    return items


def runtime(mode):
    if mode != "torch":
        return Runner(mode)
    import torch

    path = Path("runs/road-c16-798-b32/best.pt")
    assert sha(path) == cfg["checkpoint"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    model = TorchRunner(path, "cuda")
    assert sum(p.numel() for p in model.model.parameters()) == 72225
    return model


def evaluate(mode, group):
    runner = runtime(mode)
    output = base / (group + "-" + mode)
    output.mkdir(exist_ok=True)
    reports = []
    for i, row in enumerate(rows(group)):
        file = row["file"]
        assert sha(file) == row["sha256"]
        sample = load_inputs(file)
        assert (
            str(sample["segment"].item()),
            int(sample["timestamp"]),
            int(sample["return_index"]),
        ) == tuple(row[k] for k in ("segment", "timestamp", "return_index"))
        with np.load(file, allow_pickle=False) as data:
            labels = data["semantic_labels"]
        target, used = build_road_targets(labels)
        logits = point_logits(runner, sample)
        assert len(target) == len(logits) == row["valid_points"]
        values = {"cnn": logits}
        if mode == "fp16":
            geo = geometry_features(sample["points"], **cfg["geometry"])
            values["geometry"] = geo["ground_flag"]
            values["hybrid"] = fused_logits(
                logits, geo, method="rule", weight=cfg["weight"]
            )
        for name, z in values.items():
            assert np.isfinite(z).all()
            pred = z if name == "geometry" else z >= cfg["logit_cutoff"]
            cm = np.bincount(2 * target[used].astype(int) + pred[used], minlength=4)
            reports.append(
                dict(
                    scene=row["segment"],
                    time=row["timestamp"],
                    ret=row["return_index"],
                    method=name,
                    counts=cm.tolist(),
                    labels=hashlib.sha256(labels.tobytes()).hexdigest(),
                    fp=np.bincount(labels[pred & (target == 0)], minlength=23).tolist(),
                )
            )
        np.savez(output / f"{i}.npz", **values)
        if i % 64 == 63:
            print(group, mode, "returns", i + 1, flush=True)
    (output / "scores.json").write_text(json.dumps(reports))


if __name__ == "__main__":
    for group in sys.argv[2:]:
        evaluate(sys.argv[1], group)
