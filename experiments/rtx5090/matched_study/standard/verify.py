"""Fail on missing repeats, unmatched frames, source drift or invalid telemetry."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("results")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes(folder):
    return {
        s.split("/")[-1]: s.split()[0]
        for s in (folder / "hardware.txt").read_text().splitlines()
        if "  ../../src/" in s
    }


assert source_hashes(root / "jetson") == source_hashes(root / "rtx")
assert len(source_hashes(root / "rtx")) >= 7
settings = read(Path(__file__).with_name("settings.json"))
for cohort in ["primary", "regression"]:
    path = root / "rtx" / (cohort + "-parity.json")
    parity = read(path)
    assert len(parity) == 5 and all(r["passed"] for r in parity)
    assert {r["count"] for r in parity} == {
        104630778 if cohort == "primary" else 5490402
    }
    assert {(r["left"], r["right"], r["method"]) for r in parity} == {
        ("torch", "rtx", "cnn"),
        ("torch", "jetson", "cnn"),
        *(("rtx", "jetson", k) for k in ["geometry", "cnn", "hybrid"]),
    }
    for r in parity:
        limits = settings["limits"]
        assert np.isfinite(
            [r["max_abs"], r["mean_abs"], r["iou_delta_pp"], r["mean_probability"]]
        ).all()
        assert abs(r["iou_delta_pp"]) <= limits["iou_pp"]
        assert (
            r["changes"] / r["count"]
            <= limits[
                "geometry_fraction" if r["method"] == "geometry" else "mask_fraction"
            ]
        )
        assert r["mean_probability"] <= limits["mean_probability_error"]
    print(cohort, "five parity checks passed")
manifest = read(root / "rtx/data/frozen.json")
assert len(manifest) == 1344
assert (
    len({(r["segment"], r["timestamp"], r["return_index"]) for r in manifest}) == 1344
)
selection = read(root / "rtx/selection.json")
extension = read(root / "rtx/conditions.json")
assert not set(selection["selected"]).intersection(extension)
assert not (set(extension) | set(selection["selected"])).intersection(
    selection["excluded"]
)
for host in ["rtx", "jetson"]:
    folder = root / host
    assert digest(folder / "data/frozen.json") == digest(root / "rtx/data/frozen.json")
    for precision in ("fp16", "fp32"):
        assert read(folder / (precision + ".meta.json"))["graph"] == settings["graph"]
        layers = read(folder / (precision + ".layers.json"))["Layers"]
        conv = [l for l in layers if "Convolution" in l["LayerType"]]
        assert len(conv) == 7
        for layer in conv:
            fmt = layer["Outputs"][0]["Format/Datatype"]
            assert ("Half" in fmt or "FP16" in fmt) == (precision == "fp16")
    for group in ["primary", "regression", "conditions"]:
        scores = read(folder / (group + "-fp16") / "scores.json")
        ref = read(root / "rtx" / (group + "-fp16") / "scores.json")
        assert len(scores) == len(ref)
        for item, other in zip(scores, ref):
            assert all(
                item[k] == other[k]
                for k in ("scene", "ret", "time", "method", "labels")
            )
            assert sum(item["counts"]) == sum(other["counts"])
            assert item["counts"][1] == sum(item["fp"])
        print(
            host,
            group,
            len(scores) // 6,
            "unique pairs with aligned labels and class counts",
        )
    canonical = read(root / "rtx/primary-fp16/scores.json")[::3]
    for mode in ["fp16", "torch", "fp32"]:
        rows = read(folder / ("primary-" + mode) / "scores.json")
        assert len(rows) == len(manifest) * (3 if mode == "fp16" else 1)
        for i, row in enumerate(rows):
            j = i // 3 if mode == "fp16" else i
            frame = manifest[j]
            assert (row["scene"], row["time"], row["ret"], row["labels"]) == (
                frame["segment"],
                frame["timestamp"],
                frame["return_index"],
                canonical[j]["labels"],
            )
            tn, fp, fn, tp = row["counts"]
            assert (
                tn + fp == frame["point_target_counts"]["0"]
                and fn + tp == frame["point_target_counts"]["1"]
            )
            assert fp == sum(row["fp"])
        print(host, mode, "all primary label hashes and target class totals passed")
    for method in ["cnn", "geometry", "hybrid", "fp32", "torch"]:
        for rep in range(5):
            path = folder / "runs" / f"{method}-{rep}.json"
            record = read(path)
            assert record["manifest"] == digest(folder / "data/frozen.json")
            assert record["stop"] - record["start"] >= 120e9
            trace = np.asarray(record["trace"])
            assert len(trace) % 63 == 0 and len(trace) >= 63
            assert np.array_equal(trace[:, 0], np.arange(len(trace)) % 63)
            assert np.all(np.diff(trace[:, 1:].ravel()) >= 0)
            assert record["idle"] < record["warm"] < record["start"] <= trace[0, 1]
            assert trace[-1, -1] <= record["stop"]
            telemetry = [
                json.loads(s)
                for s in path.with_suffix(".jsonl").read_text().splitlines()
            ]
            times = np.array([r["t"] for r in telemetry])
            assert np.all(np.diff(times) > 0)
            assert times[0] <= record["idle"] and times[-1] >= record["stop"]
        profile = read(folder / "runs" / f"{method}-profile.json")
        assert len(profile) == 63
        if method != "geometry":
            assert all(np.isclose(r["gpu"], r["gpu_r1"] + r["gpu_r2"]) for r in profile)
        print(host, method, "5 sustained runs and 63 stage records verified")
energy = pd.read_csv(root / "tables/energy.csv")
assert len(energy) == 50 and energy.hz.min() > 5
assert np.allclose(energy.mj, 1000 * energy.joules / energy.n)
print("Peak other compute process observations per run", energy.other_compute.max())
print("All required records passed the checks above")
