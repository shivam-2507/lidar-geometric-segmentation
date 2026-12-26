"""Verify the archived study records independently of figure generation."""

import json, hashlib
import numpy as np
import pandas as pd
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def load(path):
    return json.loads(path.read_text())


manifest = load(Path("manifest.json"))
assert len(set((f["segment"], f["timestamp"]) for f in manifest)) == 672
assert len(set(f["segment"] for f in manifest)) == 21
assert sum(f["valid_points"] for f in manifest) == 104630778
pairs = [i * 64 + 2 * j for i in range(21) for j in (0, 15, 31)]
expected = [
    sum(manifest[k]["point_target_counts"][c] for c in ["0", "1"] for k in (i, i + 1))
    for i in pairs
]
all_labels = []
for host in ["rtx", "jetson"]:
    folder = Path(host)
    records = lines(folder / "primary.jsonl")
    assert len(records) == len(manifest)
    all_labels.append([r["labels"] for r in records])
    assert sum(q["eligible"] for q in records) == 103467432
    engine = load(folder / "fp16.meta.json")
    sha = (folder / "frozen.sha").read_text()
    assert engine["sha"] in sha and digest(Path("manifest.json")) in sha
    for p in Path("as-run").glob("*"):
        if p.name in ["protocol.md", "voxel.cu", "gpu.py", "verify_cuda.py"]:
            assert digest(p) in sha, p
    assert (
        engine["graph"]
        == "b7374a0aba9c94cf57b040222c41f5c47c0f789b5d6f91651a18ce3f2169eb69"
    )
    for r in records:
        assert r["cpu_geometry"] == r["geometry"] and r["cpu_hybrid"] == r["hybrid"]
        for k, e in r["errors"].items():
            limit = dict(
                plane=1e-10,
                center=1e-10,
                cov=1e-10,
                eigen=1e-10,
                normal=1e-5,
                height=1e-4,
                evidence=1e-5,
                logit=1e-5,
            ).get(k, 0)
            assert np.isfinite(e).all() and 0 <= e[3] <= limit, (host, k, e)
    standalone = lines(folder / "standalone.jsonl")
    assert len(standalone) == len(manifest)
    for i, row in enumerate(standalone):
        assert row == dict(index=i, n=manifest[i]["valid_points"], changes=0)
    release = lines(folder / "checked/release.jsonl")
    assert (
        len(release) == 64 and sum(q["errors"]["hybrid"][0] for q in release) == 5490402
    )
    assert all(
        not q["errors"][k][1]
        for q in release
        for k in ["geometry", "hybrid", "region", "order", "best", "edges"]
    )
    assert (folder / "tests.log").read_text().count("passed") == 7
    assert len(list((folder / "runs").glob("*-[0-4].json"))) == 25
    assert len(list((folder / "runs").glob("*-profile.json"))) == 5
    method_order = ["cnn", "cuda", "hybrid", "geometry", "fused"]
    previous = 0
    for block in range(5):
        for m in method_order[block:] + method_order[:block]:
            p = folder / "runs" / f"{m}-{block}.json"
            r = load(p)
            assert (
                r["eligible"] == expected
                and r["method"] == m
                and int(r["rep"]) == block
            )
            assert (
                previous < r["idle"] < r["warm"] < r["start"]
                and r["stop"] - r["start"] >= 120e9
            )
            previous = r["stop"]
            obs = lines(p.with_suffix(".jsonl"))
            window = [q for q in obs if r["start"] <= q["t"] <= r["stop"]]
            assert all(
                not (set(q.get("compute_pids", [])) - {r["pid"]})
                and not (q.get("throttle", 0) & 232)
                for q in window
            )
            assert max(q["temp"] for q in window) < 85
            assert len(set(q.get("power_limit") for q in window)) == 1
            assert len(window) > 5 * (r["stop"] - r["start"]) / 1e9
    for a, b in [("hybrid", "fused")]:
        assert (
            load(folder / ("mem-" + a + ".json"))["positive"]
            == load(folder / ("mem-" + b + ".json"))["positive"]
        )
    print(
        host,
        "passed 1344 scored returns, 1344 standalone masks, 64 regression returns, 7 focused cases, 25 sustained runs, 5 profiles",
    )
assert all_labels[0] == all_labels[1]
s = pd.read_csv("tables/summary.csv")
assert len(s) == 10
assert s.energy_mj.isna().sum() == 1 and pd.isna(
    s.query("host=='rtx' and method=='geometry'").iloc[0].energy_mj
)
assert len(pd.read_csv("tables/repetitions.csv")) == 50
assert len(pd.read_csv("tables/scene_intervals.csv")) == 24
assert len(pd.read_csv("tables/primary.csv")) == 6
assert (pd.read_csv("tables/clocks.csv").cpu_background_cores <= 0.5).all()
print(
    "Cross-platform labels, exposure manifest cardinalities, paired replay indices, sensor coverage, energy scope and summary counts passed."
)
