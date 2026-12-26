"""Freeze an exposure-screened Waymo cohort before running any predictions."""

import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pyarrow.parquet as pq
from google.cloud import storage
from src.ml.discover_100 import resolve, BUCKET, entries, save
from src.ml.prepare_plan import rank, COMPONENTS
from src.ml.prepare_cohort import prepare_jobs, KEYS, _key_rows

root = Path(".cache/standard")
root.mkdir(exist_ok=True)
catalog = json.loads(Path(".cache/road-100/catalog.json").read_text())
pool = set.intersection(
    *(set(catalog["validation"][k]) for k in (*COMPONENTS.values(), "stats"))
)
seen = set()
for directory in [
    "configs",
    "docs",
    "runs",
    ".cache/worktrees",
    ".cache/road-100",
    ".cache/release-prepared",
]:
    for f in Path(directory).rglob("*"):
        if (
            f.suffix in {".json", ".jsonl", ".md", ".py", ".csv", ".txt"}
            and f.name != "catalog.json"
            and f.is_file()
        ):
            seen.update(
                re.findall(r"\d+_\d+_\d+_\d+_\d+", f.read_text(errors="ignore"))
            )
for ref in subprocess.check_output(
    ["git", "branch", "-a", "--format=%(refname)"], text=True
).splitlines():
    result = subprocess.run(
        [
            "git",
            "grep",
            "-IhoE",
            "[0-9]+_[0-9]+_[0-9]+_[0-9]+_[0-9]+",
            ref,
            "--",
            "configs",
            "docs",
            "src",
            "tests",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode in [0, 1], result.stderr
    seen.update(result.stdout.splitlines())
train = json.loads(Path("configs/experiments/road-798-cohort.json").read_text())[
    "train"
]
assert len(set(train)) == 798 and not pool.intersection(train)
bucket = storage.Client(project="waymo-open-dataset").bucket(BUCKET)


def fetch(obj):
    return resolve(bucket, obj, [], root / "raw")


def describe(scene):
    table = pq.read_table(fetch(catalog["validation"]["stats"][scene]))
    return {
        name.split(".")[-1]: sorted(set(map(str, table[name].to_pylist())))
        for name in table.column_names
        if name.split(".")[-1] in ("location", "time_of_day", "weather")
    }


ranked = sorted(pool - seen, key=lambda s: rank(42, "road-independent", s))
print(len(pool), len(pool & seen), len(ranked), flush=True)
with ThreadPoolExecutor(8) as workers:
    contexts = dict(zip(ranked, list(workers.map(describe, ranked))))
    order = sorted(
        ranked,
        key=lambda s: sum(
            contexts[t] == contexts[s] for t in ranked[: ranked.index(s)]
        ),
    )
    selected = {}
    for scene in order:
        objects = entries(catalog, "validation", scene)
        keys, _ = _key_rows(fetch(objects["labels"]), KEYS)
        if len(set(keys)) >= 32 and all(k[0] == scene and k[2] == 1 for k in keys):
            selected[scene] = dict(context=contexts[scene], objects=objects)
        if len(selected) == 21:
            break
    assert len(selected) >= 20, len(selected)
    save(
        root / "selection.json",
        dict(excluded=sorted(pool & seen), selected=selected),
        immutable=True,
    )
    print("Selected", len(selected), flush=True)
    jobs = {s: dict(segment=s, split="test") for s in selected}
    items = [(s, k, o) for s, d in selected.items() for k, o in d["objects"].items()]
    for (s, k, _), p in zip(items, workers.map(fetch, [o for _, _, o in items])):
        jobs[s][k] = str(p)
save(root / "jobs.json", list(jobs.values()), immutable=True)
rows = prepare_jobs(
    root / "jobs.json", root / "data", seed=42, max_frames_per_segment=32
)
assert len(rows) == len(selected) * 64
portable = [
    {
        k: r[k]
        for k in (
            "segment",
            "timestamp",
            "return_index",
            "path",
            "sha256",
            "valid_points",
            "point_target_counts",
        )
    }
    for r in rows
]
portable.sort(key=lambda r: (r["segment"], r["timestamp"], r["return_index"]))
save(root / "data/frozen.json", portable, immutable=True)
print("Frozen", len(rows) // 2, flush=True)
