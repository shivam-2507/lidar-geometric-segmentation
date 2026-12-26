"""Add underrepresented contexts without changing the primary ledger or thresholds."""

from pathlib import Path
import json
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from google.cloud import storage
from src.ml.discover_100 import BUCKET, save, resolve, entries
from src.ml.prepare_cohort import prepare_jobs
from src.ml.prepare_plan import rank

root = Path(".cache/standard")
ledger = json.loads((root / "selection.json").read_text())
catalog = json.loads(Path(".cache/road-100/catalog.json").read_text())
stats = root / "raw/validation/stats"
chosen = {}
for file in sorted(
    stats.glob("*.parquet"), key=lambda p: rank(42, "conditions", p.stem)
):
    if file.stem in ledger["excluded"] or file.stem in ledger["selected"]:
        continue
    table = pq.read_table(file)
    ctx = {
        n.split(".")[-1]: table[n][0].as_py()
        for n in table.column_names
        if n.endswith(("location", "time_of_day", "weather"))
    }
    if ctx["time_of_day"] != "Day":
        chosen.setdefault(tuple(ctx.values()), (file.stem, ctx))
scenes = {
    s: dict(context=c, objects=entries(catalog, "validation", s))
    for s, c in chosen.values()
}
save(root / "conditions.json", scenes, immutable=True)
bucket = storage.Client(project="waymo-open-dataset").bucket(BUCKET)
jobs = {s: dict(segment=s, split="test") for s in scenes}
items = [(s, k, o) for s, d in scenes.items() for k, o in d["objects"].items()]
with ThreadPoolExecutor(6) as pool:
    for (s, k, _), p in zip(
        items,
        pool.map(
            lambda o: resolve(bucket, o, [], root / "raw"), [o for _, _, o in items]
        ),
    ):
        jobs[s][k] = str(p)
save(root / "condition-jobs.json", list(jobs.values()), immutable=True)
rows = prepare_jobs(
    root / "condition-jobs.json",
    root / "conditions",
    seed=42,
    max_frames_per_segment=20,
)
save(
    root / "conditions/frozen.json",
    [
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
    ],
    immutable=True,
)
print(len(rows) // 2)
