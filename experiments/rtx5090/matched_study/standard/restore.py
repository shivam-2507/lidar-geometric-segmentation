"""Reconstruct prepared frames from the frozen source-object ledgers."""

from pathlib import Path
import json
import sys
from google.cloud import storage
from src.ml.discover_100 import resolve, BUCKET, save
from src.ml.prepare_cohort import prepare_jobs, file_sha256

source = Path(sys.argv[1])
root = Path(".cache/standard")
bucket = storage.Client(project="waymo-open-dataset").bucket(BUCKET)
for name, filename, cap in [
    ("data", "selection.json", 32),
    ("conditions", "conditions.json", 20),
]:
    info = json.loads((source / filename).read_text())
    scenes = info.get("selected", info)
    jobs = []
    for scene, record in sorted(scenes.items()):
        paths = {
            key: str(resolve(bucket, obj, [], root / "raw"))
            for key, obj in record["objects"].items()
        }
        jobs.append(dict(segment=scene, split="test", **paths))
    path = root / (name + "-restore.json")
    save(path, jobs, immutable=True)
    prepare_jobs(path, root / name, seed=42, max_frames_per_segment=cap)
    frozen = source / name / "frozen.json"
    for row in json.loads(frozen.read_text()):
        if file_sha256(root / name / row["path"]) != row["sha256"]:
            raise ValueError(row["path"])
    save(root / name / "frozen.json", json.loads(frozen.read_text()), immutable=True)
    assert file_sha256(root / name / "frozen.json") == file_sha256(frozen)
