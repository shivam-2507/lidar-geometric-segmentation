"""Ensure platform views preserve the original records and local dependency references."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def _rows(path):
    with path.open(newline="") as stream:
        return list(csv.reader(stream))


def test_host_views_partition_original_benchmark_tables():
    assert {p.name for p in EXPERIMENTS.iterdir() if p.is_dir()} == {"rtx5090", "jetson"}
    tables = EXPERIMENTS / "rtx5090/matched_study/cuda_study/results/tables"
    for source in tables.glob("*.csv"):
        header, *rows = _rows(source)
        idx = header.index("host")
        for host, folder in [("rtx", "rtx5090"), ("jetson", "jetson")]:
            assert _rows(EXPERIMENTS / folder / "results" / source.name) == [
                header, *(row for row in rows if row[idx] == host)
            ]
        assert {row[idx] for row in rows} == {"rtx", "jetson"}


def test_scoped_requirement_files_resolve():
    assert not (ROOT / "requirements.txt").exists()
    for folder in ("geometric", "learned", "hybrid", "experiments/rtx5090", "experiments/jetson"):
        requirement = ROOT / folder / "requirements.txt"
        assert requirement.is_file()
        for line in requirement.read_text().splitlines():
            if line.startswith("-r "):
                assert (requirement.parent / line[3:].strip()).is_file()
