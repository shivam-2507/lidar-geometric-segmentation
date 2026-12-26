"""Materialize trace keys, parameter, hardware and sensor summaries."""

from pathlib import Path
import json
import pandas as pd
import numpy as np
import csv

root = Path("results")
tables = root / "tables"


def read(p):
    return json.loads(p.read_text())


def save(name, records):
    frame = pd.DataFrame(records)
    frame.to_csv(tables / (name + ".csv"), index=False)
    frame.to_json(tables / (name + ".json"), orient="records", indent=2)
    return frame


hosts = ["rtx", "jetson"]
cfg = read(Path(__file__).with_name("settings.json"))
save(
    "parameters",
    [dict(parameter=k, value=v) for k, v in pd.json_normalize(cfg).iloc[0].items()],
)
layers = []
hw = []
for h in hosts:
    directory = root / h
    for mode in ("fp16", "fp32"):
        meta = read(directory / (mode + ".meta.json"))
        for item in read(directory / (mode + ".layers.json"))["Layers"]:
            layers.append(
                dict(
                    host=h,
                    engine=mode,
                    name=item["Name"],
                    kind=item["LayerType"],
                    inputs=" | ".join(i["Format/Datatype"] for i in item["Inputs"]),
                    outputs=" | ".join(i["Format/Datatype"] for i in item["Outputs"]),
                )
            )
    lines = (directory / "hardware.txt").read_text().splitlines()
    mem = next(l for l in lines if l.startswith("Mem:")).split()[1]
    hw.append(
        dict(
            host=h,
            cpu="Ryzen 7 9800X3D" if h == "rtx" else "Cortex-A78AE",
            cores=8 if h == "rtx" else 6,
            threads=16 if h == "rtx" else 6,
            gpu="RTX 5090" if h == "rtx" else "Orin Nano Super developer kit",
            system_ram_bytes=int(mem),
            gpu_memory="32607 MiB" if h == "rtx" else "shared",
            power="450 W limit" if h == "rtx" else "25 W mode",
            storage="NVMe /dev/nvme0n1p2" if h == "rtx" else "/dev/mmcblk0p1",
            os="Ubuntu 22.04.5",
            driver="580.196.07" if h == "rtx" else "L4T 36.4.7",
            cuda_runtime=next(l for l in lines if l.startswith("CUDA runtime")).split()[
                -1
            ],
            tensorrt=meta["version"],
            numpy="1.26.4",
            power_boundary="NVML board" if h == "rtx" else "VDD_IN module",
        )
    )
save("hardware", hw)
save("layers", layers)
hist = []
for group in ("primary", "regression"):
    path = root / "rtx" / (group + "-parity.json")
    hist.extend(
        read(path if path.exists() else root / "rtx" / (group + "-reference.json"))
    )
acc = pd.read_csv(tables / "accuracy.csv")
primary = acc.query("group=='primary' and scene=='all' and ret=='all'").set_index(
    ["host", "mode", "method"]
)
save(
    "cross_device",
    [
        dict(
            method=m,
            jetson_minus_rtx_pp=primary.loc["jetson", "fp16", m].road
            - primary.loc["rtx", "fp16", m].road,
            jetson_minus_torch_pp=(
                primary.loc["jetson", "fp16", m].road
                - primary.loc["rtx", "torch", "cnn"].road
                if m == "cnn"
                else None
            ),
        )
        for m in ("geometry", "cnn", "hybrid")
    ],
)
save("parity", hist)
items = read(root / "rtx/data/frozen.json")
save(
    "performance_pairs",
    [
        dict(
            index=i,
            segment=items[k]["segment"],
            timestamp=items[k]["timestamp"],
            r1=items[k]["sha256"],
            r2=items[k + 1]["sha256"],
        )
        for i, k in enumerate(j * 64 + 2 * t for j in range(21) for t in (0, 15, 31))
    ],
)
class_names = "undefined car truck bus other_vehicle motorcyclist bicyclist pedestrian sign traffic_light pole construction_cone bicycle motorcycle building vegetation tree_trunk curb road lane_marker other_ground walkable sidewalk".split()
fps = pd.read_csv(tables / "false_positives.csv")
fps["class_name"] = fps.label.map(dict(enumerate(class_names)))
save("false_positives", fps)
lat = pd.read_csv(tables / "latency.csv")
save(
    "memory",
    pd.read_csv(tables / "energy.csv")[
        ["host", "method", "rep", "rss_mib", "gpu_peak_mib", "min_available_mib"]
    ],
)
save(
    "gpu_only",
    pd.read_csv(tables / "stages.csv").query("stage in ['gpu','gpu_r1','gpu_r2']"),
)
save("pipeline", lat.query("boundary=='pipeline'"))
save(
    "runtime", lat.query("method in ['fp32','torch','cnn'] and boundary=='end_to_end'")
)
save(
    "accuracy_by_scene",
    pd.read_csv(tables / "accuracy.csv").query("scene!='all' and ret=='all'"),
)
save(
    "thermal",
    pd.read_csv(tables / "energy.csv")[
        [
            "host",
            "method",
            "rep",
            "max_temp",
            "max_load",
            "gpu_mean_pct",
            "other_compute",
            "throttle_flags",
        ]
    ],
)
