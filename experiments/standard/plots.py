"""Run from the directory containing results/ after analyse.py."""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

root = Path("results")
out = root / "figures"
out.mkdir(exist_ok=True)


def read(name):
    return pd.read_csv(root / "tables" / (name + ".csv"))


hosts = ["rtx", "jetson"]
names = ["RTX 5090 workstation", "Jetson Orin Nano"]
methods = ["geometry", "cnn", "hybrid"]
labels = ["RANSAC + PCA", "C16-798", "Voxel hybrid"]
colors = ["#58667F", "#006B72", "#D66027"]
plt.rcParams.update(
    {
        "font.size": 10,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "figure.dpi": 120,
        "axes.axisbelow": True,
    }
)


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax, title in zip(axes, names):
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    return fig, axes


def finish(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(
            out / f"{name}.{ext}", dpi=320, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def bars(ax, values, ylabel, log=False):
    rects = ax.bar(labels, values, color=colors, width=0.62)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(np.nanmin(values) * 0.55, np.nanmax(values) * 2)
    else:
        ax.set_ylim(0, 105)
    ax.bar_label(rects, fmt="%.2f", padding=4)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelsize=9)


accuracy = read("accuracy")
accuracy = accuracy[
    (accuracy.group == "primary")
    & (accuracy["mode"] == "fp16")
    & (accuracy.scene == "all")
    & (accuracy.ret == "all")
]
reps = read("repetitions")
stage = read("stages")


def vector(table, h, key):
    return table[table.host == h].set_index("method").loc[methods, key].values


for table, key, label, name in [
    (accuracy, "road", "Road IoU (%)", "01-iou"),
    (reps, "p95_mean", "End-to-end p95 (ms, log scale)", "03-latency"),
    (reps, "mj_mean", "Energy per pair (mJ, log scale)", "05-energy"),
]:
    fig, axes = panels()
    for ax, h in zip(axes, hosts):
        values = vector(table, h, key)
        if key == "mj_mean" and h == "rtx":
            bars(ax, [np.nan, *values[1:]], label, True)
            ax.patches[0].set_visible(False)
            ax.texts[0].set_visible(False)
            ax.text(0, 500, "CPU energy\nunavailable", ha="center", fontsize=9)
        else:
            bars(ax, values, label, table is reps)
        if key == "mj_mean":
            ax.set_title("RTX GPU board only" if h == "rtx" else "Jetson module input")
    finish(fig, name)
fig, axes = panels()
for ax, h in zip(axes, hosts):
    for i, key in enumerate(["precision", "recall"]):
        ax.bar(
            np.arange(3) + 0.33 * (i - 0.5),
            vector(accuracy, h, key),
            width=0.33,
            label=key.title(),
            color=colors[1 + i],
        )
    ax.set_xticks(range(3), labels, fontsize=9)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Eligible points (%)")
    ax.legend(ncol=2, frameon=False, loc="upper left")
finish(fig, "02-precision-recall")
fig, axes = panels()
for ax, h in zip(axes, hosts):
    x = vector(reps, h, "p95_mean")
    y = vector(accuracy, h, "road")
    front = [i for i in range(3) if not any((x < x[i]) & (y >= y[i]))]
    ax.plot(x[front], y[front], ls="--", color="0.55")
    for i in range(3):
        ax.scatter(x[i], y[i], color=colors[i], s=70)
        ax.annotate(
            labels[i],
            (x[i], y[i]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
        )
    ax.set_xscale("log")
    ax.set_xlim(min(x) * 0.5, max(x) * 2.4)
    ax.set_ylim(38, 90)
    ax.set_ylabel("Road IoU (%)")
    ax.set_xlabel("End-to-end p95 (ms, log scale)")
finish(fig, "04-pareto")
fig, axes = panels()
for ax, h in zip(axes, hosts):
    pivot = (
        stage[stage.host == h]
        .pivot(index="method", columns="stage", values="mean")
        .reindex(methods)
        .fillna(0)
    )
    pivot["other geometry"] = pivot.geometry - pivot[
        ["voxel", "ransac", "pca", "neighbours"]
    ].sum(axis=1)
    left = np.zeros(3)
    for j, key in enumerate(
        [
            "archive",
            "prepare",
            "inference_host",
            "voxel",
            "ransac",
            "pca",
            "neighbours",
            "other geometry",
            "fusion",
            "output",
        ]
    ):
        ax.barh(
            labels,
            pivot[key],
            left=left,
            color=plt.get_cmap("tab20")(2 * j),
            label=key.replace("_", " "),
        )
        left += pivot[key].values
    ax.set_xlabel("Mean profiled time per pair (ms)")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncol=5,
    frameon=False,
)
finish(fig, "06-stages")
fig, ax = plt.subplots(figsize=(10, 4.7), layout="constrained")
for i, h in enumerate(hosts):
    d = read(h + "_deltas")
    ax.bar(
        np.arange(len(d)) + 0.38 * (i - 0.5),
        d.delta,
        0.38,
        label=names[i],
        color=colors[i + 1],
    )
ax.axhline(0, color="black", lw=0.7)
ax.set_xticks(range(len(d)), d.scene.str[:7], rotation=55, ha="right")
ax.set_xlabel("Waymo segment ID prefix")
ax.set_ylabel("Hybrid minus CNN road IoU (pp)")
ax.legend(frameon=False)
finish(fig, "07-scenes")
fig, axes = panels()
for ax, h in zip(axes, hosts):
    for i, m in enumerate(methods):
        traces = [
            np.asarray(json.loads(p.read_text())["trace"])
            for p in (root / h / "runs").glob(m + "-[0-4].json")
        ]
        data = np.concatenate(traces)
        times = np.sort((data[:, 3] - data[:, 1]) / 1e6)
        ax.plot(
            times,
            np.arange(1, len(times) + 1) / len(times),
            color=colors[i],
            label=labels[i],
            lw=2,
        )
    ax.axvline(100, ls="--", lw=1, color="black", label="100 ms")
    ax.set_xscale("log")
    ax.set_xlabel("Paired latency (ms, log scale)")
    ax.set_ylabel("Cumulative fraction")
    ax.legend(frameon=False, fontsize=8)
finish(fig, "08-deadline")
fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
for j, h in enumerate(hosts):
    axes[0, j].set_title(["RTX GPU board", "Jetson module"][j])
    for i, m in enumerate(methods):
        path = root / h / "runs" / (m + "-0.json")
        run = json.loads(path.read_text())
        frame = pd.read_json(path.with_suffix(".jsonl"), lines=True)
        frame = frame[(frame.t >= run["start"]) & (frame.t <= run["stop"])]
        t = (frame.t - run["start"]) / 1e9
        for k, field in enumerate(["watts", "temp"]):
            axes[k, j].plot(
                t,
                frame[field].rolling(10, min_periods=1).mean(),
                lw=1,
                color=colors[i],
                label=labels[i],
            )
    axes[0, j].set_ylabel("Power (W)")
    axes[1, j].set_ylabel("GPU temperature (°C)")
    axes[1, j].set_xlabel("Elapsed seconds · first run · 10-sample mean")
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="outside lower center",
    ncol=3,
    frameon=False,
)
finish(fig, "09-telemetry")
fig, axes = panels()
for ax, h in zip(axes, hosts):
    gpu = stage[(stage.host == h) & (stage.stage == "gpu")].set_index("method")
    avail = [m for m in ["torch", "fp32", "cnn"] if m in gpu.index]
    rects = ax.bar(
        [
            {"torch": "Torch FP32", "fp32": "TRT FP32", "cnn": "TRT FP16"}[m]
            for m in avail
        ],
        gpu.loc[avail, "p50"],
        color=colors[-len(avail) :],
    )
    ax.bar_label(rects, fmt="%.3f", padding=3)
    ax.margins(y=0.2)
    ax.set_ylabel("Median GPU execution per pair (ms)")
finish(fig, "10-runtime")
