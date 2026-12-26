"""Regenerate the ten SVG and PNG figures from retained observations."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, json
from pathlib import Path
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter

d = Path("figures")
d.mkdir(exist_ok=True)


def read(k):
    return pd.read_csv("tables/" + k + ".csv")


hosts = ["rtx", "jetson"]
names = ["RTX 5090", "Jetson Orin Nano"]
ms = ["geometry", "cuda", "cnn", "hybrid", "fused"]
labels = ["Geo CPU", "Geo CUDA", "CNN", "Mix CPU", "Mix CUDA"]
colors = ["#627485", "#3963ae", "#008476", "#a97e66", "#cf5017"]
plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlepad": 13,
        "svg.fonttype": "none",
        "svg.hashsalt": "cuda-replay",
        "text.color": "#163344",
    }
)


def panels(y="y", size=(11, 4.5)):
    fig, axes = plt.subplots(1, 2, figsize=size, layout="constrained")
    for ax, t in zip(axes, names):
        ax.set_title(t)
        ax.grid(axis=y, alpha=0.18)
    return fig, axes


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(
            d / (name + "." + ext),
            dpi=320,
            bbox_inches="tight",
            facecolor="white",
            metadata={"Date": None} if ext == "svg" else None,
        )
    svg = d / (name + ".svg")
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


summary = read("summary").set_index(["host", "method"])


def get(h):
    return summary.loc[h].loc[ms]


fig, axes = panels()
for ax, h in zip(axes, hosts):
    a = get(h)
    bars = ax.bar(labels, a.p95, color=colors, width=0.72)
    ax.errorbar(
        range(5),
        a.p95,
        yerr=[a.p95 - a.p95_lo, a.p95_hi - a.p95],
        fmt="none",
        ecolor="#192634",
        capsize=4,
    )
    ax.set_yscale("log")
    ax.set_ylim(1, 3000)
    ax.bar_label(bars, fmt="%.2f", padding=6)
    ax.set_ylabel("End-to-end p95 per pair (ms, log scale)")
    ax.tick_params(axis="x", labelsize=9)
    ax.axhline(100, lw=1, color="black", ls="--")
save(fig, "01-latency")
fig, axes = panels()
for ax, h in zip(axes, hosts):
    f = read("performance_intervals").query(
        "host==@h and metric=='p95' and stat=='ratio' and baseline!='cnn'"
    )
    b = ax.bar(
        ["Geometry", "Hybrid"], f.value, color=[colors[1], colors[4]], width=0.55
    )
    ax.errorbar(
        range(2),
        f.value,
        yerr=[f.value - f.lo, f.hi - f.value],
        fmt="none",
        ecolor="black",
        capsize=6,
    )
    ax.bar_label(b, fmt="%.2f×", padding=12)
    ax.set_ylim(0, f.hi.max() * 1.25)
    ax.set_ylabel("CPU geometry p95 / CUDA geometry p95")
save(fig, "02-speedup")
for i, key in enumerate(["p95", "energy_mj"]):
    fig, axes = panels("both", (11, 5))
    for ax, h in zip(axes, hosts):
        a = get(h)
        for j, m in enumerate(ms):
            x = a[key].iloc[j]
            y = a.iou.iloc[j]
            if not np.isfinite(x):
                continue
            ax.scatter(x, y, s=65, c=colors[j], edgecolor="white", zorder=4)
            ax.annotate(
                labels[j],
                (x, y),
                ha="center",
                xytext=(0, [10, 10, -17, 11, 24][j]),
                textcoords="offset points",
                fontsize=9,
            )
        ax.set_ylim(40, 90)
        ax.set_xscale("log")
        ax.margins(x=0.20)
        if i == 0:
            ax.axvline(100, ls="--", color="grey", lw=1)
        if i == 1 and h == "rtx":
            ax.text(
                0.04,
                0.05,
                "CPU-only energy unavailable",
                transform=ax.transAxes,
                fontsize=9,
            )
        ax.set_ylabel("Pooled road IoU (%)")
        ax.set_xlabel(
            "End-to-end p95 (ms, log scale)"
            if not i
            else ("GPU board" if h == "rtx" else "Module input")
            + " (mJ/pair, log scale)"
        )
    save(fig, ["03-accuracy-latency", "04-accuracy-energy"][i])
fig, axes = panels("x", (11, 5))
stage = read("stages")
categories = [
    "Archive",
    "Host staging",
    "Transfer",
    "GPU prep",
    "Voxel sort",
    "RANSAC",
    "PCA",
    "Neighbors",
    "Regions",
    "Evidence",
    "CNN wait",
    "Fusion",
]
palette = [
    "#688394",
    "#a4bbbf",
    "#31415c",
    "#90a941",
    "#3958b5",
    "#dd7855",
    "#6a4185",
    "#ab83ba",
    "#4b9f77",
    "#c89c24",
    "#00777b",
    "#bf4258",
]
for ax, h in zip(axes, hosts):
    x = (
        stage.query("host==@h and method in ['cuda','fused']")
        .pivot(index="method", columns="stage", values="mean")
        .loc[["cuda", "fused"]]
    )
    bottom = np.zeros(2)
    for j, v in enumerate(
        [
            x.archive,
            x.staging,
            x.h2d + x.d2h,
            x.preprocess,
            x.voxel,
            x.ransac,
            x.pca,
            x.neighbours,
            x.region,
            x.evidence,
            x.neural_wait,
            x.fusion,
        ]
    ):
        ax.barh(["Geo CUDA", "Mix CUDA"], v, left=bottom, color=palette[j], height=0.6)
        bottom += v
    ax.set_xlabel("Mean profiled time per pair (ms)")
fig.legend(
    handles=[Patch(color=c, label=l) for c, l in zip(palette, categories)],
    loc="outside lower center",
    ncol=6,
    frameon=False,
    fontsize=9,
)
save(fig, "05-stages")
fig, axes = panels()
for ax, h in zip(axes, hosts):
    a = get(h)
    bars = ax.bar(labels, a.explicit_mib, color=colors)
    ax.bar_label(bars, fmt="%.1f", padding=4)
    ax.set_ylabel("Peak tracked device allocations (MiB)")
    ax.margins(y=0.3)
    ax.tick_params(axis="x", labelsize=9)
save(fig, "06-memory")
fig, axes = panels("both")
for ax, h in zip(axes, hosts):
    for i, m in enumerate(ms):
        data = []
        for path in sorted((Path(h) / "runs").glob(m + "-[0-4].json")):
            tr = np.asarray(json.loads(path.read_text())["trace"])
            data.extend((tr[:, 3] - tr[:, 1]) / 1e6)
        q = np.linspace(0, 1, 1001)
        ax.plot(np.quantile(data, q), q, color=colors[i], label=labels[i], lw=1.8)
    ax.set_xscale("log")
    ax.axvline(100, color="black", ls="--", lw=1)
    ax.set_xlabel("End-to-end latency (ms, log scale)")
    ax.set_ylabel("Cumulative fraction of paired frames")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncol=5,
    frameon=False
)
save(fig, "07-distribution")
delta = read("scene_deltas").query(
    "first=='fused' and reference=='cnn' and metric=='iou'"
)
fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
for i, h in enumerate(hosts):
    v = delta[delta.host == h]
    ax.bar(
        np.arange(len(v)) + 0.39 * (i - 0.5),
        v.delta,
        0.39,
        color=colors[2 + 2 * i],
        label=names[i],
    )
ax.set_xticks(
    np.arange(21), [str(x)[:7] for x in v.scene], rotation=45, ha="right", fontsize=9
)
ax.axhline(0, color="#4c5961", lw=1)
ax.legend(frameon=False)
ax.set_ylabel("Hybrid − CNN road IoU (pp)")
ax.set_xlabel("Segment ID prefix")
save(fig, "08-scenes")
fig, axes = panels("x")
for ax, h in zip(axes, hosts):
    v = read("scene_intervals").query(
        "host==@h and first=='fused' and reference=='cnn'"
    )
    for j, r in enumerate(v.itertuples()):
        ax.errorbar(
            r.mean,
            j,
            xerr=[[r.mean - r.lo], [r.hi - r.mean]],
            fmt="o",
            color=colors[j + 1],
            capsize=5,
            lw=2,
        )
    ax.set_yticks([0, 1, 2], ["IoU", "Precision", "Recall"])
    ax.set_xlim(-0.55, 0.86)
    ax.set_ylim(-0.6, 2.6)
    ax.axvline(0, c="black", ls="--", lw=1)
    ax.set_xlabel("Hybrid − CNN (pp) · paired 95% interval")
save(fig, "09-confidence")
fig, axes = panels("x")
for ax, h in zip(axes, hosts):
    a = get(h)
    b = ax.barh(labels, 100 - a["miss"], color=colors, height=0.55)
    ax.bar_label(b, fmt="%.2f%%", padding=3)
    ax.set_xlim(0, 130)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Pairs completed within 100 ms (%)")
save(fig, "10-deadline")
