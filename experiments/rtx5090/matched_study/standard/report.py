"""Generate a self-contained HTML report from the verified tables and SVGs."""

from base64 import b64encode
from pathlib import Path
import json
import pandas as pd
import numpy as np

root = Path("results")


def read(name):
    return pd.read_csv(root / "tables" / (name + ".csv"))


def save(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "tables" / (name + ".csv"), index=False)
    frame.to_json(root / "tables" / (name + ".json"), orient="records", indent=2)


hosts = ["rtx", "jetson"]
names = ["RTX 5090 workstation", "Jetson Orin Nano 8 GB"]
methods = ["geometry", "cnn", "hybrid"]
labels = ["RANSAC + PCA¹", "C16-798 (B32)", "Hybrid voxel fusion"]
accuracy = read("accuracy")
allpoints = accuracy[(accuracy.scene == "all") & (accuracy.ret == "all")]
main = allpoints[
    (allpoints.group == "primary") & (allpoints["mode"] == "fp16")
].set_index(["host", "method"])
reps = read("repetitions").set_index(["host", "method"])
stage = read("stages").set_index(["host", "method", "stage"])
power = read("energy")
intervals = read("bootstrap").set_index("host")
latency = read("latency")
doc = [
    """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>LiDAR road segmentation study</title>
<style>
body{max-width:1000px;margin:40px auto;padding:0 22px;color:#162c39;background:#fff;font:17px/1.55 system-ui}
h1,h2,h3{line-height:1.2;letter-spacing:-.025em}h1{font-size:clamp(30px,5vw,49px);max-width:900px}h2{border-top:2px solid #006b72;padding-top:16px;margin-top:42px}h3{margin-top:28px}
p{max-width:86ch}strong,small{color:#006b72}div{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:9px 8px;border-bottom:1px solid #d6e0e3}td:first-child,th:first-child{text-align:left}th{background:#e5f1f1}img{width:100%;display:block;margin:24px auto}small{font-size:14px}code{overflow-wrap:anywhere}
@media print{h2,h3{break-after:avoid}table,img{break-inside:avoid}body{font-size:12px}td,th{font-size:10px;padding:5px}}
</style><body><small>WAYMO TOP LIDAR &nbsp; / &nbsp; PAIRED RETURNS &nbsp; / &nbsp; BATCH ONE</small>
<h1>Voxel fusion recovered more road points, but missed the 100 ms deadline</h1>
<p><strong>Use C16-798 alone for a 10 Hz stream on either tested platform.</strong> Across 21 segments the hybrid gained 0.18 percentage points of pooled road IoU. Its extra recall came with more false positives, and the scene-level confidence interval includes zero. The full CPU geometry pass dominated latency.</p>"""
]


def p(s):
    doc.append("<p>" + s + "</p>")


def heading(s):
    doc.append("<h2>" + s + "</h2>")


def table(headers, rows):
    doc.append(
        "<div><table><thead><tr>"
        + "".join("<th>" + s + "</th>" for s in headers)
        + "</tr></thead><tbody>"
    )
    for row in rows:
        doc.append("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>")
    doc.append("</tbody></table></div>")


def figure(n):
    file = next((root / "figures").glob(f"{n:02d}-*.svg"))
    doc.append(
        f'<img alt="{file.stem}" src="data:image/svg+xml;base64,{b64encode(file.read_bytes()).decode()}">'
    )


def pp(value):
    return f"{value:.2f}%"


primary = []
costs = []
p(
    "<strong>Verification complete.</strong> Five primary and five regression comparisons passed. The study includes 30 primary timing runs and 20 additional FP32 runs, with five independent repetitions for every platform and configuration."
)
heading("Primary results")
p(
    "Accuracy pools 103,467,432 eligible points across 672 distinct pairs. Performance uses a frozen 63-pair subset covering every scene. Each latency or energy entry reports the mean of five run-level estimates. A frame comprises both TOP returns. Energy includes baseline consumption."
)
for h, name in zip(hosts, names):
    doc.append("<h3>" + name + "</h3>")
    rows = []
    for m, label in zip(methods, labels):
        a = main.loc[h, m]
        r = reps.loc[h, m]
        energy = (
            "Unavailable" if h == "rtx" and m == "geometry" else f"{r.mj_mean:,.1f} mJ"
        )
        rows.append(
            [
                label,
                pp(a.road),
                pp(a.precision),
                pp(a.recall),
                f"{r.p95_mean:,.2f} ms",
                energy,
            ]
        )
        primary.append(
            dict(
                host=h,
                method=m,
                road_iou_pct=a.road,
                precision_pct=a.precision,
                recall_pct=a.recall,
                p95_ms=r.p95_mean,
                energy_mj=None if h == "rtx" and m == "geometry" else r.mj_mean,
                boundary="GPU board" if h == "rtx" else "module input",
            )
        )
    table(
        ["Method", "Road IoU", "Precision", "Recall", "End-to-end p95", "Energy/frame"],
        rows,
    )
    p(
        "RTX GPU board only. The CPU package counter required root. The CPU-only baseline has no usable compute-energy reading. Its concurrent GPU idle draw remains in the telemetry."
        if h == "rtx"
        else "Jetson VDD_IN module input in 25 W mode. This includes CPU and GPU. Cross-platform energy ratios would mix measurement boundaries."
    )
    gain = main.loc[h, "hybrid"].road - main.loc[h, "cnn"].road
    c, b = reps.loc[h, "cnn"], reps.loc[h, "hybrid"]
    costs.append(
        dict(
            host=h,
            gain_pp=gain,
            p95_added_ms=b.p95_mean - c.p95_mean,
            latency_ratio=b.p95_mean / c.p95_mean,
            extra_ms_per_pp=(b.p95_mean - c.p95_mean) / gain,
            extra_mj=b.mj_mean - c.mj_mean,
            extra_mj_per_pp=(b.mj_mean - c.mj_mean) / gain,
        )
    )
save("primary", primary)
save("cost", costs)
p(
    "¹ The 32-hypothesis voxel ground flag serves as a road proxy. The separate 100-hypothesis ground study with Patchwork++ retains its original labels and records. The present road score counts flat walkable surfaces and sidewalks as false positives."
)
p(
    "The original two-scene regression reproduced 46.53% road IoU for geometry on both machines across 5,377,402 eligible points. The lower 45.41% in the main tables reflects a change of scenes. The geometric rule can accept level non-road surfaces on either machine."
)
figure(1)
figure(2)
heading("How consistent was the accuracy gain?")
p(
    "On RTX, fusion recovered a net 103,939 more true positives and added 69,163 false positives. Recall rose by 0.43 percentage points while precision fell by 0.23. Walkable surfaces and sidewalks accounted for 51.44% and 25.11% of geometric false positives. Vegetation contributed another 10.23%. Other ground is ignored under road-v1."
)
table(
    ["Host", "Mean Δ, pp", "Median Δ, pp", "Improved", "95% interval, pp"],
    [
        [
            name,
            f'{row["mean"]:.3f}',
            f'{row["median"]:.3f}',
            f"{int(round(row.improved_pct*row.n/100))} / {int(row.n)}",
            f"[{row.lo:.3f}, {row.hi:.3f}]",
        ]
        for name, (_, row) in zip(names, intervals.loc[hosts].iterrows())
    ],
)
p(
    "These intervals use 10,000 paired resamples of entire segments. Each scene receives equal weight in this analysis. The pooled score gives greater influence to scenes with more road union points. Both devices process the same scenes, so they provide one statistical sample."
)
figure(7)
heading("Real-time feasibility and variability")
table(
    [
        "Platform / method",
        "p95 ± SD (ms)",
        "Pairs/s",
        "Miss >100 ms",
        "Peak RSS (MiB)",
        "Energy ± SD (mJ)",
    ],
    [
        [
            name + " / " + label,
            f"{r.p95_mean:.2f} ± {r.p95_std:.3f}",
            f"{r.fps_mean:.2f}",
            pp(r.miss_pct_mean),
            f"{power[(power.host==h)&(power.method==m)].rss_mib.max():.0f}",
            (
                "Unavailable"
                if h == "rtx" and m == "geometry"
                else f"{r.mj_mean:.1f} ± {r.mj_std:.1f}"
            ),
        ]
        for h, name in zip(hosts, names)
        for m, label in zip(methods, labels)
        for r in [reps.loc[h, m]]
    ],
)
p(
    "The table uses sample SD across five independent process runs. The deadline applies to warm local archive replay. Raw sensor conversion, network transport, queues and downstream consumers could add delay in a vehicle."
)
figure(3)
figure(8)
figure(4)
table(
    ["Platform", "Added p95", "Latency ratio", "ms per IoU pp", "Extra mJ per IoU pp"],
    [
        [
            name,
            f"{c['p95_added_ms']:.1f} ms",
            f"{c['latency_ratio']:.1f}×",
            f"{c['extra_ms_per_pp']:,.0f}",
            f"{c['extra_mj_per_pp']:,.0f}",
        ]
        for name, c in zip(names, costs)
    ],
)
p(
    "Cost ratios divide the observed incremental costs by the small pooled gain. They describe this operating point only. RTX ratios include board energy only. The Jetson module reading gives a fuller view of the hybrid cost. The integrated device sustained 10 Hz with the independent CNN within its configured power envelope."
)
heading("Where the time and power went")
for h, name in zip(hosts, names):
    geo = stage.loc[h, "hybrid", "geometry"]["mean"]
    cnn = stage.loc[h, "cnn", "gpu"]["mean"]
    p(
        f"{name} spent {geo:.2f} ms on geometry per hybrid pair in the stage profile. The independent CNN used {cnn:.3f} ms of GPU execution per pair. Host preparation and reading the archives account for much of the remaining CNN latency."
    )
p(
    "Voxel grouping and neighborhood work took 82.9 and 74.4 ms on the workstation, rising to 369.1 and 357.4 ms on the Jetson. The same single-thread CPU path ran on both. The hybrid fusion operation itself averaged 1.3 and 8.6 ms respectively. The experiment does not isolate clock speed, memory bandwidth or CPU architecture as individual causes."
)
figure(6)
figure(5)
p(
    "For geometry on RTX the raw telemetry records concurrent GPU background draw only. A short idle baseline sometimes exceeded that draw, yielding negative dynamic readings. These values carry no information about CPU energy. Loaded-idle baselines can be high when a GPU context remains active. Prefer gross measured energy for comparisons within a single boundary."
)
figure(9)
heading("Numerical agreement")
parity = json.loads((root / "tables/parity.json").read_text())
table(
    [
        "Cohort",
        "Comparison",
        "Method",
        "Changed points (%)",
        "Mean absolute Δ",
        "Maximum absolute Δ",
        "Road IoU Δ (pp)",
    ],
    [
        [
            r["group"],
            r["left"] + " → " + r["right"],
            r["method"],
            f"{100*r['fraction']:.5f}",
            f"{r['mean_abs']:.5f}",
            f"{r['max_abs']:.5f}",
            f"{r['iou_delta_pp']:+.5f}",
        ]
        for r in parity
    ],
)
p(
    "Torch denotes RTX PyTorch FP32. Device names denote TensorRT FP16 for neural methods. Differences use valid point logits for neural methods and binary indicators for geometry. All comparisons shown passed the predeclared limits. The audit retains the earlier synthetic test failures."
)
p(
    "Across 672 primary pairs, both devices matched every label digest and eligible count. Jetson CNN road IoU was 0.00063 percentage points below RTX FP16 and 0.00311 below RTX PyTorch FP32. Across 104,630,778 valid points the two geometric masks agreed exactly. The two FP16 engines changed 21,053 CNN and 20,143 hybrid decisions. For 95% of CNN disagreements, both probabilities were within 0.00605 of the 0.5 cutoff. Every changed CNN decision fell within 0.01901. This concentration near the cutoff is consistent with small differences in numerical rounding."
)
heading("Supplementary CNN runtimes")
runtime_rows = []
runtime_summary = []
for h, name in zip(hosts, names):
    for m, label in [
        ("torch", "PyTorch FP32"),
        ("fp32", "TRT FP32"),
        ("cnn", "TRT FP16"),
    ]:
        if (h, m) not in reps.index:
            continue
        r = reps.loc[h, m]
        mode_name = "fp16" if m == "cnn" else m
        value = allpoints.query(
            "host==@h and group=='primary' and mode==@mode_name and method=='cnn'"
        ).road.iloc[0]
        runtime_summary.append(
            dict(
                host=h,
                runtime=label,
                road_iou_pct=value,
                gpu_pair_p50_ms=stage.loc[h, m, "gpu"]["p50"],
                end_to_end_p95_ms=r.p95_mean,
                p95_sd_ms=r.p95_std,
                pairs_s=r.fps_mean,
                miss_pct=r.miss_pct_mean,
                energy_mj=r.mj_mean,
                boundary="GPU board" if h == "rtx" else "module input",
            )
        )
        runtime_rows.append(
            [
                name,
                label,
                f"{value:.5f}%",
                *[
                    f"{stage.loc[h,m,k]['p50']:.3f}"
                    for k in ["gpu_r1", "gpu_r2", "gpu"]
                ],
                f"{r.p95_mean:.2f}",
                f"{r.mj_mean:.1f}",
            ]
        )
table(
    [
        "Platform",
        "Runtime",
        "Road IoU",
        "R1 GPU p50",
        "R2 GPU p50",
        "Pair GPU p50",
        "End-to-end p95",
        "Mean mJ/pair",
    ],
    runtime_rows,
)
p(
    "All times are milliseconds. GPU-only medians come from separate CUDA-event profiles. TensorRT outputs from all seven convolution layers are half precision on both FP16 engines. The final resize uses FP32. Internal accumulation precision may differ. Jetson PyTorch used an isolated NVIDIA 25.06 iGPU container with CUDA 12.9. Native TensorRT used CUDA 12.6. Differences in runtime versions and the container can also affect timing. The audit describes a separate repeat after image download activity ended."
)
p(
    "On RTX, PyTorch FP32 and TensorRT FP32 both scored 81.01246% pooled IoU. FP16 scored 81.00998%. GPU execution dropped substantially with TensorRT, while archive reads and preparation limited the change in end-to-end time."
)
save("runtime_summary", runtime_summary)
p(
    "Jetson FP16 cut median GPU execution from 10.79 to 2.72 ms per pair relative to PyTorch FP32. End-to-end p95 fell by 14.1% and module energy per pair by 35.1%. Both FP32 runtimes scored 81.01246% on Jetson. All six CNN configurations met every 100 ms deadline. Energy covers the RTX board or Jetson module as in the primary tables."
)
figure(10)
heading("Scope and limitations")
p(
    "The main cohort contains only sunny daytime scenes. In a separately selected 120-pair check covering six night or dawn/dusk scenes, including rain, the following scores use the same frozen rules."
)
table(
    ["Host", "CNN road IoU", "Hybrid road IoU", "Δ (pp)"],
    [
        [name, pp(a.cnn), pp(a.hybrid), f"{a.hybrid-a.cnn:+.3f}"]
        for h, name in zip(hosts, names)
        for a in [
            allpoints[
                (allpoints.group == "conditions")
                & (allpoints.host == h)
                & (allpoints["mode"] == "fp16")
            ]
            .set_index("method")
            .road
        ]
        if len(a)
    ],
)
p(
    "These additional scenes were selected by metadata after the primary cohort was frozen. They do not increase the primary sample size. Prior exposure screening depends on project records. Repeated drives may share roads. No inference about unseen cities, dedicated terrain labels, or other geometry implementations follows from this experiment."
)
p(
    "The accompanying study archive contains the full audit, hardware records, all denominators, per-scene and per-return metrics, counterbalanced run traces, raw telemetry, source patch, tests, manifests and reproducibility instructions."
)
doc.append("</body></html>")
Path("report.html").write_text("\n".join(doc))
