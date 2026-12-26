from pathlib import Path
import pandas as pd, numpy as np
from base64 import b64encode
import json


def read(k):
    return pd.read_csv("tables/" + k + ".csv")


S = read("summary").set_index(["host", "method"])
A = read("scene_intervals")
U = read("performance_intervals")
V = read("numerical")
P = read("stages")
R = read("repetitions")
O = read("optimization")
hosts = ["rtx", "jetson"]
titles = ["RTX 5090 workstation", "Jetson Orin Nano 8 GB"]
M = ["geometry", "cuda", "cnn", "hybrid", "fused"]
label = dict(
    zip(
        M,
        [
            "RANSAC + PCA (CPU)",
            "RANSAC + PCA (CUDA)",
            "C16-798 (B32)",
            "Hybrid (CPU geometry)",
            "Hybrid voxel fusion (CUDA)",
        ],
    )
)
doc = [
    """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Road segmentation on CUDA | Waymo TOP LiDAR</title><style>
body{max-width:1080px;margin:44px auto;padding:0 24px;background:white;color:#18303e;font:17px/1.55 system-ui}
h1,h2,h3{line-height:1.14;letter-spacing:-.025em}h1{font-size:clamp(34px,5vw,56px);max-width:950px}h2{border-top:2px solid #006d69;padding-top:18px;margin-top:46px}small,strong{color:#006964}small{letter-spacing:.08em}p{max-width:89ch}
figure{margin:28px 0}img{width:100%}figcaption{color:#475d68;font-size:14px}div{overflow:auto}
table{width:100%;font-variant-numeric:tabular-nums;font-size:14px;border-collapse:collapse}
td,th{padding:9px 7px;border-bottom:1px solid #d8e4e6;text-align:right}th{background:#e4f0ef}td:first-child,th:first-child{text-align:left}
@media print{figure,table{break-inside:avoid}h2,h3{break-after:avoid}body{font-size:12px}td,th{padding:4px;font-size:10px}}
</style></head><body><small>WAYMO TOP LIDAR &nbsp; / &nbsp; IMPLEMENTATION STUDY &nbsp; / &nbsp; TWO RETURNS</small>"""
]


def el(tag, s):
    doc.append(f"<{tag}>{s}</{tag}>")


def p(s):
    el("p", s)


def h(s):
    el("h2", s)


def table(cols, rows):
    doc.append(
        "<div><table><thead><tr>"
        + "".join("<th>" + x + "</th>" for x in cols)
        + "</tr></thead><tbody>"
    )
    for r in rows:
        doc.append("<tr>" + "".join("<td>" + str(x) + "</td>" for x in r) + "</tr>")
    doc.append("</tbody></table></div>")


def fig(n, caption):
    f = next(Path("figures").glob(f"{n:02d}-*.svg"))
    el(
        "figure",
        f'<img alt="{f.stem}" src="data:image/svg+xml;base64,{b64encode(f.read_bytes()).decode()}"><figcaption>{n:02d} · {caption}</figcaption>',
    )


def fmt(x):
    return "—" if pd.isna(x) else f"{x:,.2f}"


def effect(host, a, b, k="p95", stat="ratio"):
    return U.query(
        "host==@host and baseline==@a and variant==@b and metric==@k and stat==@stat"
    ).iloc[0]


def ci(r):
    return f"{r.value:.2f} [{r.lo:.2f}, {r.hi:.2f}]"


def stage(host, m, k):
    return P.query("host==@host and method==@m and stage==@k")["mean"].iloc[0]


j = S.loc["jetson"]
r = S.loc["rtx"]
f = j.loc["fused"]
c = j.loc["cnn"]
el("h1", f"CUDA voxel fusion reaches {f.p95:.2f} ms p95 on Jetson")
p(
    f"<strong>For a 10 Hz stream, use C16-798 alone when latency and energy matter most.</strong> The CUDA hybrid recovered additional road points, gaining {f.iou-c.iou:.3f} percentage points of pooled IoU on Jetson. That gain remains uncertain across scenes. Its p95 was {f.p95-c.p95:+.2f} ms relative to the CNN, and its module input energy changed by {f.energy_mj-c.energy_mj:+.1f} mJ per pair."
)
p(
    "We tested whether the cost of fusing geometric evidence with a neural classifier came primarily from the original CPU implementation. The working hypothesis was that parallel processing of voxels could meet the 100 ms deadline while preserving the original decisions. The primary cohort and all decision rules were frozen before the port."
)
h("Primary results")
p(
    "Each frame includes both TOP LiDAR returns. Accuracy pools 103,467,432 eligible labels across 672 paired frames. Latency is the mean of five independent run p95 values. Energy is the mean gross energy per completed pair."
)
for host, name in zip(hosts, titles):
    el("h3", name)
    table(
        ["Method", "Road IoU", "Precision", "Recall", "P95 latency", "Energy/frame"],
        [
            [
                label[m],
                *(f"{a[k]:.2f}%" for k in ["iou", "precision", "recall"]),
                f"{a.p95:.2f} ms",
                f"{a.energy_mj:,.1f} mJ",
            ]
            for m in ["cuda", "cnn", "fused"]
            for a in [S.loc[host, m]]
        ],
    )
    p(
        "NVML measures the GPU board, including background draw. It excludes CPU energy. The CPU-only cost is unavailable."
        if host == "rtx"
        else "VDD_IN measures Jetson module input in 25 W mode. These readings include CPU and GPU consumption. The two platforms have different energy boundaries."
    )
h("How much time did the port save?")
for host, name in zip(hosts, titles):
    el("h3", name)
    table(
        [
            "Implementation",
            "p50 ms",
            "p95 ± SD",
            "p99 ms",
            "GPU p95 ms",
            "Pairs/s",
            "Miss >100 ms",
            "mJ/pair",
        ],
        [
            [
                label[m],
                fmt(a.p50),
                f"{a.p95:.2f} ± {a.p95_sd:.2f}",
                fmt(a.p99),
                fmt(a.gpu_p95),
                fmt(a.fps),
                f"{a.miss:.3f}%",
                fmt(a.energy_mj),
            ]
            for m in M
            for a in [S.loc[host, m]]
        ],
    )
    table(
        [
            "Port",
            "p95 speedup × [95% CI]",
            "p95 removed % [95% CI]",
            "Energy reduction % [95% CI]",
        ],
        [
            [
                l,
                ci(effect(host, a, b)),
                ci(effect(host, a, b, stat="reduction_pct")),
                (
                    ci(effect(host, a, b, "energy_mj", "reduction_pct"))
                    if a != "geometry" or host != "rtx"
                    else "—"
                ),
            ]
            for a, b, l in [
                ("geometry", "cuda", "Geometry"),
                ("hybrid", "fused", "Hybrid"),
            ]
        ],
    )
    p(
        "The GPU p95 comes from a separate 63-pair CUDA event profile with five warm pairs. These profiles can capture a different clock distribution than the sustained tests. For the original hybrid it measures CNN execution alone. For the CUDA hybrid it measures elapsed device work from preprocessing through the final mask, including the wait for the slower stream. Transfers are timed separately."
    )
p(
    "Speedups use the ratio of the two mean p95 values. Intervals resample entire matched repetition blocks, using all 3,125 ordered samples with replacement from five blocks. With five runs these intervals capture limited run variability. The reduction includes memory movement, scheduling and preprocessing changes along with the geometric kernels."
)
fig(
    1,
    "Run-level 95% intervals. The dashed line marks the 100 ms budget. Geo denotes the ground flag as a road proxy. Mix denotes voxel fusion with CPU or CUDA geometry.",
)
fig(
    2,
    "End-to-end speedup from substituting CUDA for CPU geometry. The CNN remains TensorRT FP16.",
)
fig(
    3,
    "Higher and farther left is preferable. CPU and CUDA markers share accuracy where masks agree.",
)
fig(
    4,
    "Within each panel, farther left indicates lower measured energy. No CPU-only workstation energy is inferred from the idle GPU.",
)
h("Do the additional road detections generalize?")
for host, name in zip(hosts, titles):
    el("h3", name)
    v = A.query("host==@host and first=='fused' and reference=='cnn'")
    table(
        ["Hybrid − CNN", "Mean pp", "Median pp", "Improved", "Paired 95% CI, pp"],
        [
            [
                q.metric,
                f'{q["mean"]:+.3f}',
                f'{q["median"]:+.3f}',
                f"{int(q.improved)} / 21",
                f"[{q.lo:+.3f}, {q.hi:+.3f}]",
            ]
            for _, q in v.iterrows()
        ],
    )
    a, b = S.loc[host, "fused"], S.loc[host, "cnn"]
    p(
        f"Pooling confusion counts gives {int(a.tp-b.tp):+,} true positives and {int(a.fp-b.fp):+,} false positives relative to the CNN. Precision changed by {a.precision-b.precision:+.3f} pp and recall by {a.recall-b.recall:+.3f} pp."
    )
p(
    "The 95% IoU intervals contain zero. Fourteen of 21 segments improved. The evidence is insufficient to establish a consistent gain. Each paired draw sampled 21 complete segments with replacement, repeated 10,000 times with seed 42. Both platforms use the same scenes. The wider study population is limited by daytime selection and geographic clustering."
)
fig(
    8,
    "Each pair of bars describes one shared segment. Magnitudes vary enough to reverse the direction of the effect.",
)
fig(9, "Each segment has equal weight. The dotted reference marks zero improvement.")
h("Numerical verification")
p(
    "Road and lane marker (18, 19) are positives. IDs 0 and 20 are ignored. Walkable and sidewalk (21, 22) are negatives. The reference was recomputed from the original CPU geometry code for every return. Intermediate arrays were exposed by instrumenting that code outside timed regions. Scoring confirmed manifest order, archive checksums, original per-return label hashes, eligible counts and original confusion counts. All 104,630,778 valid point rows were checked, including ignored labels for output agreement. Undirected ground edges were compared using 62 neighbor bits per cell. Signs of PCA normals were aligned before component comparison."
)
table(
    ["Comparison", "RTX mean |Δ|", "RTX max |Δ|", "Jetson mean |Δ|", "Jetson max |Δ|"],
    [
        [
            k,
            *[
                f"{z:.3g}"
                for host in hosts
                for q in [V.query("scene=='all' and host==@host and field==@k").iloc[0]]
                for z in [q.mae, q.maximum]
            ],
        ]
        for k in [
            "key",
            "order",
            "best",
            "count",
            "edges",
            "plane",
            "center",
            "cov",
            "eigen",
            "normal",
            "ground",
            "region",
            "height_valid",
            "height",
            "neural_logit",
            "evidence",
            "logit",
            "geometry",
            "hybrid",
        ]
    ],
)
p(
    "Voxel addresses, point order, winning triplets, inlier counts, neighborhood masks, component sizes and both final masks agreed. The separate standalone CUDA path also reproduced the archived ground decisions. CUDA versus CPU differences in road IoU, precision and recall are each 0.000 pp, with paired 95% intervals [0, 0]. This describes the observed cohort. Small differences in eigenvectors can occur when eigenvalues nearly coincide. No thresholds were retuned. Full counts by scene are in the numerical and accuracy tables."
)
h("Implementation and optimization history")
p(
    "The CPU path promotes XYZ to float64, sorts points within 0.5 m voxels, scores 32 plane hypotheses or enumerates small sets, refines the first best consensus by PCA and constructs radius-two ground components. Confidence, slope, local residual and a lower-quartile elevation from neighboring 2 m tiles feed the fixed signed rule. The hybrid adds four times that evidence to the point logit and applies a zero cutoff."
)
p(
    "The CUDA path stages float32 inputs once, packs signed voxel coordinates, groups with CUB radix sort and prefix sums, and ranks points lexicographically within each voxel. It preloads the seed-42 PCG64 raw stream. CUDA maps words to population-specific triplets in the original batch order, including bounded-integer rejection. Warp lanes evaluate candidates, then a reduction retains the earliest winner. Double precision protects the consensus and centered covariance. Each fit uses a symmetric 3 × 3 Jacobi eigensolver. A spatial hash, atomic union and path shortening form components. Supported tile anchors predict local elevation on the device."
)
p(
    "The neural stream starts after organized input preparation. TensorRT writes GPU-resident FP32 logits using the unchanged FP16-enabled engine. A stream event joins the two paths for pointwise fusion. Only masks and a status code return to the host in steady state. Separate event profiles expose the elapsed overlap. Adding CNN time to geometric time would double-count overlapped execution."
)
table(
    ["Development variant", "RTX ms/pair", "Jetson ms/pair"],
    [
        [
            title,
            *[
                fmt(
                    O.query(
                        "host==@host and build==@build and mode==@mode and parallel==@parallel and graph==@graph"
                    ).mean_pair_ms.iloc[0]
                )
                for host in hosts
            ],
        ]
        for title, build, mode, parallel, graph in [
            ("FP32 hypothesis trial", "dev", 2, False, False),
            ("Double fit, four sorts", "dev", 0, False, False),
            ("Single sort and local rank", "dev", 1, False, False),
            ("Overlap streams", "dev", 1, True, False),
            ("Path shortening, sequential", "tuned", 1, False, False),
            ("Path shortening, concurrent", "tuned", 1, True, False),
            ("Concurrent + CNN graph", "tuned", 1, True, True),
        ]
    ],
)
p(
    "These short engineering trials measured paired pipeline wall time on eight historical regression pairs with archives already loaded. The full 32-pair regression suite tested numerical behavior independently. FP32 hypothesis arithmetic changed 22 geometric point decisions on RTX, so it was rejected. Mixed precision preserved decisions. The single-sort implementation traded global sorting passes for local comparisons, which may cost more in unusually dense voxels. The small additional CNN graph change was insufficient to justify introducing graph replay into the primary path. The full dynamic geometry path was not graph captured."
)
fig(
    5,
    "Profiled GPU stages. CNN wait is only uncovered time at the stream join. Staging includes copying host arrays into pinned memory. Unattributed host and synchronization overhead is excluded.",
)
for host, name in zip(hosts, titles):
    p(
        f'{name} averaged {stage(host,"fused","ransac"):.3f} ms in RANSAC, {stage(host,"fused","pca"):.3f} ms in PCA and {stage(host,"fused","voxel"):.3f} ms in voxel processing per hybrid pair. Archive reads averaged {S.loc[host,"fused"].archive_ms:.2f} ms during sustained replay.'
    )
h("Hardware and experimental controls")
table(
    ["Platform", "CPU", "Memory", "CUDA", "TensorRT", "Power control"],
    [
        [
            "RTX 5090",
            "9800X3D, 8C/16T",
            "32 GB + 32 GB GPU",
            "12.9",
            "10.13.3.9",
            "450 W limit",
        ],
        ["Orin Nano", "6 × A78AE", "8 GB shared", "12.6", "10.3.0", "25 W mode"],
    ],
)
p(
    "Both hosts used the previous independently built TensorRT engines from the identical C16-798 B32 graph, 72,225 parameters, one 64 × 2650 return per inference. Architecture-specific CUDA builds targeted sm_120 and sm_87. Raw hardware inventories, engine metadata, compiler logs and hashes accompany the report."
)
p(
    "Each platform cycled five method orders. Every process used one BLAS thread, a loaded idle interval, a full 63-pair warm pass and complete measured passes totaling at least 120 s. Performance pairs are positions 0, 15 and 31 of each frozen scene. The outer timer covers warm local archive reads through both host masks. Model loading, compilation, scoring, raw sensor conversion and visualization are excluded. Throughput divides completed pairs by measured elapsed time. Power is integrated with interpolated interval endpoints."
)
clock = read("clocks")
table(
    [
        "Platform / method",
        "GPU MHz range",
        "CPU 0 MHz range",
        "Peak °C",
        "Process CPU %",
        "GPU %",
        "Peak RSS MiB",
    ],
    [
        [
            name + " / " + label[m],
            f"{q.gpu_min.min():.0f}–{q.gpu_max.max():.0f}",
            f"{q.cpu0_min.min():.0f}–{q.cpu0_max.max():.0f}",
            fmt(q.temp_max.max()),
            fmt(a.process_cpu_pct),
            fmt(a.gpu_pct),
            fmt(a.rss_mib),
        ]
        for host, name in zip(hosts, titles)
        for m in M
        for q in [clock.query("host==@host and method==@m")]
        for a in [S.loc[host, m]]
    ],
)
p(
    "The Jetson reboot restored adaptive frequencies. The 25 W mode remained active, with permitted CPU frequencies of 729.6–1,344 MHz and GPU frequencies of 306–918 MHz. Maximum clock locking required privileges unavailable to the study. The preceding CPU study had fixed clock limits. All ratios here use fresh measurements under a common governor on each host. Workload-dependent clock changes are part of this deployment result. CPU usage is normalized to one core. CPU 0 frequencies do not identify the scheduled core."
)
p(
    "The RTX hybrid sustained higher mean throughput than the baseline CNN even though its tail latency was longer. The CNN retained host input preparation (1.93 ms per pair in the RTX profile) and host point extraction. Fusion used device preparation and transferred only final masks. The measured comparison covers both changes. It cannot isolate the cost of adding geometry to an equally optimized GPU-preprocessed CNN."
)
for host, name in zip(hosts, titles):
    occ = pd.read_csv(Path(host) / "occupancy.csv").set_index("kernel")
    p(
        f"{name} · CUDA occupancy estimates from the compiled kernels cap resident warps at {occ.loc['fit<D>','theoretical_pct']:.1f}% for double-precision RANSAC and {occ.loc['pca','theoretical_pct']:.1f}% for PCA. PCA uses {int(occ.loc['pca','registers'])} registers per thread. These resource limits do not measure actual active warps."
    )
p(
    "The fourth Jetson CUDA hybrid run recorded 71.74 ms p95. Its trace included 109 of 1,160 samples at 408 MHz. The four other runs recorded no samples at that frequency. Its average temperature was 46.8 °C and the workload checks found no contamination. This suggests a clock effect, though a sampled frequency trace cannot establish causality. The result remains in the five-run average. The longest observed CUDA hybrid pair took 88.19 ms on Jetson."
)
fig(
    6,
    "A separate 63-pair replay measured the CUDA buffer pool, input and output buffers and the TensorRT allocator high-water mark. These totals exclude driver overhead and allocations outside these interfaces. Workstation per-process NVML peaks are available in summary.csv. Equivalent whole-process GPU usage was unavailable on Jetson shared memory.",
)
fig(
    7,
    "Empirical quantiles pooled across replay passes for visualization only. Run-level statistics use independent repetitions.",
)
fig(
    10,
    "The deadline is evaluated on each pair. Sustained replay excludes vehicle integration, input queues and downstream control.",
)
h("Deployment decision and limitations")
p(
    f'On Jetson the CUDA ground proxy reached {j.loc["cuda"].p95:.2f} ms p95 and the hybrid reached {f.p95:.2f} ms. They missed {int(j.loc["cuda"].miss_count):,} and {int(f.miss_count):,} deadlines respectively. Ground estimation accepts flat non-road surfaces. Its lower semantic precision limits its value as a road classifier even when it meets the timing target.'
)
for host, name in zip(hosts, titles):
    a, b = S.loc[host, "fused"], S.loc[host, "cnn"]
    p(
        f"{name} · The hybrid gained {a.iou-b.iou:.3f} pooled IoU pp at {a.p95-b.p95:+.2f} ms p95 and {a.energy_mj-b.energy_mj:+.1f} mJ per pair relative to the CNN. Choose the CNN for the accuracy and efficiency balance. Consider the hybrid if recovering additional road points has enough value to absorb the precision trade-off."
    )
p(
    "The test covers warm replay of prepared Waymo TOP inputs. It does not establish field reliability or a hard real-time guarantee. Temperatures, clocks, utilization and power are sampled. Brief events may escape observation. Nsight Systems was unavailable, and Jetson Nsight Compute required elevated privileges. Compiler output and event timing support stage-level conclusions. Hardware counter measurements of bandwidth, divergence, achieved occupancy and atomic stalls remain unavailable."
)
p(
    "See README.md for rebuild and reproduction instructions. The archive includes per-frame timings, telemetry, numerical diagnostics, development trials, source and the frozen manifest."
)
doc.append("</body></html>")
Path("report.html").write_text("\n".join(doc))
