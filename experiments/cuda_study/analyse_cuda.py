"""Run from the experiment directory containing the two hosts and manifest."""

import json, hashlib, sys, itertools
import numpy as np, pandas as pd
from pathlib import Path
from collections import defaultdict

root = Path(".")
out = root / "tables"
out.mkdir(exist_ok=True)
hosts = ["rtx", "jetson"]
methods = ["geometry", "cuda", "cnn", "hybrid", "fused"]
labels = [
    "RANSAC + PCA (CPU)",
    "RANSAC + PCA (CUDA)",
    "C16-798 (B32)",
    "Hybrid (CPU geometry)",
    "Hybrid (CUDA)",
]


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def save(name, rows):
    f = pd.DataFrame(rows)
    f.to_csv(out / (name + ".csv"), index=False)
    f.to_json(out / (name + ".json"), orient="records", indent=2, double_precision=15)
    return f


def stats(a):
    a = np.asarray(a)
    return dict(
        mean=a.mean(),
        sd=a.std(),
        p50=np.percentile(a, 50),
        p95=np.percentile(a, 95),
        p99=np.percentile(a, 99),
        maximum=a.max(),
    )


def metrics(v):
    tn, fp, fn, tp = map(int, v)
    return dict(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        iou=100 * tp / (tp + fp + fn),
        precision=100 * tp / (tp + fp),
        recall=100 * tp / (tp + fn),
        f1=200 * tp / (2 * tp + fp + fn),
    )


def interval(a):
    return dict(lo=np.quantile(a, 0.025), hi=np.quantile(a, 0.975))


manifest = read(root / "manifest.json")
digest = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
assert len(manifest) == 1344
clock_rows = []
dev = []
quality = []
comparisons = []
numerics = []
sceneD = []
scores = []
observations = []
profiles = []
raw = {}
configs = []
sample = np.random.default_rng(42).integers(21, size=(10000, 21))
blocks = np.array(list(itertools.product(range(5), repeat=5)))
for host in hosts:
    directory = root / host
    for file in ["dev", "tuned"]:
        for d in (directory / (file + ".log")).read_text().splitlines():
            if not d.startswith("{"):
                continue
            r = json.loads(d)
            r.setdefault("graph", False)
            subset = [
                q
                for q in lines(directory / "tuned.jsonl")
                if q["mode"] == r["mode"] and q["parallel"] == r["parallel"]
            ]
            dev.append(
                dict(
                    host=host,
                    build=file,
                    **r,
                    final_kernel_non_graph_geo_changes=sum(
                        q["errors"]["geometry"][1] for q in subset
                    ),
                    final_kernel_non_graph_hybrid_changes=sum(
                        q["errors"]["hybrid"][1] for q in subset
                    ),
                )
            )
    if "dev" in sys.argv:
        continue
    data = lines(directory / "primary.jsonl")
    if "accuracy" not in sys.argv:
        standalone = lines(directory / "standalone.jsonl")
        assert (
            len(standalone) == 1344
            and sum(r["n"] for r in standalone) == 104630778
            and not any(r["changes"] for r in standalone)
        )
        assert (directory / "schedule.log").read_text().rstrip().endswith("DONE")
        assert digest in (directory / "frozen.sha").read_text()
    assert len(data) == len(manifest)
    assert sum(r["eligible"] for r in data) == 103467432
    if host == "rtx":
        hashes = [r["labels"] for r in data]
    assert hashes == [r["labels"] for r in data]
    for r, m in zip(data, manifest):
        assert (r["scene"], r["timestamp"], r["ret"]) == (
            m["segment"],
            m["timestamp"],
            m["return_index"],
        )
        assert r["eligible"] == sum(m["point_target_counts"][k] for k in ["0", "1"])
        assert r["errors"]["geometry"][0] == m["valid_points"]
    byscene = sorted(set(r["scene"] for r in data))
    assert len(byscene) == 21
    for scene in ["all"] + byscene:
        subset = data if scene == "all" else [r for r in data if r["scene"] == scene]
        for k in data[0]["errors"]:
            a = np.array([r["errors"][k] for r in subset])
            numerics.append(
                dict(
                    host=host,
                    scene=scene,
                    field=k,
                    elements=int(a[:, 0].sum()),
                    changes=int(a[:, 1].sum()),
                    changed_pct=100 * a[:, 1].sum() / a[:, 0].sum(),
                    mae=a[:, 2].sum() / a[:, 0].sum(),
                    maximum=a[:, 3].max(),
                )
            )
        for method, key in zip(
            methods, ["cpu_geometry", "geometry", "cnn", "cpu_hybrid", "hybrid"]
        ):
            for ret in [0, 1, 2]:
                counts = np.sum(
                    [q[key] for q in subset if not ret or q["ret"] == ret], axis=0
                )
                assert sum(counts) == sum(
                    q["eligible"] for q in subset if not ret or q["ret"] == ret
                )
                quality.append(
                    dict(
                        host=host,
                        scene=scene,
                        ret=ret,
                        method=method,
                        **metrics(counts),
                    )
                )
    frame = pd.DataFrame(quality).query('host==@host and ret==0 and scene!="all"')
    for a, b in [
        ("fused", "cnn"),
        ("cuda", "geometry"),
        ("fused", "hybrid"),
        ("hybrid", "cnn"),
    ]:
        for key in ["iou", "precision", "recall"]:
            values = frame.pivot(index="scene", columns="method", values=key)
            d = values[a] - values[b]
            sceneD.extend(
                dict(host=host, scene=s, metric=key, first=a, reference=b, delta=x)
                for s, x in d.items()
            )
            comparisons.append(
                dict(
                    host=host,
                    metric=key,
                    first=a,
                    reference=b,
                    mean=d.mean(),
                    median=d.median(),
                    improved=int((d > 0).sum()),
                    **interval(d.values[sample].mean(1)),
                )
            )
    if "accuracy" in sys.argv:
        continue
    for method in methods:
        path = directory / "runs"
        stages = pd.DataFrame(read(path / (method + "-profile.json")))
        assert len(stages) == 63
        for k in stages:
            profiles.append(dict(host=host, method=method, stage=k, **stats(stages[k])))
        for rep in range(5):
            p = path / f"{method}-{rep}.json"
            r = read(p)
            tr = np.asarray(r["trace"])
            n = len(tr)
            idx, before, ready, end = tr.T
            assert n >= 63 and n % 63 == 0 and np.array_equal(idx, np.arange(n) % 63)
            assert np.all(np.diff(tr[:, 1:].ravel()) >= 0)
            assert (
                r["manifest"] == digest
                and r["start"] <= before[0]
                and end[-1] <= r["stop"]
            )
            secs = (r["stop"] - r["start"]) / 1e9
            assert secs >= 120
            latency = (end - before) / 1e6
            raw[host, method, rep] = latency
            telemetry = lines(p.with_suffix(".jsonl"))
            t = np.array([q["t"] for q in telemetry])
            power = np.array([q["watts"] for q in telemetry])
            assert np.all(np.diff(t) > 0) and t[0] <= r["idle"] and t[-1] >= r["stop"]

            def integrate(a, b):
                u = np.r_[a, t[(t > a) & (t < b)], b]
                assert np.diff(u).max() < 2e9
                return np.trapezoid(np.interp(u, t, power), (u - a) / 1e9)

            joules = integrate(r["start"], r["stop"])
            idle = integrate(r["idle"], r["warm"]) / ((r["warm"] - r["idle"]) / 1e9)
            w = [q for q in telemetry if r["start"] <= q["t"] <= r["stop"]]
            assert all(not set(q.get("compute_pids", [])) - {r["pid"]} for q in w)

            def cpu(q):
                return np.array(q["cpu"].split()[1:9], float)

            ticks = cpu(w[-1]) - cpu(w[0])
            busy = 100 * (1 - ticks[3:5].sum() / ticks.sum())
            proc = (
                100
                * (
                    sum(map(int, w[-1]["proc_ticks"]))
                    - sum(map(int, w[0]["proc_ticks"]))
                )
                / w[0]["tick_hz"]
                / ((w[-1]["t"] - w[0]["t"]) * 1e-9)
            )
            mj = np.nan if host == "rtx" and method == "geometry" else joules * 1000 / n
            gpu_mem = (
                max(
                    [
                        q.get("process_gpu_bytes", {}).get(str(r["pid"]), 0) or 0
                        for q in w
                    ]
                )
                / 2**20
            )
            mem = max((q["total_kib"] - q["available_kib"]) / 1024 for q in w)
            clocks = [
                float(q.get("gpu_mhz") or (int(q["jet_gpu_hz"] or 0) / 1e6)) for q in w
            ]
            cpu0 = [int(q["cpu_khz"]) / 1000 for q in w if q["cpu_khz"]]
            clock_rows.append(
                dict(
                    host=host,
                    method=method,
                    rep=rep,
                    gpu_min=min(clocks),
                    gpu_median=np.median(clocks),
                    gpu_max=max(clocks),
                    cpu0_min=min(cpu0),
                    cpu0_median=np.median(cpu0),
                    cpu0_max=max(cpu0),
                    temp_max=max(q["temp"] for q in w),
                    cpu_background_cores=(sum(ticks) - sum(ticks[3:5]))
                    / w[0]["tick_hz"]
                    / ((w[-1]["t"] - w[0]["t"]) * 1e-9)
                    - proc / 100,
                )
            )
            observations.append(
                dict(
                    host=host,
                    method=method,
                    rep=rep,
                    n=n,
                    seconds=secs,
                    **stats(latency),
                    fps=n / secs,
                    miss=100 * np.mean(latency > 100),
                    miss_count=int(sum(latency > 100)),
                    rss_mib=r["rss_kib"] / 1024,
                    peak_used_system_mib=mem,
                    process_gpu_mib=gpu_mem if host == "rtx" else np.nan,
                    workspace_mib=r["workspace_bytes"] / 2**20,
                    context_mib=r["engine_context_bytes"] / 2**20,
                    process_cpu_pct=proc,
                    system_cpu_pct=busy,
                    gpu_pct=np.mean([q["gpu"] for q in w if q["gpu"] != None]),
                    max_temp=max(q["temp"] for q in w),
                    sensor_hz=len(w) / secs,
                    watts=joules / secs if np.isfinite(mj) else np.nan,
                    idle_w=idle,
                    energy_mj=mj,
                    rail_joules=joules,
                    throttle_flags=str(sorted(set(q.get("throttle") for q in w))),
                    archive_ms=np.mean(ready - before) / 1e6,
                    pipeline_ms=np.mean(end - ready) / 1e6,
                )
            )
save("optimization", dev)
if "dev" in sys.argv:
    sys.exit()
save("numerical", numerics)
save("scene_deltas", sceneD)
save("scene_intervals", comparisons)
acc = save("accuracy", quality)
if "accuracy" in sys.argv:
    sys.exit()
runs = save("repetitions", observations)
stage = save("stages", profiles)
for host in hosts:
    for method in methods:
        a = (
            acc.query('host==@host and method==@method and scene=="all" and ret==0')
            .iloc[0]
            .to_dict()
        )
        s = runs.query("host==@host and method==@method")
        for k in [
            "p50",
            "p95",
            "p99",
            "fps",
            "miss",
            "energy_mj",
            "watts",
            "process_cpu_pct",
            "system_cpu_pct",
            "gpu_pct",
            "mean",
            "archive_ms",
            "pipeline_ms",
        ]:
            a[k] = s[k].mean()
            a[k + "_sd"] = s[k].std()
            if s[k].notna().all():
                for t, v in interval(s[k].values[blocks].mean(1)).items():
                    a[k + "_" + t] = v
        for k in [
            "process_gpu_mib",
            "peak_used_system_mib",
            "rss_mib",
            "workspace_mib",
            "context_mib",
            "max_temp",
        ]:
            a[k] = s[k].max()
        a["explicit_mib"] = 0.0
        if method != "geometry":
            mem = read(root / host / f"mem-{method}.json")
            assert mem["pairs"] == 63 and mem["method"] == method
            a["explicit_mib"] = (
                mem["pool_bytes"] + mem["io_bytes"] + mem["peak_trt_bytes"]
            ) / 2**20
        a["n"] = s.n.sum()
        a["miss_count"] = s.miss_count.sum()
        for key in ["p50", "p95", "p99"]:
            gpu = stage.query('host==@host and method==@method and stage=="gpu"')
            a["gpu_" + key] = gpu.iloc[0][key] if len(gpu) else np.nan
        a["boundary"] = "module" if host == "jetson" else "GPU board"
        scores.append(a)
    for a, b in [("geometry", "cuda"), ("hybrid", "fused"), ("cnn", "fused")]:
        for metric in ["p95", "energy_mj"]:
            f = runs.query("host==@host").pivot(
                index="rep", columns="method", values=metric
            )
            x, y = f[a].values, f[b].values
            if np.isnan(x).any():
                continue
            for name, fn in [
                ("ratio", lambda u, v: u / v),
                ("reduction_pct", lambda u, v: 100 * (1 - v / u)),
                ("difference", lambda u, v: u - v),
            ]:
                configs.append(
                    dict(
                        host=host,
                        baseline=a,
                        variant=b,
                        metric=metric,
                        stat=name,
                        value=fn(x.mean(), y.mean()),
                        **interval(fn(x[blocks].mean(1), y[blocks].mean(1))),
                    )
                )
save("clocks", clock_rows)
save("performance_intervals", configs)
summary = save("summary", scores)
save("primary", summary[summary.method.isin(["cuda", "cnn", "fused"])])
print(
    summary[
        ["host", "method", "iou", "p95", "fps", "miss", "energy_mj", "gpu_p95"]
    ].to_string(index=False)
)
