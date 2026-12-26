"""Aggregate raw per-frame traces, scene counts and timestamped power samples."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("results")
tables = root / "tables"
tables.mkdir(parents=True, exist_ok=True)
settings = json.loads(Path(__file__).with_name("settings.json").read_text())


def read(path):
    return json.loads(path.read_text())


def save(name, records):
    frame = pd.DataFrame(records)
    frame.to_csv(tables / (name + ".csv"), index=False)
    frame.to_json(tables / (name + ".json"), orient="records", indent=2)
    return frame


def metrics(counts):
    tn, fp, fn, tp = map(int, counts)

    def pct(a, b):
        return 100 * a / b if b else np.nan

    road = pct(tp, tp + fp + fn)
    other = pct(tn, tn + fp + fn)
    return dict(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        road=road,
        nonroad=other,
        miou=(road + other) / 2,
        precision=pct(tp, tp + fp),
        recall=pct(tp, tp + fn),
        f1=pct(2 * tp, 2 * tp + fn + fp),
        accuracy=pct(tp + tn, sum(counts)),
    )


def latency(x):
    return dict(
        mean=np.mean(x),
        sd=np.std(x),
        p50=np.median(x),
        p95=np.percentile(x, 95),
        p99=np.percentile(x, 99),
        maximum=max(x),
        miss_pct=np.mean(x > 100) * 100,
    )


def energy(record, path):
    samples = [json.loads(line) for line in path.read_text().splitlines() if line]
    t = np.array([r["t"] for r in samples], dtype=np.int64)
    p = np.array([r["watts"] for r in samples])

    def interval(a, b):
        sel = (t > a) & (t < b)
        times = np.r_[a, t[sel], b]
        assert t[0] <= a < b <= t[-1] and np.diff(times).max() < 2e9
        return np.trapezoid(np.interp(times, t, p), (times - a) / 1e9)

    start, end = record["start"], record["stop"]
    baseline = interval(record["idle"], record["warm"]) / (
        (record["warm"] - record["idle"]) / 1e9
    )
    joules = interval(start, end)
    seconds = (end - start) / 1e9
    n = len(record["trace"])
    valid = (t >= start) & (t <= end)
    window = [r for r in samples if start <= r["t"] <= end]
    return dict(
        idle_w=baseline,
        mean_w=joules / seconds,
        peak_w=max(p[valid]),
        joules=joules,
        mj=1000 * joules / n,
        dynamic_mj=1000 * (joules - baseline * seconds) / n,
        frames_per_j=n / joules,
        hz=valid.sum() / seconds,
        max_temp=max(r["temp"] for r in window if r["temp"] is not None),
        min_available_mib=min(r["available_kib"] for r in window) / 1024,
        gpu_peak_mib=max(
            (r["gpu_mem"] / 2**20 for r in window if "gpu_mem" in r), default=None
        ),
        max_load=max(r["load"] for r in window),
        gpu_mean_pct=np.mean([r["gpu"] for r in window if r["gpu"] is not None]),
        other_compute=sum(
            bool(set(r.get("compute_pids", [])) - {record["pid"]}) for r in window
        ),
        throttle_flags=str(sorted({r["throttle"] for r in window if "throttle" in r})),
    )


counts = []
classes = []
traces = []
stages = []
summaries = []
for host in ["rtx", "jetson"]:
    folder = root / host
    for group in ["primary", "regression", "conditions"]:
        for mode in ["fp16", "torch", "fp32"]:
            file = folder / (group + "-" + mode) / "scores.json"
            if not file.exists():
                continue
            raw = pd.DataFrame(read(file))
            for name, part in raw.groupby("method"):
                for scene, subset in [("all", part), *part.groupby("scene")]:
                    for ret, slice_ in [("all", subset), *subset.groupby("ret")]:
                        counts.append(
                            dict(
                                host=host,
                                group=group,
                                mode=mode,
                                method=name,
                                scene=scene,
                                ret=ret,
                                **metrics(np.sum(slice_["counts"].tolist(), axis=0))
                            )
                        )
                fps = np.sum(part.fp.tolist(), axis=0)
                for label, n in enumerate(fps):
                    classes.append(
                        dict(
                            host=host,
                            group=group,
                            mode=mode,
                            method=name,
                            label=label,
                            fp=n,
                            share_pct=100 * n / fps.sum(),
                        )
                    )
    for path in sorted((folder / "runs").glob("*.json")):
        record = read(path)
        if "profile" in path.name:
            frame = pd.DataFrame(record)
            name = path.stem.split("-")[0]
            for col in frame:
                stages.append(
                    dict(
                        host=host, method=name, stage=col, **latency(frame[col].values)
                    )
                )
            continue
        trace = np.asarray(record["trace"], dtype=np.int64)
        idx, before, ready, end = trace.T
        n = len(trace)
        seconds = (record["stop"] - record["start"]) / 1e9
        assert seconds >= 120 and n % 63 == 0 and np.array_equal(idx, np.arange(n) % 63)
        assert np.all((before <= ready) & (ready <= end))
        data = dict(
            host=host,
            method=record["method"],
            rep=record["rep"],
            n=n,
            seconds=seconds,
            fps=n / seconds,
            points_s=np.sum(np.array(record["eligible"])[idx]) / seconds,
            rss_mib=record["rss_kib"] / 1024,
        )
        for boundary, time in [
            ("pipeline", end - ready),
            ("archive", ready - before),
            ("end_to_end", end - before),
        ]:
            traces.append({**data, "boundary": boundary, **latency(time / 1e6)})
        summaries.append({**data, **energy(record, path.with_suffix(".jsonl"))})

acc = save("accuracy", counts)
save("false_positives", classes)
save("stages", stages)
dur = save("latency", traces)
power = save("energy", summaries)
if len(acc):
    scenes = acc[
        (acc.scene != "all")
        & (acc.ret == "all")
        & (acc["mode"] == "fp16")
        & (acc.group == "primary")
    ]
    save(
        "scene_means",
        scenes.groupby(["host", "method"])[
            ["road", "nonroad", "miou", "precision", "recall", "f1", "accuracy"]
        ]
        .mean()
        .reset_index(),
    )
    boot = []
    for host, subset in scenes.groupby("host"):
        matrix = subset.pivot(index="scene", columns="method", values="road")
        delta = (matrix.hybrid - matrix.cnn).values
        rng = np.random.default_rng(42)
        draws = rng.integers(
            0, len(delta), size=(settings["bootstrap_draws"], len(delta))
        )
        lo, hi = np.percentile(delta[draws].mean(1), [2.5, 97.5])
        boot.append(
            dict(
                host=host,
                n=len(delta),
                mean=delta.mean(),
                median=np.median(delta),
                improved_pct=100 * np.mean(delta > 0),
                lo=lo,
                hi=hi,
            )
        )
        save(host + "_deltas", matrix.assign(delta=delta).reset_index())
    print(save("bootstrap", boot).to_string(index=False))
if len(dur):
    agg = dur[dur.boundary == "end_to_end"].merge(
        power,
        on=["host", "method", "rep", "n", "seconds", "fps", "points_s", "rss_mib"],
    )
    cols = [
        "p95",
        "mean",
        "p50",
        "p99",
        "maximum",
        "fps",
        "points_s",
        "miss_pct",
        "rss_mib",
        "mj",
        "dynamic_mj",
        "mean_w",
        "idle_w",
        "frames_per_j",
        "max_temp",
        "gpu_peak_mib",
    ]
    summary = agg.groupby(["host", "method"])[cols].agg(["mean", "std"])
    summary.columns = ["_".join(k) for k in summary.columns]
    save("repetitions", summary.reset_index())
    print(
        summary[
            [
                "p95_mean",
                "p95_std",
                "fps_mean",
                "miss_pct_mean",
                "mj_mean",
                "dynamic_mj_mean",
            ]
        ].to_string()
    )
