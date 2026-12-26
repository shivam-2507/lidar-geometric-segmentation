"""One fresh process per run. Host intervals include synchronization."""

from collections import defaultdict
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
from engine import base, cfg, sha
from gpu import GPU, base as exp
from score import rows, runtime
from src.hybrid.predict import load_inputs
from src.hybrid.fusion import fused_logits
from src.hybrid.geometry import geometry_features
from src.ml.preprocessing import prepare_input

clock = time.perf_counter_ns


def performance():
    records = rows("primary")
    pairs = list(zip(records[::2], records[1::2]))
    chosen = []
    for i in range(0, len(pairs), 32):
        for j in np.linspace(0, 31, cfg["performance_per_scene"], dtype=int):
            chosen.append(pairs[i + j])
    for pair in chosen:
        for row in pair:
            assert sha(row["file"]) == row["sha256"]
    return chosen


def masks(samples, runner, method, profile=None):
    if method in ("cuda", "fused"):
        return [
            runner.predict(sample, method == "fused", 1, True, profile)
            for sample in samples
        ]
    outputs = []
    for ret, s in enumerate(samples, 1):
        start = clock()

        def mark(name):
            nonlocal start
            if profile is not None:
                now = clock()
                profile[name] += (now - start) / 1e6
                start = now

        if method != "geometry":
            prepare_input(s, runner.config, out=runner.input_buffer)
            mark("prepare")
            if profile is None:
                dense = runner.infer()
            else:
                events = {}
                if method == "torch":
                    import torch

                    with torch.inference_mode():
                        stamps = [
                            torch.cuda.Event(enable_timing=True) for _ in range(4)
                        ]
                        stamps[0].record()
                        x = torch.from_numpy(runner.input_buffer[None]).to("cuda")
                        stamps[1].record()
                        y = runner.model(x)
                        stamps[2].record()
                        dense = y.cpu().numpy()
                        stamps[3].record()
                        stamps[3].synchronize()
                        for i, k in enumerate(("h2d", "gpu", "d2h")):
                            events[k] = stamps[i].elapsed_time(stamps[i + 1])
                else:
                    dense = runner.infer(events)
                for k, v in events.items():
                    profile[k] += v
                profile[f"gpu_r{ret}"] = events["gpu"]
            mark("inference_host")
            r, c = s["pixel_indices"].T
            logits = dense[0, 0, r, c]
            if not np.isfinite(logits).all():
                raise ValueError("Invalid logits")
            mark("output")
        if method in ("geometry", "hybrid"):
            geo = geometry_features(s["points"], **cfg["geometry"])
            mark("geometry")
            if method == "hybrid":
                logits = fused_logits(logits, geo, method="rule", weight=cfg["weight"])
                mark("fusion")
        outputs.append(
            geo["ground_flag"]
            if method == "geometry"
            else logits >= cfg["logit_cutoff"]
        )
        mark("output")
    return outputs


def load(pair):
    return [load_inputs(r["file"]) for r in pair]


def profile_stages(pairs, runner, method):
    # Profile the repository source verbatim with timers inserted at stage boundaries.
    import inspect
    import src.hybrid.geometry as module

    global geometry_features
    original = geometry_features
    times = defaultdict(float)

    def stamp(name):
        nonlocal last
        now = clock()
        times[name] += (now - last) / 1e6
        last = now

    scope = dict(vars(module), stamp=stamp)
    fit = inspect.getsource(module._fit_planes)
    fit = (
        fit.replace(
            "    groups, count, _ =", "    stamp('voxel')\n    groups, count, _ ="
        )
        .replace("    center =", "    stamp('ransac')\n    center =")
        .replace("    return valid,", "    stamp('pca')\n    return valid,")
    )
    body = (
        inspect.getsource(original)
        .replace("    region_size =", "    stamp('voxel')\n    region_size =")
        .replace("    anchor =", "    stamp('region')\n    anchor =")
        .replace("    distance =", "    stamp('neighbours')\n    distance =")
    )
    exec(fit + "\n" + body, scope)
    geometry_features = scope["geometry_features"]
    records = []
    for pair in pairs:
        times.clear()
        start = clock()
        samples = load(pair)
        record = defaultdict(float)
        record["archive"] = (clock() - start) / 1e6
        last = clock()

        # Start the voxel timer after the CNN, separately for each return.
        def measured(*args, **kwargs):
            nonlocal last
            last = clock()
            return scope["geometry_features"](*args, **kwargs)

        geometry_features = measured
        masks(samples, runner, method, record)
        record.update(times)
        records.append(dict(record))
    geometry_features = original
    return records


def main(method, rep, external=False):
    folder = exp / "runs"
    folder.mkdir(exist_ok=True)
    dest = folder / f"{method}-{rep}.json"
    if dest.exists():
        return
    pairs = performance()
    runner = (
        GPU(method == "fused")
        if method in ("fused", "cuda")
        else (
            None
            if method == "geometry"
            else runtime(method if method in ("torch", "fp32") else "fp16")
        )
    )
    if rep == "profile":
        for pair in pairs[:5]:
            masks(load(pair), runner, method)
        if method in ("cuda", "fused"):
            records = []
            for pair in pairs:
                t = clock()
                samples = load(pair)
                d = defaultdict(float)
                d["archive"] = (clock() - t) / 1e6
                t = clock()
                masks(samples, runner, method, d)
                d["host_pipeline"] = (clock() - t) / 1e6
                records.append(dict(d))
        else:
            records = profile_stages(pairs, runner, method)
        dest.write_text(json.dumps(records))
        return
    log = dest.with_suffix(".jsonl")
    sampler = (
        None
        if external
        else subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("monitor.py")), str(log)]
        )
    )
    try:
        time.sleep(2)
        assert log.stat().st_size > 0 if external else sampler.poll() is None
        idle = clock()
        time.sleep(10)
        warm = clock()
        for pair in pairs:
            masks(load(pair), runner, method)
        assert len(pairs) >= cfg["warmup"]
        trace = []
        start = clock()
        while clock() - start < cfg["minimum_seconds"] * 1e9:
            for i, pair in enumerate(pairs):
                before = clock()
                samples = load(pair)
                ready = clock()
                result = masks(samples, runner, method)
                end = clock()
                trace.append([i, before, ready, end])
        stop = clock()
        time.sleep(0.5)
        assert log.stat().st_size > 0 if external else sampler.poll() is None
    finally:
        if sampler is not None:
            sampler.terminate()
            sampler.wait()
    eligible = [
        sum(sum(r["point_target_counts"][str(k)] for k in (0, 1)) for r in p)
        for p in pairs
    ]
    record = dict(
        workspace_bytes=getattr(runner, "bytes", 0),
        engine_context_bytes=getattr(
            getattr(getattr(runner, "trt", runner), "engine", None),
            "device_memory_size",
            0,
        ),
        idle=idle,
        warm=warm,
        start=start,
        stop=stop,
        trace=trace,
        eligible=eligible,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        method=method,
        rep=rep,
        manifest=sha(base / "data/frozen.json"),
        pid=__import__("os").getpid(),
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(dest)
    print(method, rep, len(trace), (stop - start) / 1e9, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
