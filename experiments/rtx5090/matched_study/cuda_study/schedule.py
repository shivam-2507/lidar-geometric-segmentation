import json, sys, subprocess as sp, os, time
from pathlib import Path
from engine import sha

root = Path(".cache/voxel")
jet = os.uname().machine == "aarch64"


def command(*args):
    return sp.check_output(args, text=True).strip()


def control():
    if jet:
        mode = command("nvpmodel", "-q")
        assert "25W" in mode, mode
        return mode
    return command("nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader")


def verify():
    records = [json.loads(s) for s in (root / "primary.jsonl").read_text().splitlines()]
    assert len(records) == 1344 and sum(r["eligible"] for r in records) == 103467432
    errors = {k: max(r["errors"][k][3] for r in records) for k in records[0]["errors"]}
    print("Primary maxima", errors, flush=True)
    for k, v in errors.items():
        assert v <= dict(
            plane=1e-10,
            center=1e-10,
            cov=1e-10,
            eigen=1e-10,
            normal=1e-5,
            height=1e-4,
            evidence=1e-5,
            logit=1e-5,
        ).get(k, 0), (k, v)
    assert command("sha256sum", "--check", str(root / "frozen.sha"))


def checkrun(path):
    r = json.loads(path.read_text())
    rows = [
        json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()
    ]
    assert rows[0]["t"] < r["idle"] and rows[-1]["t"] >= r["stop"]
    a = [s for s in rows if r["start"] <= s["t"] <= r["stop"]]
    why = []
    if any(set(s.get("compute_pids", [])) - {r["pid"]} for s in a):
        why.append("foreign compute")
    if any(s.get("throttle", 0) & (8 | 32 | 64 | 128) for s in a):
        why.append("thermal or hardware slowdown")
    if max(s["temp"] for s in a) >= 85:
        why.append("temperature")
    if len(set(s.get("power_limit", 0) for s in a)) != 1:
        why.append("power limit")

    def ticks(s):
        return sum(map(int, s["proc_ticks"]))

    def busy(s):
        v = list(map(int, s["cpu"].split()[1:9]))
        return sum(v) - v[3] - v[4]

    b, c = a[0], a[-1]
    other = (
        (busy(c) - busy(b) - ticks(c) + ticks(b))
        / b["tick_hz"]
        / ((c["t"] - b["t"]) * 1e-9)
    )
    if other > 0.5:
        why.append("other CPU above half a core")
    print(path.stem, "other cores", round(other, 3), "flags", why, flush=True)
    return why


if __name__ == "__main__":
    verify()
    methods = ["cnn", "cuda", "hybrid", "geometry", "fused"]
    start = control()
    for rep in range(5):
        order = methods[rep:] + methods[:rep]
        for method in order:
            path = root / "runs" / f"{method}-{rep}.json"
            for attempt in range(3):
                if not path.exists():
                    if not jet:
                        while command(
                            "nvidia-smi",
                            "--query-compute-apps=pid",
                            "--format=csv,noheader",
                        ):
                            time.sleep(20)
                    assert control() == start
                    print(time.ctime(), method, rep, attempt, flush=True)
                    sp.run(
                        [
                            sys.executable,
                            str(root / "cuda_study/bench.py"),
                            method,
                            str(rep),
                        ],
                        check=True,
                    )
                reasons = checkrun(path)
                if control() != start:
                    reasons.append("mode change")
                if not reasons:
                    break
                dst = root / "excluded" / str(time.time_ns())
                dst.mkdir(parents=True)
                for f in [path, path.with_suffix(".jsonl")]:
                    f.rename(dst / f.name)
                (dst / "why.txt").write_text(str(reasons))
                time.sleep(30)
            else:
                raise RuntimeError("repeated contamination")
    for m in methods:
        print("profile", m, flush=True)
        sp.run(
            [sys.executable, str(root / "cuda_study/bench.py"), m, "profile"],
            check=True,
        )
    print("DONE", flush=True)
