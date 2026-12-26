import inspect, hashlib
from gpu import *
import src.hybrid.geometry as geom
from src.hybrid.fusion import rule_evidence
from src.hybrid.predict import point_logits
from src.ml.targets import build_road_targets
from engine import cfg, sha

# Trace the frozen functions without modifying the source checkout.
scope = dict(vars(geom))
fit = inspect.getsource(geom._fit_planes).replace(
    "    return valid,",
    "    observe(ordered,valid,n,best,normals,covariance)\n    return valid,",
)
body = (
    inspect.getsource(geom.geometry_features)
    .replace("    fit_valid =", "    allocate(n_cells)\n    fit_valid =")
    .replace(
        "            point_ids =",
        "            global ordered\n            ordered=chosen\n            point_ids =",
    )
    .replace(
        "    return {",
        "    collect(keys,order,counts,center,normal,eigenvalues,inlier_count,ground,region_size)\n    return {",
    )
)


def allocate(n):
    global ref
    ref = np.zeros(n, cell)
    ref["best"] = -1


def observe(ids, valid, n, best, normals, covariance):
    ref["plane"][ids] = normals[np.arange(len(ids)), best]
    ref["best"][ids] = best
    ref["cov"][ids] = covariance[:, np.triu_indices(3)[0], np.triu_indices(3)[1]]


def collect(keys, order, counts, center, normal, eig, num, ground, region):
    global seq
    seq = order
    for k, v in zip(
        "key n center normal eigen count ground region".split(),
        [
            (keys + 512) @ np.array([1048576, 1024, 1]),
            counts,
            center,
            normal,
            eig,
            num,
            ground,
            region,
        ],
    ):
        ref[k] = v
    ids = np.where(ground)[0]
    kk = ref["key"][ids]
    # Compare every undirected ground edge once, with the smaller key first.
    offsets = np.array(
        [
            (t // 25 - 2) * 1048576 + (t // 5 % 5 - 2) * 1024 + t % 5 - 2
            for t in range(62)
        ]
    )
    cand = kk[:, None] + offsets
    if len(kk):
        matches = kk[np.minimum(np.searchsorted(kk, cand), len(kk) - 1)] == cand
        ref["edges"][ids] = matches.astype(np.uint64) @ (
            np.uint64(1) << np.arange(62, dtype=np.uint64)
        )


scope.update(allocate=allocate, observe=observe, collect=collect)
exec(fit + "\n" + body, scope)


def metrics(z):
    a = np.abs(z).ravel()
    return [
        int(a.size),
        int(np.count_nonzero(a)),
        float(a.sum()),
        float(a.max(initial=0)),
    ]


def cm(target, pred, used):
    return np.bincount(2 * target[used].astype(int) + pred[used], minlength=4).tolist()


def one(g, row, old, modes):
    file = row["file"]
    assert sha(file) == row["sha256"]
    s = load_inputs(file)
    with np.load(file) as f:
        labels = f["semantic_labels"]
    target, used = build_road_targets(labels)
    digest = hashlib.sha256(labels.tobytes()).hexdigest()
    z = point_logits(g.trt, s).copy()
    geo = scope["geometry_features"](s["points"], **cfg["geometry"])
    val = rule_evidence(geo)
    mask = geo["ground_flag"]
    hy = z + 4 * val
    for rec, pred in zip(old, [z >= 0, mask, hy >= 0]):
        assert (rec["scene"], rec["time"], rec["ret"], rec["labels"]) == (
            row["segment"],
            row["timestamp"],
            row["return_index"],
            digest,
        )
        assert rec["counts"] == cm(target, pred, used), (
            rec["counts"],
            cm(target, pred, used),
        )
    samples = []
    for mode, parallel in modes:
        out = g.predict(s, True, mode, parallel)
        idx, order, c, e, height, logit, net = g.debug(len(z))
        assert len(c) == len(ref)
        valid = (ref["count"] >= 3) & (c["count"] >= 3)
        errs = {
            k: metrics(c[k].astype("i8") - ref[k].astype("i8"))
            for k in ["key", "n", "count", "best", "edges", "ground"]
        }
        errs["order"] = metrics(order - seq)
        for k in ("center", "eigen", "plane", "cov", "normal"):
            a, b = c[k][valid], ref[k][valid]
            if k == "normal":
                a = np.where((a * b).sum(1)[:, None] < 0, -a, a)
            errs[k] = metrics(a - b)
        roots = np.arange(len(c))
        for _ in range(32):
            nxt = c["parent"][roots] if _ == 0 else roots[roots]
            if np.array_equal(roots, nxt):
                break
            roots = nxt
        errs["region"] = metrics(c["region"][roots] - ref["region"])
        pred = np.empty(len(z), bool)
        pred[order] = c["ground"][idx - 1]
        errs["geometry"] = metrics(pred != mask)
        errs["hybrid"] = metrics(out != (hy >= 0))
        errs["cnn"] = metrics((net >= 0) != (z >= 0))
        errs["neural_logit"] = metrics(net - z)
        errs["evidence"] = metrics(e - val)
        errs["logit"] = metrics(logit - hy)
        errs["height_valid"] = metrics(np.isfinite(height) != geo["height_valid"])
        errs["height"] = metrics(np.nan_to_num(height - geo["height_residual_m"]))
        samples.append(
            dict(
                mode=mode,
                parallel=parallel,
                scene=row["segment"],
                timestamp=row["timestamp"],
                ret=row["return_index"],
                labels=digest,
                eligible=int(used.sum()),
                errors=errs,
                geometry=cm(target, pred, used),
                hybrid=cm(target, out, used),
                cnn=cm(target, z >= 0, used),
                cpu_geometry=cm(target, mask, used),
                cpu_hybrid=cm(target, hy >= 0, used),
            )
        )
    return samples


if __name__ == "__main__":
    group = sys.argv[1]
    g = GPU()
    data = rows(group)
    if "graph" in sys.argv:
        g.capture()
        sys.argv.remove("graph")
    old = json.loads(
        (Path(".cache/standard") / (group + "-fp16/scores.json")).read_text()
    )
    modes = [(int(s[0]), bool(int(s[1]))) for s in sys.argv[3:]]
    with open(base / (sys.argv[2] + ".jsonl"), "w") as f:
        for i, row in enumerate(data):
            for r in one(g, row, old[3 * i : 3 * i + 3], modes):
                f.write(json.dumps(r) + "\n")
                if i < 2:
                    print(i, r["mode"], r["errors"], flush=True)
            f.flush()
            if i % 32 == 31:
                print(i + 1, flush=True)
