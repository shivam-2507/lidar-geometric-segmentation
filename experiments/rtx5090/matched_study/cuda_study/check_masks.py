"""Independent standalone path against prior per-point predictions after timed runs."""

from gpu import *
from engine import sha

g = GPU(False)
with open(base / "standalone.jsonl", "w") as f:
    for i, r in enumerate(rows("primary")):
        assert sha(r["file"]) == r["sha256"]
        s = load_inputs(r["file"])
        x = g.predict(s, False, 1)
        with np.load(Path(".cache/standard/primary-fp16") / f"{i}.npz") as a:
            ref = a["geometry"]
        assert x.shape == ref.shape
        d = int((x != ref).sum())
        f.write(json.dumps(dict(index=i, n=len(x), changes=d)) + "\n")
        assert not d
print("Standalone GPU ground decisions matched all 1344 archived reference masks.")
