"""Separate allocation high-water probe. Prevent instrumentation in retained timing loops."""

import ctypes as ct
import inspect, json, sys
from pathlib import Path
import tensorrt as trt
from engine import Runner, check
import engine, gpu
from run import performance, load, masks
import numpy as np

lib = ct.CDLL("libcudart.so.12")


class Tracker(trt.IGpuAllocator):
    def __init__(self):
        trt.IGpuAllocator.__init__(self)
        self.sizes = {}
        self.high = 0
        self.calls = 0
        self.live = 0

    def allocate(self, size, alignment, flags):
        if size == 0:
            return 0
        ptr = ct.c_void_p()
        check(lib.cudaMalloc(ct.byref(ptr), ct.c_size_t(size)))
        if alignment:
            assert ptr.value % alignment == 0
        self.sizes[ptr.value] = size
        self.live += size
        self.calls += 1
        self.high = max(self.high, self.live)
        return ptr.value

    def deallocate(self, memory):
        if memory:
            self.live -= self.sizes.pop(memory)
            check(lib.cudaFree(ct.c_void_p(memory)))
        return True

    def allocate_async(self, size, alignment, flags, stream):
        return self.allocate(size, alignment, flags)

    def deallocate_async(self, memory, stream):
        check(lib.cudaStreamSynchronize(ct.c_void_p(stream)))
        return self.deallocate(memory)


tracker = Tracker()
scope = dict(vars(engine), tracker=tracker)
body = inspect.getsource(Runner).replace(
    "        self.engine =",
    "        self.runtime.gpu_allocator=tracker\n        self.engine =",
)
exec(body, scope)
gpu.Runner = scope["Runner"]
m = sys.argv[1]
pairs = performance()
g = gpu.GPU(m == "fused") if m in ("cuda", "fused") else gpu.Runner("fp16")
runner = getattr(g, "trt", g)
io = sum(z.nbytes for z in runner.host.values()) if runner else 0
pool = getattr(g, "bytes", 0)
start = tracker.high
tracker.high = tracker.live
n = 0
for pair in pairs:
    samples = load(pair)
    if m in ("cuda", "fused"):
        out = [g.predict(s, m == "fused", 1, True) for s in samples]
    else:
        out = masks(samples, g, m)
    n += sum(int(x.sum()) for x in out)
if runner:
    assert tracker.calls > 0 and tracker.live > 0
# All persistent pool and I/O buffers exist for every inference.
measured = max(start, tracker.live)
result = dict(
    method=m,
    init_high=start,
    allocation_calls=tracker.calls,
    peak_trt_bytes=tracker.high,
    live_trt_bytes=tracker.live,
    pool_bytes=pool,
    io_bytes=io,
    positive=n,
    pairs=len(pairs),
    scope="Explicit device buffers and TensorRT allocator. Excludes driver, context overhead and external libraries.",
)
print(json.dumps(result), flush=True)
(gpu.base / ("mem-" + m + ".json")).write_text(json.dumps(result))
del runner, g
