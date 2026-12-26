"""Shared CUDA voxel pipeline; optional TensorRT fusion uses the same kernel."""
import ctypes as C
import time
import numpy as np
from pathlib import Path
from learned.cuda_runtime import Runner, check

base = Path(".cache/voxel")
N = 64 * 2650
ptr = C.c_void_p


def addr(x):
    return ptr(x.ctypes.data)


cell = np.dtype(
    [(k, "f8", 3) for k in ["center", "normal", "eigen", "plane"]]
    + [("cov", "f8", 6), ("conf", "f8"), ("angle", "f8"), ("edges", "u8")]
    + [(k, "i4") for k in "key start n count best ground region parent".split()],
    align=True,
)


class GPU:
    def __init__(self, cnn=True, library_dir=base, engine_dir=Path(".cache/standard")):
        self.trt = Runner("fp16", engine_dir) if cnn else None
        self.lib = C.CDLL("libcudart.so.12", mode=C.RTLD_GLOBAL)
        self.v = C.CDLL(str(Path(library_dir) / "libvoxel.so"))
        self.q = ptr()
        check(self.lib.cudaStreamCreateWithFlags(C.byref(self.q), 1))
        self.st = ptr()
        raw = np.random.default_rng(42).integers(2**32, size=N * 15, dtype="uint32")
        check(self.v.init(C.byref(self.st), addr(raw)))
        buf = ptr()
        check(self.lib.cudaMallocHost(C.byref(buf), N * 21 + 4))
        self.host = buf
        self.x = np.ctypeslib.as_array(
            (C.c_float * (3 * N)).from_address(buf.value)
        ).reshape(-1, 3)
        self.z = np.ctypeslib.as_array(
            (C.c_int * (2 * N)).from_address(buf.value + 12 * N)
        ).reshape(-1, 2)
        self.y = np.ctypeslib.as_array(
            (C.c_ubyte * (N + 4)).from_address(buf.value + 20 * N)
        )
        self.stats = np.zeros(12, "f4")
        self.bytes = self.v.bytes()
        self.graph = None

    def capture(self):
        r = self.trt
        r.infer()
        graph = ptr()
        exe = ptr()
        check(self.lib.cudaStreamBeginCapture(r.stream, 0))
        assert r.context.execute_async_v3(stream_handle=r.stream.value)
        check(self.lib.cudaStreamEndCapture(r.stream, C.byref(graph)))
        check(
            self.lib.cudaGraphInstantiateWithFlags(
                C.byref(exe), graph, C.c_ulonglong(0)
            )
        )
        self.graph = exe

    def predict(self, s, hybrid=True, mode=0, parallel=False, profile=None):
        n = len(s["points"])
        assert 0 < n <= N and s["points"].dtype == np.float32
        t = time.perf_counter_ns()
        self.x[:n] = s["points"]
        if hybrid:
            self.z[:n] = s["pixel_indices"]
        st, q, v, r = self.st, self.q, self.v, self.trt
        F, Y = r.device.values() if hybrid else (None, None)
        a = int(profile is not None)
        if a:
            profile["staging"] += (time.perf_counter_ns() - t) * 1e-6
        check(v.upload(st, q, n, addr(self.x), addr(self.z), F, a))

        def cnn(stream):
            if a:
                check(v.linkq(st, stream, 12, 1))
            if self.graph:
                check(self.lib.cudaGraphLaunch(self.graph, stream))
            else:
                assert r.context.execute_async_v3(stream_handle=stream.value)
            if a:
                check(v.linkq(st, stream, 13, 1))

        if hybrid and parallel:
            check(v.linkq(st, r.stream, 2, 0))
            cnn(r.stream)
            check(v.linkq(st, r.stream, 14, 1))
        check(v.geometry(st, q, n, mode, a))
        if hybrid and parallel:
            check(v.linkq(st, q, 14, 0))
        elif hybrid:
            cnn(q)
        elif a:
            check(v.linkq(st, q, 12, 1))
            check(v.linkq(st, q, 13, 1))
        check(v.finish(st, q, n, Y, addr(self.y), a))
        check(self.lib.cudaStreamSynchronize(q))
        assert self.y[N] == 0, self.y[N]
        if a:
            check(v.timings(st, addr(self.stats)))
            for k, x in zip(
                "h2d preprocess voxel ransac pca neighbours region evidence neural_wait fusion d2h cnn".split(),
                self.stats,
            ):
                profile[k] += float(x)
            profile["gpu"] += float(self.stats[1:10].sum())
        return self.y[:n].copy()

    def debug(self, n):
        m = C.c_int()
        out = [np.empty(n, d) for d in ["i4", "i4", cell, "f4", "f4", "f4", "f4"]]
        check(self.v.debug(self.st, n, *map(addr, out), C.byref(m)))
        out[2] = out[2][: m.value]
        return out



class CudaGeometry(GPU):
    """Geometry-only inference using CUDA kernels, without a TensorRT engine."""
    def __init__(self, library_dir=base):
        super().__init__(cnn=False, library_dir=library_dir)

    def predict(self, sample, mode=1, profile=None):
        return super().predict(sample, hybrid=False, mode=mode, profile=profile)
