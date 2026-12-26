import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from src.ml.config import ModelConfig

base = Path(".cache/standard")
graph = Path(".cache/codex-road-b32/road.onnx")
cfg = json.loads(Path(__file__).with_name("settings.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(mode):
    import tensorrt as trt

    assert sha(graph) == cfg["graph"]
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(graph.read_bytes()):
        raise ValueError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, cfg["workspace_mib"] * 2**20
    )
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if mode == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("Engine build failed")
    path = base / (mode + ".engine")
    path.write_bytes(bytes(plan))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(bytes(plan))
    inspect = engine.create_engine_inspector()
    details = inspect.get_engine_information(trt.LayerInformationFormat.JSON)
    (base / (mode + ".layers.json")).write_text(details)
    meta = dict(version=trt.__version__, sha=sha(path), graph=sha(graph), mode=mode)
    (base / (mode + ".meta.json")).write_text(json.dumps(meta))
    print(meta, flush=True)


def check(status):
    if status:
        raise RuntimeError(f"CUDA status {status}")


class Runner:
    def __init__(self, mode):
        import tensorrt as trt

        self.config = ModelConfig(64, 2650)
        path = base / (mode + ".engine")
        assert (
            sha(path) == json.loads((base / (mode + ".meta.json")).read_text())["sha"]
        )
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        self.context = self.engine.create_execution_context()
        self.lib = ct.CDLL("libcudart.so.12")
        self.stream = ct.c_void_p()
        check(self.lib.cudaStreamCreate(ct.byref(self.stream)))
        self.host = {}
        self.device = {}
        self.events = [ct.c_void_p() for _ in range(4)]
        for event in self.events:
            check(self.lib.cudaEventCreate(ct.byref(event)))
        for name, shape in [
            ("features", (1, 4, 64, 2650)),
            ("logits", (1, 1, 64, 2650)),
        ]:
            assert tuple(self.engine.get_tensor_shape(name)) == shape
            assert self.engine.get_tensor_dtype(name) == trt.float32
            ptr = ct.c_void_p()
            n = int(np.prod(shape))
            check(self.lib.cudaMallocHost(ct.byref(ptr), n * 4))
            self.host[name] = np.ctypeslib.as_array(
                (ct.c_float * n).from_address(ptr.value)
            ).reshape(shape)
            dev = ct.c_void_p()
            check(self.lib.cudaMalloc(ct.byref(dev), n * 4))
            self.device[name] = dev
            assert self.context.set_tensor_address(name, dev.value)
        self.input_buffer = self.host["features"][0]

    def infer(self, profile=None):
        lib = self.lib

        def mark(index):
            if profile is not None:
                check(lib.cudaEventRecord(self.events[index], self.stream))

        x, y = self.host.values()
        mark(0)
        check(
            lib.cudaMemcpyAsync(
                self.device["features"],
                ct.c_void_p(x.ctypes.data),
                x.nbytes,
                1,
                self.stream,
            )
        )
        mark(1)
        if not self.context.execute_async_v3(stream_handle=self.stream.value):
            raise RuntimeError("TensorRT execution failed")
        mark(2)
        check(
            lib.cudaMemcpyAsync(
                ct.c_void_p(y.ctypes.data),
                self.device["logits"],
                y.nbytes,
                2,
                self.stream,
            )
        )
        mark(3)
        check(lib.cudaStreamSynchronize(self.stream))
        if profile is not None:
            for i, key in enumerate(["h2d", "gpu", "d2h"]):
                elapsed = ct.c_float()
                check(
                    lib.cudaEventElapsedTime(
                        ct.byref(elapsed), self.events[i], self.events[i + 1]
                    )
                )
                profile[key] = elapsed.value
        return y


if __name__ == "__main__":
    import sys

    for mode in sys.argv[1:]:
        build(mode)
