"""TensorRT 10.x / JetPack 6 deployment, without a PyTorch dependency.

One runner is synchronous, reuses pinned/device buffers, and is not thread-safe.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .config import ModelConfig


def _trt():
    import tensorrt as trt
    if int(trt.__version__.split('.')[0]) != 10:
        raise RuntimeError('This runtime targets JetPack 6 / TensorRT 10.x; use its matched packages')
    return trt


class TensorRTRunner:
    def __init__(self, path, *, allow_unvalidated=False):
        trt = _trt()
        import pycuda.driver as cuda
        self.cuda = cuda
        self.context = None
        self.buffers = []
        self.closed = False
        path = Path(path)
        self.metadata = json.loads(Path(str(path) + '.json').read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.metadata['engine_sha256']:
            raise ValueError('Engine checksum differs from metadata')
        if not allow_unvalidated and self.metadata.get('probe_passed') is not True:
            raise ValueError('Engine has not passed its numerical probe; rebuild and validate it')
        self.config = ModelConfig.from_dict(self.metadata['config'])
        cuda.init()
        self.context = cuda.Device(0).retain_primary_context()
        self.context.push()
        try:
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
            if self.engine is None:
                raise RuntimeError('Cannot deserialize engine; rebuild on this Jetson')
            self.execution = self.engine.create_execution_context()
            self.stream = cuda.Stream()
            expected = {'features': (1, 4, self.config.height, self.config.width),
                        'logits': (1, 1, self.config.height, self.config.width)}
            if self.engine.num_io_tensors != 2:
                raise ValueError('Expected one input and one output')
            self.host, self.device = {}, {}
            for name, shape in expected.items():
                if tuple(self.engine.get_tensor_shape(name)) != shape or self.engine.get_tensor_dtype(name) != trt.float32:
                    raise ValueError(f'Unexpected engine contract for {name}')
                mode = trt.TensorIOMode.INPUT if name == 'features' else trt.TensorIOMode.OUTPUT
                if self.engine.get_tensor_mode(name) != mode:
                    raise ValueError('Unexpected tensor direction')
                self.host[name] = cuda.pagelocked_empty(shape, np.float32)
                self.device[name] = cuda.mem_alloc(self.host[name].nbytes)
                self.buffers.append(self.device[name])
                if not self.execution.set_tensor_address(name, int(self.device[name])):
                    raise RuntimeError('Failed to bind TensorRT tensor')
        except Exception:
            self.close()
            raise

    @property
    def input_buffer(self):
        return self.host['features'][0]

    def infer(self, features=None):
        if self.closed:
            raise RuntimeError('Runner is closed')
        if features is not None:
            if features.shape != self.host['features'].shape or features.dtype != np.float32:
                raise ValueError('Expected float32 batch-one features')
            np.copyto(self.host['features'], features)
        self.cuda.memcpy_htod_async(self.device['features'], self.host['features'], self.stream)
        if not self.execution.execute_async_v3(stream_handle=self.stream.handle):
            raise RuntimeError('TensorRT execution failed')
        self.cuda.memcpy_dtoh_async(self.host['logits'], self.device['logits'], self.stream)
        self.stream.synchronize()
        # Borrowed buffer: caller must consume/copy before next inference.
        return self.host['logits']

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.context is not None:
            if hasattr(self, 'stream'):
                self.stream.synchronize()
            self.execution = self.engine = self.runtime = None
            for allocation in self.buffers:
                allocation.free()
            self.buffers.clear()
            if hasattr(self, 'host'):
                self.host.clear()
            self.context.pop()
            self.context.detach()
            self.context = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def main():
    p = argparse.ArgumentParser(description='Build and validate on the target Jetson, not the 5090')
    p.add_argument('--onnx', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--precision', choices=['fp16', 'fp32'], default='fp16')
    p.add_argument('--workspace-mb', type=int, default=512)
    args = p.parse_args()
    if args.workspace_mb < 1:
        p.error('workspace-mb must be positive')
    trt = _trt()
    onnx = Path(args.onnx)
    metadata = json.loads(Path(str(onnx) + '.json').read_text())
    if hashlib.sha256(onnx.read_bytes()).hexdigest() != metadata['onnx_sha256']:
        raise ValueError('ONNX checksum mismatch')
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx.read_bytes()):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mb * 1024**2)
    config.clear_flag(trt.BuilderFlag.TF32)
    if args.precision == 'fp16':
        if not builder.platform_has_fast_fp16:
            raise RuntimeError('Target does not support fast FP16')
        config.set_flag(trt.BuilderFlag.FP16)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError('TensorRT build failed')
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(engine))
    metadata.update(engine_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    tensorrt=trt.__version__, precision=args.precision, workspace_mb=args.workspace_mb)
    Path(str(path) + '.json').write_text(json.dumps(metadata, indent=2) + '\n')
    with np.load(str(onnx) + '.validation.npz', allow_pickle=False) as probe:
        with TensorRTRunner(path, allow_unvalidated=True) as runner:
            actual = runner.infer(probe['features'])
            np.testing.assert_allclose(actual, probe['logits'], rtol=0.03, atol=0.003)
            metadata['probe_max_abs_error'] = float(np.max(np.abs(actual-probe['logits'])))
    metadata['probe_passed'] = True
    Path(str(path) + '.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
