"""GPU-resident hybrid inference using the shared native voxel pipeline."""
from pathlib import Path
from geometric.cuda.runtime import GPU


class CudaHybrid(GPU):
    """CUDA geometry and TensorRT FP16 logits in a shared pipeline."""
    def __init__(self, library_dir=Path(".cache/voxel"), engine_dir=Path(".cache/standard")):
        super().__init__(cnn=True, library_dir=library_dir, engine_dir=engine_dir)

    def predict(self, sample, mode=1, parallel=True, profile=None):
        return super().predict(sample, hybrid=True, mode=mode, parallel=parallel, profile=profile)
