"""Check the promoted CUDA interfaces without touching hardware."""
from pathlib import Path

from geometric.cuda import runtime
from hybrid.cuda.runtime import CudaHybrid

ROOT = Path(__file__).resolve().parents[1]


def test_native_kernel_is_identical_to_measured_snapshot():
    assert (ROOT / "geometric/cuda/voxel.cu").read_bytes() == (
        ROOT / "experiments/rtx5090/matched_study/cuda_study/voxel.cu"
    ).read_bytes()


def test_cuda_geometry_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(runtime.GPU, "__init__", lambda self, **kw: calls.append(kw))
    monkeypatch.setattr(runtime.GPU, "predict", lambda self, sample, **kw: (sample, kw))
    geo = runtime.CudaGeometry(Path("/custom/library"))
    assert calls == [{"cnn": False, "library_dir": Path("/custom/library")}]
    assert geo.predict("scan", mode=2) == ("scan", {"hybrid": False, "mode": 2, "profile": None})


def test_cuda_hybrid_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(runtime.GPU, "__init__", lambda self, **kw: calls.append(kw))
    monkeypatch.setattr(runtime.GPU, "predict", lambda self, sample, **kw: (sample, kw))
    hybrid = CudaHybrid(Path("/custom/library"), Path("/custom/engine"))
    assert calls == [{"cnn": True, "library_dir": Path("/custom/library"),
                      "engine_dir": Path("/custom/engine")}]
    assert hybrid.predict("scan") == ("scan", {"hybrid": True, "mode": 1, "parallel": True, "profile": None})
