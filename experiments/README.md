# Experiments and reproducibility

- [Standard hardware study](standard/README.md): CPU geometry and TensorRT FP16 baseline.
- [CUDA study](cuda_study/README.md): matched CPU/CUDA geometry, learned and hybrid comparisons.
- [Final CUDA results](cuda_study/results/report.html), [CSV](cuda_study/results/tables/primary.csv), [raw records](cuda_study/results/records.tar.gz), [verification](cuda_study/results/verification.txt).
- [Previous research](docs/README.md) and [immutable configuration records](configs/).

The two benchmark directories, historical scripts, JSON records and raw archives are retained as experiment snapshots. Their original README commands, paths and source digests describe the exact as-run checkout, not the refactored working tree. For a bit-for-bit historical replay, use the pinned pre-reorganization commit in a separate worktree:

```bash
git worktree add --detach ../lidar-as-run b24218c5e282a489ba633ec04e97e8c06109a30e
cd ../lidar-as-run
# Follow benchmarks/standard/README.md or benchmarks/cuda_study/README.md.
```

Restore the existing authorized inputs and compatible environment as documented. Do not regenerate or edit historical hashes to make a new source layout pass an old freeze; new runs need new evidence. The refactored reusable CUDA source is under `geometric/cuda/`, `learned/cuda_runtime.py` and `hybrid/cuda/`.
