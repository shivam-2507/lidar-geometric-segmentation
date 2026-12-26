# Hardware experiments

| Platform | Environment | Results |
|---|---|---|
| [RTX 5090](rtx5090/README.md) | [requirements](rtx5090/requirements.txt) | [result tables](rtx5090/results/) |
| [Jetson Orin Nano 8 GB](jetson/README.md) | [requirements](jetson/requirements.txt) | [result tables](jetson/results/) |

Both platforms used the same frozen model, scenes and replay protocol. The [matched study](rtx5090/matched_study/cuda_study/README.md) and [baseline](rtx5090/matched_study/standard/README.md) are maintained once under the RTX folder, including the original combined [report](rtx5090/matched_study/cuda_study/results/report.html), [raw records](rtx5090/matched_study/cuda_study/results/records.tar.gz), and [verification](rtx5090/matched_study/cuda_study/results/verification.txt). Per-platform CSVs are filtered views, not new measurements. Training [configs](rtx5090/configs/) and [historical notes](rtx5090/history/docs/README.md) also reside under the workstation folder and are shared where necessary.

## Exact historical replay

The archived commands and source digests describe the original as-run checkout. Use the pinned commit in a separate worktree instead of editing historical hashes:

```bash
git worktree add --detach ../lidar-as-run b24218c5e282a489ba633ec04e97e8c06109a30e
cd ../lidar-as-run
# Follow benchmarks/standard/README.md and benchmarks/cuda_study/README.md.
```

Restore existing authorized artifacts and compatible hardware environments. Do not start training or download data to replay existing measurements.
