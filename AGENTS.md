# Repository guidance

- Preserve existing user edits; do not force-push or discard unrelated changes. Keep notebook and Colab tooling removed unless explicitly requested. Do not delete the original Drive notebook or uncommitted notebook in another worktree.
- The user runs full neural-network training jobs. Do not launch training, sweeps, background retraining or new dataset downloads without explicit authorization.
- Keep semantic label mappings fixed. Waymo road/non-road is not a ground or traversability policy. Use calibrated, motion-compensated point clouds with correct return and label ordering.
- Source: `geometric/` (including shared CUDA kernels), `learned/`, `hybrid/`; experiment records live under `experiments/rtx5090/` and `experiments/jetson/`. The original matched-study evidence has one canonical location under the RTX folder; Jetson views are exact filters. Each algorithm and hardware platform has its own `requirements.txt`; do not reintroduce a root requirements file. C16-100-specific entry points live under `learned/legacy/`; some helpers remain shared by the current 798-segment pipeline, so preserve their interfaces. Keep new reusable model code under `learned/`.
- Prioritize measured end-to-end latency on Jetson Orin Nano; record actual hardware, power mode and software. Avoid promising live FPS from archive replay results.
- Preserve historical measurement archives and source hashes. For exact historical replay use the pre-reorganization commit documented in [experiments/README.md](experiments/README.md). Do not overwrite evidence to make a changed source layout pass an old freeze.
- Keep data, credentials, environments and checkpoints out of Git. Reuse existing authorized caches and keep training and evaluation cohorts separate.
- For code changes, run focused CPU tests and hardware checks only on authorized hardware. Report actual measurements and blockers; no training as a test. Run `git diff --check` before committing.
- Archived guidance and historical source details (not active setup instructions): [experiments/rtx5090/history/docs/ORIGINAL_AGENTS.md](experiments/rtx5090/history/docs/ORIGINAL_AGENTS.md).
