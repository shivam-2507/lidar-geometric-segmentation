# Implementation plan and parallel ownership

Use the audited C16 checkpoint and voxel classifier as the first reference pair. A and D can start with the CPU reports and trained ONNX bundle in `runs/audit-road-c16-20261126/`; its provenance file identifies the exact validation archives. Start the Jetson compatibility check early. Preserve the original artifacts, splits and `road-v1` policy while extending the data and comparing candidates. The audit used read-only data/model and geometry inspectors plus one writer for the benchmark protocol. Subsequent streams use the same single-writer rule.

## Dependencies

```mermaid
flowchart LR
    K["Identity, masks, ownership and pilot evidence"] --> A["A: checkpoint and error analysis"]
    K --> B0["B: inventory and freeze expanded split"]
    K --> C["C: indexed geometry and Patchwork++"]
    K --> D0["D: pilot export and Jetson replay"]
    A --> B1["B: approved training experiment"]
    B0 --> B1
    D0 --> B1
    A --> E0["E: fixed fusion on development data"]
    C --> E0
    E0 --> E1["E: optional adaptive gate"]
    D0 --> E1
    B1 --> F["F: lock candidates, final paired evaluation and replay"]
    E0 --> F
    E1 -. if justified .-> F
    D0 --> F
    C --> F
```

A, B inventory, C and D can begin on independent files. Schedule the 5090 training job and sustained target measurements exclusively on their respective devices. E can prototype against the pilot as soon as A and C publish point-aligned outputs. Revalidate and freeze E using the final chosen checkpoint before F. Hardware or expanded-data delays still permit CPU-only contract tests, synthetic edge cases and pilot validation.

## Work packages

| Owner | Owns edits and deliverable | Acceptance and handoff |
| --- | --- | --- |
| **A · checkpoint evaluation** | `src/ml/evals.py`, `metrics.py`, a compatible point-logit API in `predict.py`/`preprocessing.py`, dedicated `tests/test_checkpoint_eval.py`. Validation report and error slices. | Reproduce the logged pilot result within a stated numerical tolerance and reconcile point support. Join scores by sample ID and pixels. Reject nonfinite scores. Record hashes, per-return/segment confusion, boundary/range errors and raw-ID slices. Verify ignored IDs never contribute. Hand logits and a baseline report to E/D/F. |
| **B · data and training** | `src/ml/prepare.py`, `validate_data.py`, `splits.py`, `dataset.py`, `train.py`, candidate configs and dedicated data tests. Segment ledger, immutable experiment manifest and checkpoints in separate output paths. Own `model.py` only if an approved variant needs it. | First inventory available licensed components and estimate storage/compute. Freeze whole segments, both returns and cross-version exclusions. Record source/checkpoint lineage and archive hashes. Validate only dev payloads before tuning. Keep earlier training/selection segments out of a new final test. Get agreement on additional downloads and run budget, then train on RTX 5090 after D's compatibility check. Compare every candidate on the same expanded validation cohort and include the frozen pilot control. |
| **C · geometry** | `plane_fit.py`, `voxelizer.py`, `region_growing.py`, a new point-index/feature adapter and optional Patchwork++ wrapper, dedicated geometry tests. | Match legacy flags and grouping on fixed seeds with identical input order, including negative boundaries, sparse, duplicate, collinear and horizontal elevated surfaces. Verify exact reprojection and support/fit masks. Pin Patchwork++ version, input convention and source indices. Compare runtimes on the same returns. Independent ground accuracy awaits an approved ground target. |
| **D · edge runtime** | `src/ml/export.py`, `tensorrt_runtime.py`, `benchmark.py`, `requirements-jetson.txt`, dedicated replay/telemetry tests and target artifacts. | Build FP16 on the 8 GB device, pass the saved logit probe, measure real validation mask agreement and include FP32 reference. Publish per-return and paired full-frame batch-one results, memory/power/thermal evidence, software and timing boundaries. Instrument integrator-approved fusion/geometry adapters without moving their implementations into the runner. |
| **E · fusion** | New fusion module(s), versioned rule/config and dedicated fusion tests. Consume A and C public outputs. | Freeze a simple always-on road rule first. Verify identical sample identity/order, valid-point coverage, missing-fit fallback, disagreements and ground/road separation. Compare per-segment quality deltas and extra time against component baselines. Add adaptive gating only if a measured cost can be skipped and regression/coverage can be tested. Deliver callable backend and frozen config to D/F. |
| **F · integration and reporting** | Own this project documentation, comparative report generator and end-to-end fixtures. Coordinate other owners' changes to their CLIs. | Require immutable inputs and parameters, verified model and engine lineage, matched task-specific cohorts and frozen release criteria. Execute the independent final labeled comparison once per frozen candidate, retain all results including regressions, and produce reproducible Jetson tables. Identify unmeasured cases explicitly. |

The integrator owns [INTERFACES.md](INTERFACES.md), policy changes, `src/ml/config.py`, `targets.py`, and edits to the shared `tests/test_ml.py`. An owner needing a shared field proposes its dtype, units, fallback, migration and a failing contract fixture. Consumers can work against the agreed fixture while the integrator lands the change. B owns writing derived data, A/E read versioned development inputs, F controls final test scoring. D owns the benchmark CLI through final integration. Separate output directories by run and device.

The starting checkout has user edits to `src/ml/prepare.py`, `docs/ML_QUICKSTART.md` and an untracked `system_plan.md`. B must start from that working version of preparation. Uncommitted files, ignored run artifacts, environments and local Parquets do not travel with a Git branch. Use non-overlapping ownership here, or base future worktrees on an agreed snapshot and give them explicit read-only paths to the approved artifacts. Do not stage unrelated work to create a shared base.

## Gates and verification

- **Contract gate.** Fix `road-v1`, row-major point order, return selection, feature scale and geometry validity. Agree on ground scoring policy independently or leave ground accuracy pending. Confirm deployment sensor and its calibration, input cadence/returns, maximum p95 latency, minimum road quality, precision-regression allowance, RAM headroom and power/cooling budget. The draft's timing figures are proposed targets.
- **Data gate.** Follow the development-only reconstruction in [CURRENT_STATUS.md](CURRENT_STATUS.md). On a complete manifest, the following commands check global segment separation before opening just the selected archives. Verify matching SHA-256 and sample identities independently of the CLI when comparing historical runs.
- **Quality gate.** Reconcile valid and eligible point totals, per-segment confusion and label policy. Prespecify slices and tolerated regression. Include an explicitly named geometry-only road proxy/readout if a four-way road table is required; define its geometric rule on development data, freeze it, and publish its road errors. Use a separate ground table for the raw ground algorithms.
- **Edge and release gates.** Follow [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) for timed replay, exact commands, quality and hardware acceptance. Exercise the combined path on development frames before final held-out scoring. Hardware metrics require measurements on the target Orin Nano.

```bash
# Repository root, active ML environment, complete ordered manifest in MANIFEST
python -m pytest -q tests/test_ml.py
python -m src.ml.validate_data --manifest "$MANIFEST" --config runs/road-c16/config.json --split train
python -m src.ml.validate_data --manifest "$MANIFEST" --config runs/road-c16/config.json --split val
python -m src.ml.evals --checkpoint runs/road-c16/best.pt --manifest "$MANIFEST" \
  --split val --device cpu --output "$RESULTS/pilot-val.json"
git diff --check
```

Create the results directory before invoking `evals`. As owners add their focused tests, run the complete `python -m pytest -q` suite before integration.

## Subsequent prompts in dispatch order

Use these prompts verbatim. Prompts 1–4 can run concurrently under the ownership table. Prompt 5 can start on the pilot once 1 and 3 provide compatible outputs. Promote the final candidate only after 6.

1. **A** — “Use the project interfaces to publish the saved best checkpoint's validation error analysis. Reuse the validation-only replay in CURRENT_STATUS.md, verify point counts and provenance, expose finite point logits compatibly, and report errors by return, range and original semantic ID. Keep test archives sealed.”
2. **B inventory** — “Inventory existing Waymo components and plan an expanded segment-disjoint cohort. Produce the split ledger, provenance checks, expected disk/compute cost and training proposal. Preserve my preparation edits, the pilot cohort and checkpoints. Limit this phase to existing local data and planning.”
3. **C** — “Implement the indexed geometry view and focused parity tests in INTERFACES.md. Profile the frozen voxel baseline, then integrate a pinned Patchwork++ ground adapter with verified frame and point-index mappings. Report geometry coverage and timing, and use only approved ground references for ground accuracy.”
4. **D** — “Take the saved checkpoint through trained ONNX export and FP16/FP32 TensorRT validation on the Orin Nano 8 GB. Benchmark paired validation returns and full frames using BENCHMARK_PROTOCOL.md. Report runtime, quality parity, memory and hardware provenance; identify any device-access blocker.”
5. **E fixed** — “Use the accepted A and C outputs to implement fixed road fusion, ML fallback and point-alignment tests. Publish validation ablations, disagreement slices and cost against ML-only and the declared geometry-only road reference. Deliver the backend to D.”
6. **B training, after scope and budget agreement** — “Execute the approved expansion and bounded RTX 5090 training experiment on the frozen splits after the Jetson compatibility gate. Re-evaluate the pilot and candidates on common validation data, export the selected checkpoint and revalidate fixed fusion and target parity with its weights.”
7. **E adaptive, optional** — “Using measured fixed-hybrid costs, implement and test adaptive routing only if it can skip real work. Measure routing frequency, coverage, road quality and full-frame p95 against fixed fusion on validation, then freeze or omit the variant.”
8. **F** — “Freeze policies, artifacts, thresholds, cohorts and device settings. Run the paired final held-out and Jetson comparisons for each accepted candidate. Publish task-specific accuracy, failure cases, sustained latency, memory and power with reproducible commands and unresolved limitations.”
