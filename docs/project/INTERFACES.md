# Shared data and result interfaces

Use the current parser dictionaries, NPZ archives, voxel dictionaries and `ModelConfig(schema=1)` at their existing entry points. The tables below specify how new adapters exchange their outputs. Fields labeled **proposed** belong to future adapters or reports. Existing checkpoints, archives and CLI output stay readable.

## Scan identity, points and labels

| Field | Source and type | Invariant |
| --- | --- | --- |
| `sample_id = (segment, timestamp, laser, return_index)` | Manifest segment and NPZ scalar string, integer frame timestamp in µs, integer laser and return | TOP laser 1, return 1 or 2. Unique per evaluation sample. Frame key omits only the return. Verify archive and manifest segment agree. |
| `points[N,3]` | Parser XYZ, stored float32 in NPZ | Finite meters in the vehicle frame at the frame timestamp, axes forward/left/up. Use paired poses and require `motion_compensated=true` on Waymo inputs. |
| `shape[2]`, `valid_mask[H,W]` | NPZ int32 height/width, parser boolean mask | A pixel is valid when that return's range is positive. The parser uses TOP return-1 pixel poses for both returns. Reconstruct the omitted archive mask by scattering true at the stored pixels. |
| `pixel_indices[N,2]` | Parser integer, stored int32 | Zero-based row/column, in bounds, unique, strictly increasing flat index in row-major order. `np.argwhere(valid_mask)` must reproduce the indices. `N = valid_mask.sum()`. |
| `point_index` | Implicit integer row `0..N-1` | The identity of a measurement is `(sample_id, point_index)`, equivalently `(sample_id, row, col)`. Different returns may share a pixel. |
| `intensity[N]`, `elongation[N]` | Parser arrays | Aligned with XYZ. The current minimal NPZ and CNN use XYZ plus pixel validity only. |
| `semantic_labels[N]`, `instance_labels[N]`, `labeled_mask[N]` | Optional parser integer IDs and boolean mask | All three absent without labels. Raw label image channels are instance then semantic. Archive retains original semantic IDs only. `labeled_mask = semantic_labels != 0`. |
| `target[N]`, `supervision_mask[N]` | `build_road_targets` returns int64, bool | `road-v1` accepts IDs 0–22. IDs 18/19 map to 1, IDs 0/20 to −1, all other valid IDs to 0. Mask is `target != -1`. In image space invalid pixels also receive −1. |

The join keys for LiDAR, segmentation and pixel poses are segment, timestamp and laser. Calibration uses segment and laser. Vehicle pose uses segment and timestamp. Duplicate or missing component matches are errors. The parser's optional pose-free output is useful for inspection. Prepared training and all paired comparisons require both poses. Neither inference branch sees target IDs. Apply the same supervision mask to truth and predictions only at scoring time. Do not filter XYZ before computing a plane or constructing an input image.

## Neural predictions

`prepare_input(sample, config, out=None)` scatters `(x/s, y/s, z/s, 1)` into float32 CHW. All channels are zero at invalid pixels. The checkpoint defines H, W, C, scale, policy and threshold. This run uses H=64, W=2650, C=16, s=75 m, threshold=0.5. Batch-one runners take contiguous NCHW and emit float32 logits `[1,1,H,W]`. `point_predictions` returns uint8 `[N]` using the inclusive logit cutoff `log(t/(1-t))`. The existing prediction NPZ writes `prediction`, `pixel_indices`, `policy` and `threshold`. Keep the source archive with it to recover scan identity.

**Proposed point-score adapter.** Bundle `sample_id`, `pixel_indices`, `road_logit[N]` (finite float32), `road_prediction[N]` (uint8), policy, threshold and model/config digests. Gather with `logits[0,0,r,c]` for the original pixels. If publishing `road_score`, use a numerically stable sigmoid and record the calibration method/version if fitted. A raw sigmoid is an uncalibrated score. Reject nonfinite logits before thresholding. Consume or copy TensorRT's borrowed logits before the next call. The existing binary predictor remains a compatible view.

## Geometric evidence and original point indices

`voxel_classification(points, voxel_size, iterations, distance_threshold, angle_threshold)` returns a dict keyed by integer `(ix,iy,iz)`. At baseline settings the key is `floor(points[i] / 0.5)` componentwise, including negative coordinates. Values carry `is_ground`, `centroid`, `normal` and `inlier_count`. Missing fits use false, None, None and zero. Fresh `VoxelUF().group_voxels(cells)` returns ground-cell keys mapped to root keys. Roots are scoped to one run and return.

**Proposed indexed view.** Build the following arrays once per return using the original points, grid origin (vehicle origin for the baseline) and identical voxel size. V is the number of occupied voxels. The reference mapping is executable with NumPy and the existing voxelizer.

```python
import numpy as np
from src.voxelizer import voxelize

point_keys = voxelize(points, voxel_size)
voxel_keys, inverse = np.unique(point_keys, axis=0, return_inverse=True)
point_to_voxel = inverse.reshape(-1)
np.testing.assert_array_equal(voxel_keys[point_to_voxel], point_keys)
point_ids_by_voxel = np.argsort(point_to_voxel, kind='stable')
counts = np.bincount(point_to_voxel, minlength=len(voxel_keys))
offsets = np.r_[0, np.cumsum(counts)]
```

| Indexed field | Interpretation |
| --- | --- |
| `voxel_keys[V,3]`, `point_to_voxel[N]` | Signed integer keys in lexicographic order, zero-based index into that table per original point. Fetch existing records via `cells[tuple(key)]`. |
| `offsets[V+1]`, `point_ids_by_voxel[N]` | For voxel j, indices of original points are `point_ids_by_voxel[offsets[j]:offsets[j+1]]`. Every point occurs once, including duplicates in XYZ. Empty input yields V=N=0 and offsets [0]. |
| `ground_flag[V]`, `fit_valid[V]`, `point_count[V]`, `inlier_count[V]` | Boolean flag and fit validity, integer support. `fit_valid` requires a usable plane. Broadcast via `field[point_to_voxel]`; preserve the old false flag for missing fits and expose validity independently. |
| `centroid_m[V,3]`, `normal[V,3]`, `slope_deg[V]` | Finite plane parameters for valid fits, unit normal with arbitrary sign. Slope is arccos of clipped absolute z-component, in degrees. |
| `plane_distance_m[N]`, `inlier_fraction[V]` | Absolute point-to-local-plane distance and consensus count divided by support. Distances are recomputed from the refined plane. The original RANSAC inlier count precedes the refit. |
| `geometry_confidence[V]` | Optional, float in [0,1] with a named target, calibration method/version and validity mask. Use support, fraction, slope and residual as diagnostics until validation supports a confidence model. |

Dense floating fields without a fit use NaN plus an explicit validity mask. JSON summaries serialize unavailable values as null. Region membership is optional, with a separate has-region mask. For Patchwork++, return `sample_id`, point-level `ground_flag[N]`, algorithm version/frame transform and `evidence_valid[N]`. Return point indices from the implementation or maintain a permutation through every reorder. Duplicate XYZ makes a coordinate-only reverse lookup ambiguous. Plane fields can be absent for algorithms that do not supply them.

## Fusion, evaluation and telemetry

| Proposed record | Required fields and acceptance |
| --- | --- |
| Fused prediction per return | `sample_id`, original `pixel_indices`, `policy`, fusion-rule version, threshold, `road_score[N]`, `road_prediction[N]`, `decision_valid[N]`, branch execution and fallback reason. Keep geometric ground evidence in separate fields. Fixed v1 must produce complete road predictions on every valid point, with the ML fallback for missing geometric evidence. |
| Optional adaptive result | Same point schema, plus actual executed branches and gate version/decision. Any future abstentions require coverage, abstained counts and a predeclared full-population scoring rule. Abstention does not remove a point from the reference supervision mask. |
| Evaluation summary | `schema_version`, backend/task and policy, code/config/artifact/data digests, split and sample identities, point/return/frame/segment counts, threshold, TP/FP/FN/TN and metrics. Extend current pooled `BinaryMetrics` with per-segment and per-return entries. Supply denominators, null undefined ratios, paired deltas and number of independent segments. |
| Runtime trace | Run ID, backend/precision, frame/sample identity, original sensor timestamp (µs), point count, batch and returns per frame. Use local monotonic timestamps/durations for enqueue, start, output and stage spans. Record decode/I/O, preprocessing, geometry, transfer, execution/sync, gather/fusion, queue wait, full-return and full-frame latency in ms. An unavailable stage is null and a skipped branch is identified explicitly. |
| Run telemetry | Units and measurement boundary, warmup, repetitions, device/8 GB variant, power setting, cooling/clocks, software versions, RSS high-water bytes, sampled system RAM and CUDA device usage, power source and sampling interval, energy per completed frame if measured. Summarize p50/p95/p99 and completed frames per second, drops and backlog. |

Reject cross-branch joins when the return identity, pixel arrays/order, point count, calibration provenance or coordinate convention differ. Test mismatched return IDs even when shape and N happen to agree. Permit N=0. Metric aggregation adds integer confusion counts before division and scores each identity once, independently of timed repeats. Hold branch inputs, supervision mask and sample population fixed for paired comparisons. Existing and planned instrument coverage is described in the [benchmark protocol](BENCHMARK_PROTOCOL.md).
