# Waymo 100-segment dataset validation

The frozen cohort ledger fixes 100 training segments, three validation segments, two historical development-test segments, and two newly reserved final-test segments. Training and validation each require 16 distinct TOP LiDAR timestamps per segment with both returns. This yields 3,200 training samples and 96 validation samples. The final test is outside the training archive manifest and is evaluated only after the checkpoint and decision policy are frozen. [Frozen cohort ledger](../../configs/experiments/road-100-cohort.json) · [Cohort selection and exposure rules](DATASET_100_SEGMENTS.md)

## Real-frame validation

Before decoding the expanded cohort, the CPU preparation command validated an eight-return pilot spanning four timestamps in two training scenes. The pilot exercised calibrated vehicle-frame XYZ, both return masks, aligned Waymo semantic labels, road-v1 targets, and the four-channel input transform. A subsequent regression check matched all **256 previous training and 96 fixed validation archives** to their original bytes using SHA-256. The 96 validation digests also matched the published validation archive index. [Original validation archive digests](../../configs/hybrid/release-archives.json)

An independent source check read the selected TOP rows directly from the raw LiDAR and semantic Parquets, then rebuilt the return masks, row-major pixel indices, and feature and label vectors. It used the validated Waymo SDK path to recompute motion-compensated XYZ from the corresponding calibration and pose rows. Archive XYZ, pixel indices, range, intensity, elongation and original semantic IDs matched exactly. The normalized XYZ / 75 channels, binary validity channel, and 64 × 2650 target image also matched throughout both selected frames.

| Split | Segment | Timestamp (µs) | Return | Valid points | Road-v1 positives |
|---|---|---:|---:|---:|---:|
| Train | `11139647661584646830_5470_000_5490_000` | 1518656957339238 | 1 | 100,614 | 25,285 |
| Train | `11139647661584646830_5470_000_5490_000` | 1518656957339238 | 2 | 14,244 | 1,041 |
| Validation | `10203656353524179475_7625_000_7645_000` | 1522688017966696 | 1 | 108,642 | 49,789 |
| Validation | `10203656353524179475_7625_000_7645_000` | 1522688017966696 | 2 | 3,425 | 531 |

On both frames, the parser rejected a missing vehicle pose, a mismatched vehicle timestamp, a mismatched LiDAR label key, and a malformed return-2 label image shape.

## Full preparation results

**All 3,296 planned train and validation samples passed validation.** The training split contains 1,600 distinct segment–timestamp pairs across 100 segments, and the validation split contains 48 across three segments. Each pair has one return-1 archive and one return-2 archive. The archives occupy 9,152,962,684 logical bytes (9.15 GB), including 8,907,679,332 bytes of training archives and 245,283,352 bytes of validation archives. Including manifests and sidecars, the prepared directory occupies 9,186,803,712 bytes (8.56 GiB) of allocated disk space.

An independent pass verified 515 raw files against pinned size and CRC32C and local SHA-256. The same pass reproduced the 16 selected TOP timestamps for each of the 103 segments from the raw label key columns and matched the exact split, timestamp and return roster. The seed-42 segment selection separately reproduced the exact order of 100 training scenes from the 168 stored feature profiles. None of the seven historical validation, development-test or fresh-test scenes appear in training. Neither new final-test scene appears in the prior exposure inventory.

All archive SHA-256 digests, provenance sidecars and internal identities matched their manifest records. Geometry and measured features were finite and float32, pixel indices and original semantics were int32, the motion-compensation marker was true, and each archive had unique in-bounds row-major pixel indices on the fixed grid. The independent road-v1 and distance-bin counts matched the preparation report. [Aggregate validation evidence](dataset-100-validation.json)

### Labels by split and return

Counts describe valid LiDAR points. Ignored points carry semantic ID 0 or 20. The 305,046,945 invalid grid cells are also ignored when constructing targets and are excluded from the point counts below. Road share uses positive plus negative points as the denominator.

| Split and return | Images | Valid points | Positive | Negative | Ignored points | Road share |
|---|---:|---:|---:|---:|---:|---:|
| Training, both | 3,200 | 247,149,809 | 53,865,473 | 188,276,575 | 5,007,761 | 22.25% |
| Training, return 1 | 1,600 | 226,471,286 | 52,867,442 | 169,985,882 | 3,617,962 | 23.72% |
| Training, return 2 | 1,600 | 20,678,523 | 998,031 | 18,290,693 | 1,389,799 | 5.17% |
| Validation, both | 96 | 6,804,846 | 1,417,766 | 5,037,515 | 349,565 | 21.96% |
| Validation, return 1 | 48 | 6,262,330 | 1,381,171 | 4,620,194 | 260,965 | 23.01% |
| Validation, return 2 | 48 | 542,516 | 36,595 | 417,321 | 88,600 | 8.06% |

### Road prevalence by horizontal distance

Distance is `hypot(x, y)` in vehicle-frame meters. The lower endpoint belongs to each bin. Percentages again use supervised points.

| Split and return | 0–20 m | 20–40 m | 40–60 m | ≥60 m |
|---|---:|---:|---:|---:|
| Training, both | 27.96% | 15.55% | 6.84% | 1.80% |
| Training, return 1 | 28.78% | 17.13% | 7.79% | 2.05% |
| Training, return 2 | 7.55% | 5.49% | 2.44% | 0.75% |
| Validation, both | 24.42% | 20.91% | 7.45% | 3.84% |
| Validation, return 1 | 25.02% | 22.68% | 8.21% | 4.08% |
| Validation, return 2 | 10.26% | 8.55% | 4.06% | 2.42% |

### Sparse returns and anomalies

The training medians were 144,813 valid points for return 1 and 11,440 for return 2. The validation medians were 125,626.5 and 9,369.5, respectively. The smallest training return had 1,133 valid points, and the smallest validation return had 2,419. Return 2 supplies fewer supervised points per image, with a smaller positive share.

| Check | Flagged images |
|---|---:|
| Empty return | 0 |
| Under 1% valid grid cells | 9 |
| No supervised points | 0 |
| No positive road points | 0 |
| Total images with any preparation flag | 9 |

All nine flagged scans are second returns from two training segments. They contain 1,133–1,645 valid points and 196–820 road points each. Their paired first returns contain 99,289–132,851 valid points. Full data validation establishes archive and labeling integrity for the prepared cohort. The raw pixel-to-label cross-check above covers two frames. Model accuracy and final-test results follow the separate comparison protocol. [Comparison protocol](EXPERIMENT_COMPARISON.md)

## Regenerate or revalidate

Materialize the pinned train and validation sources first. Use the existing Waymo SDK environment for CPU preparation, then the ML environment for the read-only training preflight.

```bash
.venv-waymo/bin/python -m src.ml.discover_100 materialize --download
.venv-waymo/bin/python -m src.ml.prepare_100 --workers 1
.venv-ml/bin/python -m src.ml.train_100 check
```

The Waymo preparation environment used Python 3.10, Waymo SDK 1.6.7, TensorFlow 2.13.0, PyArrow 16.0.0 and NumPy 1.23.5. Preparation verifies raw sources and joins each segment and timestamp on the required keys, with separate masks and labels for the two returns. Verified archives resume from content hashes and provenance sidecars. The full run used two CPU segment workers after checking available RAM. The original eight-return pilot occupied 24,208,508 bytes and projected 9,683,403,200 bytes (9.68 GB) for 3,200 training archives. At the time, 430.25 GiB of disk was available. Each pass checks space for outstanding archives with a 25% margin from its current pilot.

Local artifacts are under `.cache/road-100/prepared/`. `pilot.json` contains the most recent pilot measurement and sample identities. `dataset-summary.json` contains aggregate counts and all flagged sample identities. Incremental preparation snapshots use `partial-manifest.json` and the full run publishes `manifest.json`. Preparation logs are under `.cache/road-100/`.

The local regression suite passed 72 tests and 23 subtests. It covers the cohort, return-pair and resume guards with no training run.

```bash
.venv-ml/bin/python -m pytest -q
```
