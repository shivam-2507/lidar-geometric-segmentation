# Hybrid road segmentation results

This report preserves the original pilot experiment. The stronger C16, both previously evaluated scenes and two newly reserved scenes are evaluated in the subsequent study. [Retrained and fresh-scene results](FINAL_REPORT.md)

**The frozen geometric rule raised road IoU from 50.96% to 61.59% on two held-out scenes, a gain of 10.63 percentage points over its own ML checkpoint.** It removed a net 236,474 false-road predictions while losing a net 878 true-road predictions. Both scenes improved. The experiment supports a precision benefit for the original C16 checkpoint. Return 2 remains weak, and the workstation measurements below show the cost of that gain. [Test results and point counts](hybrid/test.json)

The comparison uses Waymo `road-v1`, calibrated vehicle-frame TOP scans, both returns, batch one, and unchanged source pixel order. The base network stayed frozen. Seven disjoint scenes supplied fusion training, three scenes supplied selection, and two scenes supplied final scoring. There are 16 timestamps per segment. The two final scenes were untouched during hybrid fitting and selection but had been scored in a previous ML study. That study's separately retrained four-channel C16 reached **65.67%** on the same scenes. The present experiment shows an improvement over the pilot network and leaves the incremental benefit on the stronger network open. With two independent test scenes, the per-scene deltas below are more informative than a point-level confidence interval. [Frozen cohort](../../configs/hybrid/road-c16-cohort.json) · [Fusion design and reproduction](HYBRID_FUSION.md)

## Agreement before correction

All 6,455,281 eligible validation points enter one row below. ML decisions use the checkpoint threshold of 0.5. The non-ground group includes unfit voxels, separately counted in the final column.

| ML decision | Geometric flag | Eligible points | Truth road | Truth non-road | ML error | Without a fit |
|---|---|---:|---:|---:|---:|---:|
| Road | Ground-like | 1,042,361 | 802,265 | 240,096 | 23.03% | 0 |
| Road | Non-ground | 688,690 | 318,513 | 370,177 | 53.75% | 36,294 |
| Non-road | Ground-like | 812,483 | 216,277 | 596,206 | 26.62% | 0 |
| Non-road | Non-ground | 3,911,747 | 80,711 | 3,831,036 | 2.06% | 373,958 |

A hard veto on ML-road/geometric-non-ground would discard 318,513 true-road points. Predicting road at every ground-like point gives only 45.19% validation road IoU. The geometry labeled 52,697 of 668,132 vehicle/road-user points and 108,584 of 2,286,898 roadside-object points as ground-like. These slices expose false-ground candidates on physical objects. It also flagged 122,939 of 184,591 sidewalk points, a clear case where a plausible ground flag and semantic road membership differ. Waymo road labels do not supply a complete physical-ground reference. [Agreement by fit validity and original semantic ID](hybrid/validation.json)

Among validation points predicted road by ML, the point-biserial correlation with a false-road call was **+0.499 for inclination**, +0.469 for surface variation, +0.440 for signed height residual, +0.336 for point-to-plane distance and −0.286 for inlier fraction. Each correlation uses only points where that signal exists. Fitted true-road calls averaged 7.42° inclination and fitted false-road calls 29.69°. Connected component size alone had correlation −0.023 among members. Fit confidence correlated **positively** (+0.188) with false-road calls on fitted points, consistent with vertical structures yielding reliable planes. These are marginal associations across three scenes. [Signal denominators and conditional means](hybrid/validation.json)

## Controlled validation ablation

All methods used the same 96 returns, 6,804,846 valid points and 6,455,281 eligible labels. Threshold-tuned ML chose the checkpoint's existing 0.5 cutoff. The final model was selected by pooled validation road IoU. The learned module fit a regularized logistic residual on 534,125 sampled labels from segments unseen by the base checkpoint. [All validation metrics](hybrid/validation.json) · [Full weight and threshold search](hybrid/validation-grid.json)

| Candidate | Weight | Threshold | Accuracy | Road IoU | Δ IoU vs ML (pp) | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| ML only | — | 0.5 | 85.95% | 55.26% | — | 64.75% | 79.05% |
| ML + binary tilt flag | 0.5 | 0.6 | 87.83% | 56.82% | +1.56 | 72.03% | 72.90% |
| ML + PCA surface | 4 | 0.5 | 88.33% | 59.91% | +4.65 | 70.93% | 79.41% |
| ML + height/connectivity | 4 | 0.5 | 87.72% | 58.75% | +3.49 | 69.14% | 79.64% |
| **ML + combined rule** | **4** | **0.5** | **89.13%** | **61.43%** | **+6.17** | **73.54%** | **78.87%** |
| ML + learned logistic correction | fitted | 0.5 | 88.81% | 60.08% | +4.82 | 73.54% | 76.65% |

The combined rule sends $z$ to $z+4q$. Reliable excess tilt, distance to the point's own plane or departure from local reference height lowers the road odds exponentially. Positive evidence is capped at one quarter of the fit weight and needs a low-slope, close, height-consistent, connected surface. The binary flag lost 102,823 previously correct validation road calls while recovering 15,643. The combined rule lost 14,710 and recovered 12,049. The distinction between weak positive shape evidence and strong evidence against road accounts for much of the precision/recall tradeoff. The fitted logistic model reached similar precision but lower recall. [Paired prediction transitions](hybrid/validation.json)

## Frozen test comparison

The freeze preceded this experiment's first test evidence extraction. Both ML controls selected the same threshold and emitted identical decisions. There were 32 timestamps, 64 returns, 5,368,151 valid points, 98,899 ignored points and 5,269,252 supervised decisions. All supervised points were retained in the primary metrics.

| Test metric | ML only | Frozen rule |
|---|---:|---:|
| True road / false road | 694,161 / 465,689 | 693,283 / 229,215 |
| Missed road / true non-road | 202,254 / 3,907,148 | 203,132 / 4,143,622 |
| Road IoU | 50.96% | **61.59%** |
| Precision / recall | 59.85% / 77.44% | **75.15%** / 77.34% |
| F1 / accuracy | 67.52% / 87.32% | 76.23% / 91.79% |
| False-road rate on true non-road | 10.65% | 5.24% |

| Test slice | ML road IoU | Hybrid road IoU | Paired Δ (pp) |
|---|---:|---:|---:|
| Segment 1024360143612057520… | 63.23% | 71.23% | +8.01 |
| Segment 9472420603764812147… | 34.64% | 46.33% | +11.69 |
| Return 1 | 52.23% | 63.21% | +10.98 |
| Return 2 | 1.05% | 1.23% | +0.18 |

The rule corrected 242,658 false roads and recovered 7,615 missed roads. It also introduced 6,184 false roads and lost 8,493 previously correct road calls. Of 26,601 labeled road points in return 2, ML recovered 355 and the rule recovered 363. Return-2 accuracy above 96% reflects its large non-road majority. [Per-return and per-segment counts](hybrid/test.json)

**Obstacle and sidewalk errors.** On 560,392 vehicle/road-user points, false roads fell from 63,381 to 6,693 (11.31% to 1.19%). On 3,544,550 roadside-object points, they fell from 281,845 to 117,000 (7.95% to 3.30%). The geometric branch itself called 31,359 car points ground-like. Vegetation still supplied 88,914 hybrid false-road calls. The hybrid called 45,314 of 111,172 sidewalk points road, versus 46,926 for ML. Flat, connected non-road surfaces remain difficult with this feature set. [Semantic slices and ground flags](hybrid/test.json)

## Confidence and abstention

At full coverage, the test Brier score fell from 0.0999 to 0.0675 and ten-bin equal-width road ECE from 0.0943 to 0.0396. Both use the unchanged road supervision mask. No post-hoc calibration was fitted. Reliability diagrams can be reconstructed from the exported counts, mean probability and observed road frequency per bin. [Calibration bins](hybrid/test.json)

| Offline retention policy | ML labeled coverage | ML retained error | Rule labeled coverage | Rule retained error |
|---|---:|---:|---:|---:|
| Retain all | 100% | 12.68% | 100% | 8.21% |
| Predicted-class probability ≥0.60 | 85.41% | 8.57% | 92.67% | 5.86% |
| Predicted-class probability ≥0.75 | 68.72% | 5.92% | 80.62% | 3.78% |
| Predicted-class probability ≥0.90 | 48.91% | 2.73% | 61.76% | 1.93% |
| Reject valid ML/geometry disagreements | 82.36% | 3.60% | 82.36% | 3.43% |

For the hybrid at the 0.75 retention threshold, 4,247,853 labeled predictions remained and 1,021,399 became unknown. Error among the rejected predictions was 26.62%. The disagreement policy rejects the same points for both methods and keeps points without a fit. Full test error within the rejected disagreement slice was 55.02% for the original ML and 30.48% for the hybrid. This is an offline risk/coverage comparison. The default predictor emits a decision for every valid point. [Counts including unlabeled-point coverage](hybrid/test.json)

## Qualitative comparisons

The figures show the first return-1 timestamp in manifest order from each validation scene, using a common ±50 m vehicle-frame view. Orange marks false road, purple marks missed road, and the caption counts corrections and regressions within the view. The second scene shows remaining false-road points on the bend after fusion. [Scene 1](hybrid/val-1.png) · [Scene 2](hybrid/val-2.png) · [Scene 3](hybrid/val-3.png)

![Reference, ground-like evidence, ML errors and fixed-rule errors in validation scene 2](hybrid/val-2.png)

## Runtime, memory and selective execution

Each candidate ran in a fresh process on an AMD Ryzen 7 9800X3D, Linux x86-64, Python 3.10.12, NumPy 2.2.6, PyTorch 2.11.0+cu128 on CPU, FP32, one compute thread, batch one. Each process warmed up on two complete validation frames and replayed all 48 validation timestamps twice. The 192 timed returns per candidate include warm-cache NPZ input loading, range-image construction, the full CNN, point gathering, any geometry, fusion, probabilities and binary decisions. A frame is the two returns processed serially. The timing boundary ends before output serialization and starts after SDK calibration/preparation. RSS is the process lifetime high-water mark, including model load, warmup and the two retained outputs. [Complete runtime traces, environment and input hashes](hybrid/cpu-benchmark.json)

| Candidate | Return p50 / p95 (ms) | Two-return frame p50 / p95 (ms) | Peak RSS (MiB) | Extra RSS vs ML (MiB) |
|---|---:|---:|---:|---:|
| ML only | 19.8 / 25.8 | 38.8 / 49.3 | 600.4 | — |
| Binary flag | 152.9 / 331.9 | 341.2 / 379.1 | 633.0 | +32.7 |
| PCA surface | 147.7 / 330.8 | 328.8 / 358.1 | 644.8 | +44.4 |
| Height/connectivity | 154.7 / 339.2 | 343.4 / 372.7 | 642.5 | +42.1 |
| **Combined rule** | **153.5 / 334.9** | **342.2 / 373.0** | **631.8** | **+31.4** |
| Learned logistic | 151.2 / 336.1 | 337.8 / 367.6 | 647.3 | +46.9 |

The winning rule added **303.4 ms per two-return frame at the median**. The geometric variants all used one complete feature extractor per return. Their timing differences include process/replay variability and do not isolate the marginal cost of each feature. The disabled path made zero geometric calls. Jetson Orin Nano latency, power, peak shared memory and sustained throughput remain unmeasured.

**Adaptive execution.** The current RangeNet maps one complete organized return to a dense score image. A downstream point mask cannot skip that forward pass. For a hard-decision-only consumer, the combined rule allows a stronger test *before* geometry. Since $-1\le q\le0.25$, a point with base logit $z$ can change side at logit cutoff $a$ only if $z-w<a\le z+0.25w$. Geometry could be skipped for the whole return if no point satisfies this condition. At the frozen settings, **0 of 96** distinct validation returns qualified. The bound left 2,666,052 of 6,804,846 points as possible decision changes. Computing independent fits only at those points would lose voxel support, neighboring height references and component membership. The experiment therefore reports measured fixed execution, with no adaptive speedup claimed. [Gate measurement and implementation](../../src/hybrid/benchmark.py)

## Verification

Point-order, duplicate XYZ, degenerate/sparse input, height reference, region size, score stability, missing-fit fallback, inclusive thresholds, disabled geometry, label-free inference, cache identity and segment isolation are exercised by the test suite. A validation replay using exact deployment rounding at float32 grid boundaries changed one false-positive count at an unselected height-only grid setting. It reproduced the byte-identical frozen configuration and every reported candidate's scores. The validation grid linked above uses the corrected counting. The saved machine-readable reports include the full return identities, archive SHA-256 values, fit-validity splits and class denominators.
