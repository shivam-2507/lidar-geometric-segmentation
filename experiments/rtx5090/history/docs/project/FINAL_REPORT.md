# Does geometry help a stronger LiDAR road classifier?

This report uses the earlier eight-training-scene C16. The later 100-scene study has its own checkpoint, final cohort and fusion comparisons. [C16-100 study](C16_100_HYBRID_RESULTS.md)

**The validation-selected hybrid improved road IoU from 60.84% to 64.03% on two previously unused Waymo scenes.** It recovered a net 79,971 road points and introduced a net 56,980 false-road calls. Precision fell from 89.28% to 85.32%. A simpler geometric rule operating on independent returns reached **64.01%**. The clearest benefit of coupling the two returns was on the sparse second echo. The neural-only path had the lowest latency and fewest false-road calls on the final cohort. [Final confusion counts and slices](release/paired-final.json)

## Instrument and comparison

Waymo TOP provides two organized range images. Each calibrated, motion-compensated vehicle-frame XYZ point retains its beam row and column. The frozen, four-channel C16 network consumes scaled XYZ and an occupancy mask. Its output is a learned logit for **semantic road membership**. Road and lane marker (IDs 18 and 19) are positive under the existing policy. Undefined and other ground (0 and 20) are ignored in scoring. All other accepted IDs are negative. Every valid point still receives a prediction. [Waymo sensor description](https://waymo.com/open/data/perception/) · [Target policy](../../src/ml/targets.py) · [Model](../../src/ml/model.py)

The saved checkpoint selection compared four existing models on the same three validation scenes. The four-channel retrained base led at 68.50% road IoU, ahead of weighted loss (62.14%), the original four-channel pilot (55.26%) and the expanded-feature fit (51.47%). The replayed base checkpoint digest matches the recorded winner. All experiments here use existing weights. [Historical model-selection record](release/historical-c16-selection.json)

For each physical return, RANSAC finds a consensus plane inside each eligible 0.5 m voxel. PCA refines the normal. Tilt, point-to-plane distance, neighborhood height, component support and fit quality give a bounded signed correction to the neural logit. A failed fit contributes zero. For the selected second-return path, the CNN sees the first-return image with all measured second-return hits written over it. Only second-return pixels are gathered and only second-return XYZ is used to fit their geometry. Both CNN calls use the same weights. [Mathematical derivation and worked scan](ALGORITHM_EXPLANATIONS.md) · [Public predictor](../../src/hybrid/paired_return.py)

## Split integrity

| Role | Scenes | Timestamps | What the project used it for |
|---|---:|---:|---|
| Expanded training | 8 | 128 | Historical neural weights |
| Validation | 3 | 48 | Historical checkpoint selection, fusion settings, paired-input selection and timing |
| Development-test | 2 | 32 | Comparison with previously published project results |
| Fresh final | 2 | 32 | Frozen controls and primary method |

Each timestamp supplies both TOP returns. For the final evaluation we excluded all 13 previously used scenes, ranked remaining official validation scene names by a fixed hash, and reserved the first two with at least 16 labeled TOP timestamps. A second fixed hash selected 16 timestamps per scene using keys only. Checkpoint, archive and source hashes accompany the results. The 64 final returns contain **5,043,159 eligible points**, including 1,266,850 labeled road points. Scene-level variation dominates the uncertainty. Millions of neighboring points do not supply millions of independent generalization trials. “Previously unused” refers to the project records available in this checkout. These two final scenes now have an evaluation history. [Scene ledger](../../configs/hybrid/release-scenes.json) · [Timestamp and archive ledger](../../configs/hybrid/release-archives.json) · [Raw object digests](release/final-preparation.json)

## Road accuracy

IoU pools true positives, false positives and false negatives across eligible points before division. Each method in this table was defined before final scoring. R1 and R2 denote first and second return. Thresholds are probabilities, implemented as comparisons in logit space.

| Method | R1 / R2 threshold | Validation IoU | Development-test IoU | Fresh final IoU | Final precision | Final recall | Final false road |
|---|---|---:|---:|---:|---:|---:|---:|
| C16, independent | .5 / .5 | 68.50% | 65.67% | 60.84% | 89.28% | 65.64% | 99,884 |
| C16, R2 with R1 context | .5 / .5 | 68.50% | 65.24% | 60.84% | 89.02% | 65.77% | 102,811 |
| Unchanged geometric rule on retrained C16 | .5 / .5 | 69.83% | 68.12% | 61.82% | 88.56% | 67.18% | 109,892 |
| Validation-tuned independent rule | .4 / .4 | 69.97% | **68.97%** | 64.01% | 85.36% | 71.90% | 156,189 |
| **Validation-selected paired hybrid** | **.4 / .7** | **70.08%** | 68.90% | **64.03%** | 85.32% | 71.95% | 156,864 |

First we transferred the original rule unchanged to the best expanded C16. At the same .5 threshold, the retrained network gained 2.45 percentage points on development-test and removed 37,157 false-road calls. The effect differed on the fresh scenes, where the same rule gained 0.98 points of IoU and **added** 10,008 false roads. Subsequent validation-only experiments included global and return-specific thresholds, close-echo borrowing, first-return context, and disabling geometry for either return. The primary paired combination maximized pooled validation IoU. A separate validation check kept the paired inputs and final thresholds fixed and disabled geometry. IoU went from 70.08% to 68.33%, and false-road calls rose from 389,746 to 444,244. [Frozen-rule and validation ablation](RETRAINED_EVALUATION.md) · [Paired validation](release/paired-validation.json) · [Development-test](release/paired-dev-test.json) · [Matched-threshold control](release/onnx-verification.json)

### Second echoes and distance

| R2 road IoU | Validation | Development-test | Fresh final |
|---|---:|---:|---:|
| Independent C16 | 14.49% | 0.52% | 1.54% |
| Selected paired hybrid | 31.16% | 16.80% | 6.34% |

Borrowing the R1 logit only at the same beam and within 1 m improved validation R2 IoU from 14.49% to 14.57% at the original threshold. The borrowing control took 9.06 ms archive-to-masks p95, with 968 MiB peak host RSS and 46 MiB peak GPU allocator reserve. Providing dense first-return context instead raised R2 IoU to 32.92% with geometry disabled and took 8.51 ms p95. [Borrowing-control timing](hybrid/performance-rtx-close-control.json) Pooled selection ultimately favored a higher R2 cutoff. On fresh R2 points, the selected hybrid detected 1,090 of 16,106 labeled road points and produced 1,077 false roads. Contextual C16 at .5 detected 1,933 and produced 3,203 false roads. The paired operating point retains the original R2 coordinate and still misses most labeled R2 road points. [Per-return evidence](release/paired-final.json)

| Final horizontal vehicle-frame range | Neural road IoU | Selected hybrid road IoU |
|---|---:|---:|
| Below 20 m | 68.96% | 71.69% |
| 20 to below 40 m | 35.93% | 40.07% |
| 40 to below 60 m | 21.36% | 24.41% |
| At least 60 m | 4.13% | 6.63% |

The pooled gain hides a scene reversal. Scene 373171… improved from 47.87% to 54.99%. Scene 632407… fell from 73.99% to 72.79%. Across both, car false-road calls fell from 4,360 to 3,627, curb errors rose from 15,329 to 17,143, and sidewalk errors rose from 39,172 to 74,434. A planar sidewalk can satisfy all the positive geometry tests. A validation-only experiment disabling positive geometric boosts reduced sidewalk errors at a cost in road recall. That diagnostic was kept outside final selection. [Final semantic and scene slices](release/paired-final.json) · [Sidewalk experiment](hybrid/retrained-sidewalk-ablation.json)

![Point-aligned road predictions and errors in the first validation frame](release/point-cloud.png)

## Workstation latency and memory

The RTX 5090 executed FP32 batch-one CNN inference, with CPU geometry on a Ryzen 7 9800X3D. Each worker warmed on four full frames and replayed 48 validation timestamps twice. Both echoes were serial. The prepared-frame timer includes input construction, transfers, both forward passes, geometry, fusion and gathering decisions for the original points. The second timer also includes warm-cache archive loading. File integrity checks and output serialization are outside both timers. The throughput column uses elapsed wall time for the replay. [Environment, stage timing and reproduction](PERFORMANCE.md)

| Method, 8 GiB allocator cap | Prepared p50 / p95 / p99 (ms) | Archive-to-masks p95 (ms) | Frames/s | Peak host RSS (MiB) |
|---|---:|---:|---:|---:|
| Independent neural | 3.40 / 4.09 / 4.19 | 6.74 | 160.49 | 960 |
| Contextual neural | 4.89 / 5.79 / 5.90 | 8.51 | 128.73 | 960 |
| Frozen rule, original connectivity | 303.16 / 335.29 / 340.20 | 337.51 | 3.42 | 988 |
| Frozen rule, indexed connectivity | 216.69 / 271.71 / 278.98 | 274.64 | 4.29 | 996 |
| Tuned independent rule | 218.60 / 272.41 / 276.37 | 275.19 | 4.29 | 993 |
| Selected paired hybrid | 216.32 / 270.63 / 272.27 | 273.61 | 4.32 | 1,000 |

Changing connectivity alone reduced the matched archive-to-masks p95 by 62.87 ms (18.6%). Checksums matched for every validation frame, including floating-point scores and binary masks. All capped paths had a PyTorch reserved peak of 46 MiB and a sampled process GPU usage of 636 MiB. The selected path peaked at 26.17 MiB of live PyTorch allocations. The 8 GiB limit applies to the CUDA caching allocator. Driver/library memory can lie outside it and two device snapshots can miss peaks. The 96-frame replay characterizes this workstation configuration. Jetson Orin Nano shares RAM between CPU and GPU and requires its own TensorRT, power and thermal measurements. [Baseline traces](hybrid/performance-rtx-baselines.json) · [Paired traces](hybrid/performance-rtx-paired.json)

![Validation accuracy and end-to-end latency for the measured implementations](release/accuracy-latency.png)

The independently tuned rule and paired hybrid have similar measured latency because both compute complete geometry on both physical returns. Their small timing difference is within the spread of the observed frame times. The simpler rule removes the contextual input construction. [Matched independent-rule trace](hybrid/performance-rtx-independent-tuned.json)

A longer, serial replay kept the same 8 GiB cap and repeated complete passes over the 48 validation frames. Independent C16 completed 20,736 frames in 120.2 s (172.49 frames/s), with archive-to-masks p50/p95/p99 of 5.65/6.75/7.06 ms. The paired hybrid completed 528 frames in 121.5 s (4.34 frames/s), at 217.49/272.19/274.97 ms. Its first and last 30-second p95 values were 273.52 and 271.86 ms. Median CPU geometry took 211.72 ms in a separate instrumented pass, while both CNN executions together took 0.86 ms. Accelerating the CNN alone would leave most of this implementation's latency in place. [Sustained replay](hybrid/performance-rtx-sustained.json) · [Stage attribution](hybrid/performance-rtx-stages.json)

## Historical reference points

The earlier pilot C16 and pilot hybrid scored 50.96% and 61.59% road IoU on the **development-test** scenes. The historical hybrid CPU-only replay reported 373.0 ms archive-to-masks p95 per two-return frame under its own output contract. The expanded C16 is a different checkpoint. Separately, the single-scene **ground** benchmark gave 70.94% ground IoU for voxel RANSAC/PCA and 89.81% for Patchwork++. That project's ground proxy includes IDs 20, 21 and 22, while the road score excludes or scores these classes differently. The ground study informs the choice of geometric comparator, and contributes no road-IoU measurement here. [Pilot replay](HYBRID_RESULTS.md) · [Historical CPU traces](hybrid/cpu-benchmark.json) · [Ground counts, protocol and source digest](release/historical-ground.json)

## Release assessment

The project is suitable for a reproducible workstation research portfolio with the checkpoint and licensed inputs available. The fresh accuracy tables use CPU PyTorch FP32. Repeating the frozen study on the RTX 5090 reproduced all four confusion counts for the primary hybrid, the tuned independent rule and both neural controls. For the unchanged geometric rule, CUDA counted one fewer true positive and one more false negative. [CUDA replay check](release/cuda-final-verification.json) CPU PyTorch and ONNX Runtime differed on **one decision in 6,804,846 validation points**, with maximum absolute fused-logit difference 0.0000172. The public paired predictor reproduced the selection evaluator's full confusion matrix. The repository suite passed 50 tests and 23 subtests, including pair identity, sparse or invalid geometry, checkpoint compatibility, point ordering, cohort substitution and indexed-connectivity parity. Rerun instructions pin the model, input identities, data preparation, selection, replay, figures and tests. [ONNX verification](release/onnx-verification.json) · [Reproduction guide](REPRODUCE.md)

For pooled road IoU, the independently tuned rule delivers nearly the same final result with a simpler input path. For sparse-return recovery, the paired method provides a measured benefit. For the lowest measured latency and fewest false roads on this final cohort, independent neural inference remains the strongest measured choice. An application needs its own error costs and deadline to choose among them. Physical sensor accuracy, sustained target latency, power and safe vehicle operation remain unverified. [Engineering decisions](ENGINEERING_DECISIONS.md) · [Interview preparation](INTERVIEW_PREPARATION.md)
