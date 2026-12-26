# Transferring the frozen geometric rule to the retrained C16

The transferred rule increased semantic road IoU from **65.67% to 68.12%** on two previously inspected development-test scenes. Precision rose from 79.03% to 82.45%. Recall rose from 79.53% to 79.67%. The frozen correction removed 43,624 false roads, introduced 6,467 false roads, recovered 5,636 missed roads and lost 4,360 true roads. The exact same default neural confusion counts were recorded in the earlier CPU study and reproduced in this RTX 5090 FP32 replay. [Paired counts, classes and slices](hybrid/retrained-frozen-evaluation.json)

## Cohort and methods

The expanded C16 had trained on eight scenes. Three separate scenes had already served checkpoint selection. Two additional scenes had previously served neural and geometric development-test evaluation. Each scene contributed 16 timestamps with both TOP returns, kept together. Selection in this experiment used only the three validation scenes. The two development-test scenes provide a matched historical comparison. Independent final-scene evaluation belongs to the release report. [Public evaluation index with exact archive digests](../../configs/hybrid/retrained-evaluation-cohort.json)

The transferred rule kept the pilot geometry, including 0.5 m voxel size, 32 hypotheses, 0.1 m consensus distance, 10° inclination cutoff, seed 42, weight 4 and neural probability threshold 0.5. Only the checkpoint changed. Failed fits contribute zero log-odds correction. On the two development-test scenes 603,276 labeled points had no fit. Their road IoU was 21.04% for both default neural and frozen fusion decisions. Changing the final threshold can change these decisions even when the geometric contribution stays zero. [Transferred configuration](../../configs/hybrid/retrained-c16-rule.json) · [Original geometry and equations](HYBRID_FUSION.md)

## Accuracy and false positives

Each metric pools integer confusion counts after dropping Waymo IDs 0 and 20. The positive IDs are road (18) and lane marker (19). IoU is TP / (TP + FP + FN). Each return uses its own original pixels and labels. Distances below use horizontal vehicle-frame radius in meters. The ablations cover four geometry weights and ten probability thresholds. Ties within a method favor smaller geometry weights and then the threshold closest to 0.5. The global rule maximizes pooled validation IoU across both returns. The return-specific rule maximizes IoU independently within each return. [Validation grid and freeze](hybrid/retrained-ablation-selection.json)

| Independent-input candidate | Validation IoU | Development-test IoU | Development-test R2 IoU | FP | TP |
|---|---:|---:|---:|---:|---:|
| Neural, threshold 0.5 | 68.50% | 65.67% | 0.52% | 189,186 | 712,927 |
| Transferred rule, threshold 0.5 | 69.83% | 68.12% | 0.60% | 152,029 | 714,203 |
| Global rule, threshold 0.4 | **69.97%** | **68.97%** | 1.43% | 202,114 | 757,691 |
| Return-specific rule, thresholds 0.4 / 0.2 | 69.79% | 68.21% | 10.13% | 221,884 | 762,742 |
| Neural, thresholds 0.5 / 0.2 | 68.26% | 64.33% | 8.26% | 219,939 | 718,178 |

FP and TP refer to all 5,269,252 eligible development-test points in both returns. All three hybrid rows selected or inherited the same weight 4, so the thresholds explain the differences between them. At probability threshold 0.4 the minimum accepted log odds fall from 0 to approximately −0.405. This admits borderline roads and more non-road points. Lowering the R2-only cutoff to 0.2 recovers additional sparse-return roads but sacrifices pooled IoU. The default transferred rule is the highest-precision hybrid in this table. The pooled-IoU optimum expresses a different operating preference. [Full ablation results](hybrid/retrained-ablation-evaluation.json)

The default rule raised IoU on each development-test scene, from 74.40% to 74.91% and from 51.35% to 55.91%. Two validation scenes improved, while the third fell from 70.94% to 70.63%. At radius below 20 m, development-test IoU increased from 71.58% to 74.61%. At 20–40 m it rose from 42.31% to 42.85%, at 40–60 m from 20.02% to 20.13%, and beyond 60 m it changed from 15.19% to 15.17%. Range, sampling density and scene contents vary together, so these slices alone cannot isolate a cause. [Disaggregated evidence](hybrid/retrained-frozen-evaluation.json)

## Curb, sidewalk and obstacle errors

At the original 0.5 cutoff, development-test false-road calls on vehicles and road users fell from 3,510 to 1,876 out of 560,392 points. Those on roadside objects fell from 88,055 to 60,823 out of 3,544,550. Vegetation accounted for 55,645 of the remaining false roads in that group. Curb false roads fell from 24,280 to 20,675 and sidewalk false roads rose from 30,957 to 32,122. The lower global cutoff of 0.4 raised curb and sidewalk errors to 26,170 and 47,561. [Semantic categories and denominators](hybrid/retrained-ablation-evaluation.json)

One diagnostic isolates the positive half of the geometry correction. A broad, flat sidewalk can satisfy all the surface tests and receive positive road evidence. We compared the original logit correction with a suppression-only score, computed as $z + 4\min(q,0)$ at threshold 0.5. The change removes every upward score adjustment while keeping downward adjustments. On validation, precision rose from 79.82% to 80.36%, recall fell from 84.81% to 84.31%, and pooled IoU changed from 69.83% to 69.90%. Sidewalk false roads fell from 72,958 to 66,789. The diagnostic was specified after the validation sidewalk failure was identified and excluded from final candidate selection. The compute path still requires the geometric features. [Validation diagnostic](hybrid/retrained-sidewalk-ablation.json)

The pooled sidewalk error hides a reversal by scene. At threshold 0.5 the transferred rule reduced sidewalk false roads in scene 102036… from 10,433 to 9,489 out of 57,894. In scene 957904… they rose from 58,685 to 63,469 out of 126,697. The third scene contained zero labeled sidewalk points. Suppression-only reduced the latter scene to 57,493. Curb errors fell on all three scenes with the original rule, though the middle scene changed by only three points. Scene composition and positive geometric boosts matter when interpreting an aggregate false-positive count. [Per-scene counts](hybrid/retrained-sidewalk-ablation.json)

## Replay

Use the four-channel checkpoint with SHA-256 `b585e9ad7772d22b393772285052bd873ddbe43369024d93c8bd5d85a07c7c73`. The point-score cache was produced with PyTorch 2.11.0+cu128, CUDA 12.8, cuDNN 9.19 and convolution TF32 disabled. Every point logit is FP32. Accuracy replay reads the saved score cache and recomputes the geometry. Latency measurement runs inference afresh.

These commands use the paths in the research checkout. For a relocated archive collection, copy the public evaluation index beside its `samples/` folder and set `MANIFEST` to that copy. The evaluator verifies all evaluation identities, roles, archive digests and point counts independent of path spelling. The full historical expanded manifest is also accepted. The required checkpoint and prepared Waymo input archives are user-provided data. The original expanded cohort preparation and training code lives at Git revision `b65aee83dd76ddfce0a2932562531848a291eb87` on `ml/road-generalization`.

```bash
PY=.venv-ml/bin/python
WORKTREE=.cache/worktrees/road-generalization
MANIFEST=$WORKTREE/.cache/expanded/manifest.json
CKPT=$WORKTREE/runs/expanded/base/best.pt
RUN=runs/retrained-replay
ARGS=(--checkpoint "$CKPT" --manifest "$MANIFEST" --logits "$RUN/logits")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -m src.hybrid.evaluation logits "${ARGS[@]}" --device cuda
"$PY" -m src.hybrid.evaluation frozen "${ARGS[@]}" --output "$RUN/frozen.json"
"$PY" -m src.hybrid.evaluation select "${ARGS[@]}" --output "$RUN/selection.json"
"$PY" -m src.hybrid.evaluation score "${ARGS[@]}" --selection "$RUN/selection.json" --output "$RUN/ablations.json"
"$PY" -m src.hybrid.evaluation sidewalk "${ARGS[@]}" --output "$RUN/sidewalk.json"
```

The evaluation checks source archive identities and digests before inference, the frozen rule's relationship to its pilot, and cached logit hashes before scoring. The CUDA step performs inference on input fields only. Threshold selection uses validation labels. For a genuine final evaluation, freeze candidate definitions and the new scene identities before inspecting their labels or scores. [Evaluator](../../src/hybrid/evaluation.py)
