# Hybrid road inference

The hybrid predicts Waymo `road-v1` membership at every valid TOP pixel. RangeNet supplies semantic road log odds. A local RANSAC/PCA plane supplies shape evidence. The selected rule uses that evidence to correct the log odds and preserves the neural score when a plane fit fails. [Held-out test results](hybrid/test.json) · [Runtime rule](../../configs/hybrid/road-c16-rule.json)

## Run on one scan

From the repository root, use a prepared Waymo TOP return with calibrated, motion-compensated XYZ and the original four-channel C16 best checkpoint. The default path uses the checkpoint alone. The frozen configuration enables fusion. Both commands work with a label-free archive.

```bash
PY=.venv-ml/bin/python
CKPT=runs/road-c16/best.pt
"$PY" -m src.hybrid.predict --sample "$SAMPLE" --checkpoint "$CKPT" \
  --frozen configs/hybrid/road-c16-rule.json --output /tmp/hybrid.npz
"$PY" -m src.hybrid.predict --sample "$SAMPLE" --checkpoint "$CKPT" \
  --disable-fusion --output /tmp/ml-only.npz
```

The result carries segment, timestamp, laser, return index, original pixel indices, base logit/probability, fused logit/road score, inclusive binary decision, cutoff, policy, method, decision validity and geometric fit validity. `--disable-fusion` skips geometry, including when a freeze is supplied. The public `predict(runner, sample, ...)` accepts the existing batch-one runner interface. The CLI and measured run use PyTorch. The selected rule has no fitted weights file dependency. [Predictor](../../src/hybrid/predict.py)

## Evidence and point identity

Both branches consume the same full return before any supervision mask is applied. The CNN receives the checkpoint's organized four-channel XYZ/75 m and occupancy image. The adapter gathers logits from `[0, 0, row, col]` in the original strict row-major pixel order. Geometry uses the full vehicle-frame XYZ array, including unlabeled points. A sorted table of floor-grid keys and its inverse map each point back to its voxel, including repeated XYZ at distinct pixels. Only the evaluator and training target builder open semantic labels. Cached comparisons bind the archive digest, scan identity and exact pixel array on both sides. [Input contract](INTERFACES.md) · [Geometric extractor](../../src/hybrid/geometry.py) · [Cache checks](../../src/hybrid/cache.py)

| Field | Meaning and units | Missing value |
|---|---|---|
| `road_logit`, `road_probability` | Finite neural log odds and stable sigmoid in [0, 1] | Invalid logits raise an error |
| `normal`, `slope_deg` | PCA unit normal oriented toward +z, then +y/+x for vertical ties. Inclination is arccos of its z component in degrees | NaN |
| `surface_variation` | Smallest of three ascending consensus covariance eigenvalues divided by their sum. Eigenvalues have units m² and the ratio is dimensionless | NaN |
| `plane_distance_m` | Absolute orthogonal distance from the original point to the PCA-refined consensus plane, in m | NaN |
| `point_count`, `inlier_fraction` | Voxel occupancy and original RANSAC consensus count divided by occupancy | Occupancy always exists. Fraction is NaN on fit failure |
| `ground_flag`, `has_region`, `region_size` | Fit inclination under 10°, membership in a connected component of such voxels, component size in occupied voxels | False, false, zero |
| `height_residual_m`, `height_valid` | Signed point elevation relative to surrounding reference planes, in m, and independent availability flag | NaN, false |
| `fit_valid`, `geometry_confidence` | Nondegenerate PCA fit and deterministic reliability weight in [0, 1] | False, zero |

The measured geometry uses 0.5 m voxels, up to 32 three-point hypotheses per voxel, seed 42 and strict 0.1 m consensus distance. Small sets enumerate all triples when possible. PCA uses the winning consensus and rejects point-like and collinear support. The batched sampler differs from the legacy classifier's stochastic loop. For ascending eigenvalues $e_0,e_1,e_2$, consensus size $n$, occupancy $N$ and $[x]_0^1=\min(1,\max(0,x))$, fit reliability is

$$c=(n/N)\,((e_1-e_0)/e_2)\,[(n-2)/6]_0^1.$$

This quantity measures plane support and shape. A well-supported vertical wall can have high $c$. Connectivity uses the existing Chebyshev radius-two 3D voxel neighborhood. For height, a 2 m XY tile keeps the lowest plane evaluated at its center among ground-like fits with at least six inliers, fraction ≥0.7 and $c\ge0.05$. The query uses surrounding tiles, excluding its own. With at least three available tiles, predict their elevations at the query XY and take sorted index $\lfloor(k-1)/4\rfloor$ of the $k$ predictions. Signed residual is measured z minus this elevation. Missing neighbors and sparse returns reduce coverage.

## Fixed corrections

Let $z$ be the original neural logit. The corrected score is $\sigma(z+wq)$, so $wq$ multiplies the prior road odds by $\exp(wq)$. Use the following dimensionless quantities, each clipped to [0,1].

| Symbol | Definition |
|---|---|
| $S$ | (inclination in degrees − 10) / 35 |
| $D$ | (absolute plane distance in m − 0.10) / 0.30 |
| $H$ | (absolute neighboring height residual in m − 0.15) / 0.60. Zero if unavailable |
| $K$ | log(1 + region size) / log(33). Zero without region membership |
| $A$ | $(1-S)(1-D)$ |
| $B$ | $1_{\mathrm{height\ valid}} K (1-H)$ |

| Candidate | Additive evidence $q$ on a valid fit |
|---|---|
| Binary flag | +1 for ground-like and −1 otherwise |
| PCA surface | $c[0.25A-\max(S,D)]$ |
| Height and connectivity | $c[0.25B-H]$ |
| Combined rule | $c[0.25AB-\max(S,D,H)]$ |

All four corrections are zero on invalid fits. The positive term in the combined rule needs both local continuity and a neighboring height reference. Reliable tilt, distance or height departure can give negative evidence alone. This asymmetry limits the road boost on flat roofs and sidewalks. The fixed scales and the positive coefficient 0.25 are design hypotheses. Development validation selected $w=4$ and threshold 0.5 for the combined rule. [Fusion implementations](../../src/hybrid/fusion.py)

## Learned correction and model selection

The learned variant predicts $\sigma(z+\beta^T x)$. The 16 correction columns encode an intercept, clipped neural logit divided by 8, neural probability, tilt flag, three normal components, surface variation ×3, slope/90°, distance/0.4 m, inlier fraction, log-scaled occupancy, height availability, signed height/0.75 m, region membership and log-scaled region size. Continuous values saturate at their stated scales, and support counts saturate at 32. Every column is multiplied by $c$. Missing values are zero after masking. Regularized logistic fitting minimizes mean binary cross-entropy plus $0.01\|\beta\|^2/2$, with $z$ as a fixed offset. Ground membership and region membership coincide for this geometric baseline, so their individual fitted coefficients cannot be interpreted independently.

The base checkpoint used one pilot training scene and one selection scene. Seven *other* training scenes provide all 224 returns for fitting the residual. A seeded 3% Bernoulli sample of the point population supplied 435,278 non-road and 98,847 road targets. All 96 validation returns from three scenes were used for agreement analysis and selection, including the original base selection scene. All 64 test returns from two separate scenes were held out of hybrid development. Both returns from each timestamp stay together. The original/expanded neural workstream had already reported results on these test segments. The manifest, archive checksums, checkpoint and segment exposure ledger pin the inputs used here. [Cohort ledger](../../configs/hybrid/road-c16-cohort.json) · [Base checkpoint provenance](CURRENT_STATUS.md)

The evaluation builds the existing road target from original integer IDs. IDs 18 and 19 are positive, 0 and 20 are ignored, and other eligible IDs are negative. Agreement analysis uses the original ML cutoff of 0.5 before fitting or selecting any correction. All candidates, including ML-only, search thresholds 0.3, 0.4, 0.5, 0.6 and 0.7. Fixed methods also search weights 0, 0.5, 1, 2 and 4. The highest pooled validation road IoU wins. Within a fixed method, ties favor smaller weights then proximity to cutoff 0.5. Across methods the order on ties starts with ML-only. Coverage is 100% for the emitted road decisions. Offline rejection curves retain their original labeled-population denominators. [Experiment](../../src/hybrid/experiment.py) · [Evaluation statistics](../../src/hybrid/analysis.py)

## Reproduce the comparison

These Bash commands reuse the local, hash-pinned expanded manifest and its existing archives. Substitute its exact copy and the matching checkpoint on another machine. Use fresh development and test output directories. The evidence cache is reusable across runs with the same inputs and extractor.

```bash
PY=.venv-ml/bin/python
RUN=runs/hybrid-replay
MANIFEST=.cache/worktrees/road-generalization/.cache/expanded/manifest.json
CKPT=runs/road-c16/best.pt
INPUTS=(--manifest "$MANIFEST" --checkpoint "$CKPT")
CACHE=("${INPUTS[@]}" --cache "$RUN/cache")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -m src.hybrid.cache "${CACHE[@]}" --split val --workers 4
"$PY" -m src.hybrid.cache "${CACHE[@]}" --split fit --workers 4
"$PY" -m src.hybrid.experiment develop "${CACHE[@]}" --output "$RUN/dev"
FROZEN="$RUN/dev/frozen.json"
"$PY" -m src.hybrid.cache "${CACHE[@]}" --split test --frozen "$FROZEN" --workers 4
"$PY" -m src.hybrid.experiment test "${CACHE[@]}" --frozen "$FROZEN" --output "$RUN/test"
"$PY" -m src.hybrid.benchmark "${INPUTS[@]}" --frozen "$FROZEN" \
  --frames-per-segment 0 --warmup-frames 2 --repeats 2 --threads 1 \
  --methods ml binary pca height rule learned --output "$RUN/benchmark.json"
```

`dev/frozen.json` records all candidate settings, learned coefficients and inference-source hashes. Final scoring checks the freeze and evaluates only the chosen method and the two ML controls. The analysis writes summaries, per-scene and per-return confusion counts, calibration bins, retained coverage/error rates, semantic slices and qualitative plot inputs. To render any selected return, set `FIGURE_NPZ` to a file in `dev/figures/` or `test/figures/` and use a Python environment with NumPy and Matplotlib.

```bash
.venv-waymo/bin/python -m src.hybrid.analysis --input "$FIGURE_NPZ" \
  --output /tmp/hybrid-comparison.png --sample-id "$(basename "$FIGURE_NPZ" .npz)" \
  --method "Fixed hybrid"
```
