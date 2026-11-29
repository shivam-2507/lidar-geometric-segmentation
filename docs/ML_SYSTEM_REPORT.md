# Road segmentation: implementation, mathematics, and deployment

This document records the initial ML implementation. The subsequent verification covers the trained checkpoint, road metrics, ONNX agreement and RTX 5090 performance. [Eight-scene study](project/FINAL_REPORT.md) · [C16-100 results](project/C16_100_HYBRID_RESULTS.md)

## 1. Scope and status

This repository now contains a supervised road/non-road pipeline alongside the original geometric classifier. The intended workflow is local dataset preparation and RTX 5090 training, followed by batch-one TensorRT inference on an **8 GB Jetson Orin Nano**, replaying dataset scans. No physical LiDAR integration is required for this workflow. Colab remains available for the older geometric workflow but is not part of ML training or deployment.

The user selected the existing `road-v1` policy. It is preserved exactly: semantic IDs **18 and 19** are positive; **0 and 20** are ignored; all other accepted Waymo IDs, in the range 0–22, are negative. These are binary policy predictions, not original semantic IDs, a ground classifier, or a traversability guarantee. In particular, the historical policy includes ID 19 and ignores ID 20; this report does not redefine those choices.

The implementation is a small candidate architecture designed to be inexpensive to deploy. **It has not been shown to be the fastest architecture or to meet a task accuracy target.** No accuracy threshold, power mode, or latency requirement has been agreed. No real-data training, dataset download, or Jetson benchmark was performed during implementation. The local machine has no attached Jetson/RTX 5090. Model quality and target performance remain measurements to make using the commands below.

The local validation covers preprocessing, masking, split leakage, loss gradients, model reload, point-aligned inference, and PyTorch/ONNX numerical parity. Synthetic export probes demonstrate graph consistency, not learned accuracy. The existing calibrated Waymo parser and geometric classifier were not changed; real-frame SDK validation was not rerun.

## 2. Data contract and geometric preparation

### Component joins

`src/ml/prepare.py` consumes a JSON list of local component paths. It iterates labeled TOP frames, loading one unique matching row per required component through `matching_component_row()`:

| Components | Join keys |
|---|---|
| LiDAR, labels, TOP pixel poses | segment, frame timestamp, laser |
| Calibration | segment, laser |
| Vehicle pose | segment, frame timestamp |

Both TOP pixel poses and vehicle pose are mandatory in this preparation adapter. The existing `convert_waymo_frame()` performs calibrated conversion, rejects inconsistent joins, and preserves row-major valid-pixel order. No approximate XYZ decoder is used for training. The preparation script is deliberately offline and never fetches components.

For each return, the range mask is

\[
V_{r,c}=\mathbf{1}[R_{r,c}>0].
\]

Each valid pixel contributes one point. If valid pixels in row-major order are \(q_i=(r_i,c_i)\), the arrays `points[i]`, `pixel_indices[i]`, and `semantic_labels[i]` refer to the same measurement. Return 2 uses its own range mask and labels; the SDK uses return-1 TOP pixel poses for both returns. The two returns become separate samples. Replaying both therefore requires **two inferences per frame**, not one.

Conceptually, motion compensation applies homogeneous transforms:

\[
\tilde p_{vehicle,t_0}
=T_{world\leftarrow vehicle}(t_0)^{-1}
 T_{world\leftarrow vehicle}(t_{pixel})
 T_{vehicle\leftarrow sensor}\tilde p_{sensor}.
\]

The SDK handles beam inclinations, azimuth conventions, calibration, and pose details. XYZ is measured in meters in the vehicle frame at the frame timestamp. The repository delegates this geometry to the SDK rather than implementing a second approximation.

### Prepared archives

One uncompressed `.npz` archive contains one return: calibrated float32 `points[N,3]`, integer `pixel_indices[N,2]`, `shape[2]`, original integer `semantic_labels[N]`, `segment`, `timestamp`, `laser`, `return_index`, and `motion_compensated`. Uncompressed archives avoid decompression cost, although loading still allocates arrays and incurs storage overhead. Training and deployment do not import TensorFlow or the Waymo SDK.

`manifest.json` is a list of `{path, segment, split}` records. Relative paths resolve against the manifest's directory. `splits.py` rejects duplicate paths and any segment appearing in multiple splits. Both returns and every frame of a segment must stay together. `validate_data.py` additionally rejects duplicate frame/laser/return identities, incompatible dimensions, invalid ordering, incorrect segment metadata, invalid semantic IDs, and nonfinite coordinates.

There is no random frame split and no automatic download. For a labeled test set, reserve entire labeled segments: a Waymo split with no available labels cannot provide supervised evaluation. The archive validator checks consistency, not independent numerical correctness of SDK geometry.

## 3. Input representation and target construction

`preprocessing.prepare_input()` scatters points into a contiguous float32 tensor of shape `4 × H × W`. At valid pixels:

\[
X_{:,r_i,c_i}=\left[x_i/s,\;y_i/s,\;z_i/s,\;1\right],\qquad s=75\text{ meters by default}.
\]

All four channels are zero at invalid pixels. The last channel distinguishes missing range data from a valid point near the origin. XYZ is scaled but **not clipped**; 75 is a fixed unit scale, not an estimated mean or standard deviation. It is stored in the model configuration and checkpoint, so deployment uses the same scale. Intensity and elongation are omitted to keep the feature set small; whether adding them improves the accuracy/latency tradeoff is an experiment.

The scan shape is derived from an actual prepared archive using `src.ml.config`. The example `configs/waymo-road-small.json` describes 64 × 2650 scans; it is only an example. Different dimensions require a matching configuration and a new static engine. Input scans are never resized or cropped. Pixel indices must be unique, in bounds, and strictly increasing in row-major order. This protects the one-to-one mapping instead of resolving duplicates by silently overwriting points.

`targets.build_road_targets()` defines

\[
y_i=\begin{cases}
1&\ell_i\in\{18,19\},\\
-1&\ell_i\in\{0,20\},\\
0&\text{otherwise},
\end{cases}
\qquad M_i=\mathbf{1}[y_i\ne-1].
\]

`prepare_target()` scatters these values into an `H × W` target image initialized to -1. Consequently, both missing range pixels and excluded semantic labels contribute no loss or metric counts. Their geometry can still be visible as input context when they are valid points. This is intentional: the supervision mask excludes targets, not physical input observations. Inference requires no labels and returns predictions for every valid input point, including those whose reference semantic label is ignored.

## 4. CNN architecture and computation

`model.RangeNet` uses ordinary 2D convolutions, BatchNorm, ReLU, nearest-neighbor interpolation, and addition. Let the width multiplier be \(C\). The implementation is:

| Stage | Operation | Channels / spatial size |
|---|---|---|
| Stem | 3×3 convolution, stride 1; BN; ReLU | 4 → C, H × W |
| Encoder 1 | 3×3 convolution, stride 2; BN; ReLU | C → 2C, ceil(H/2) × ceil(W/2) |
| Encoder 2 | 3×3 stride 2 then 3×3 stride 1, each BN/ReLU | 2C → 4C → 4C, ceil(H/4) × ceil(W/4) |
| Reduction | 1×1 convolution | 4C → 2C |
| Skip merge | nearest resize to encoder-1 shape, then addition | 2C, half resolution |
| Decoder | 3×3 convolution; BN; ReLU | 2C → 2C |
| Head | 1×1 convolution, nearest resize to exact H × W | 2C → 1 logit |

Explicit resize sizes allow odd widths such as 2650 without requiring input padding or deleting pixels. Resizing intermediate features is different from resizing the input/target correspondence. The output always has the original shape, although neighboring output pixels can share a low-resolution logit. Fine road boundaries may therefore suffer. There is no full-resolution decoder, attention, k-nearest-neighbor search, custom CUDA operator, or pointwise Python loop in the learned runtime.

For a convolution, ignoring channel-index notation for clarity:

\[
Y_{o,r,c}=b_o+\sum_{i,u,v}W_{o,i,u,v}X_{i,sr+u-p,sc+v-p}.
\]

Zero padding is used. The horizontal seam is not circularly padded, so an azimuth seam can introduce boundary artifacts. Adding wraparound padding or a stronger decoder is a potential accuracy experiment, not an unmeasured default improvement.

A convolution's multiply-accumulate count is approximately

\[
\operatorname{MACs}=H_{out}W_{out}C_{out}C_{in}k_hk_w.
\]

Most feature computation is at half/quarter resolution. Width changes affect many terms quadratically. Actual parameter counts, including BatchNorm affine parameters, are:

| C | Parameters |
|---:|---:|
| 8 | 18,321 |
| 16 | 72,225 |
| 24 | 161,713 |

Fewer parameters do not prove lower latency: memory traffic, TensorRT tactics, launch overhead, and channel alignment matter. Standard convolutions were chosen as a straightforward TensorRT-supported baseline; depthwise convolution is not assumed faster without measurement.

Training BatchNorm computes normalized activations and maintains running statistics. In evaluation,

\[
BN(z)=\gamma\frac{z-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta.
\]

These fixed affine operations can be folded into convolution by the inference compiler. ReLU is \(\max(0,z)\). The checkpoint is switched to evaluation mode before validation, prediction, and export.

## 5. Objective, optimizer, and checkpointing

The network produces one logit \(z\) per pixel. Its road probability is

\[
p=\sigma(z)=\frac{1}{1+e^{-z}}.
\]

`train.masked_loss()` implements masked binary cross entropy using PyTorch's numerically stable `binary_cross_entropy_with_logits`:

\[
L=\frac{\sum_j M_j[\max(z_j,0)-z_jy_j+\log(1+e^{-|z_j|})]}{\max(1,\sum_jM_j)}.
\]

The target is clamped to zero before evaluating the per-element expression, then masked. Ignored pixels have exactly zero loss gradient. For usable pixels the logit derivative is \((\sigma(z)-y)/\sum M\). Entirely ignored batches are skipped before the forward pass, so they do not change BatchNorm running statistics or AdamW weights. The implementation fails on nonfinite loss/gradients and on a training epoch with no usable supervision.

The default optimizer is AdamW with learning rate 0.001 and decoupled weight decay 0.01. Its moments satisfy

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
\]

followed by bias correction and

\[
\theta_t=(1-\eta\lambda)\theta_{t-1}
-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
\]

PyTorch defaults supply the beta and epsilon values. Gradients are clipped to global L2 norm 5 after unscaling. There is no scheduler, class reweighting, learned normalization, or augmentation in this initial baseline. Imbalance must be assessed from the dataset rather than hidden by a guessed loss weighting.

Training defaults to BF16 autocast on CUDA; FP16 and full precision are also available. The loss evaluates in float32. FP16 uses a gradient scaler to reduce underflow risk; inference precision is independent of training autocast. The 5090 training environment must have a CUDA-enabled PyTorch build that supports Blackwell. Do not reuse the legacy TensorFlow/Waymo environment for training.

`last.pt` stores model weights, optimizer/scaler state, epoch, best validation road IoU, configuration, manifest hash, and PyTorch/DataLoader/CUDA RNG states. `--resume` continues at the next epoch and checks configuration and manifest identity. The same manifest bytes are required; this does not hash the contents of every archive. Resume does not promise bitwise reproducibility across different GPU kernels, workers, software versions, or changed training arguments. cuDNN benchmarking is enabled on CUDA for fixed-shape training speed. `run.json` records arguments and framework/device versions; `history.jsonl` records epoch loss and validation metrics. `last.pt` is replaced atomically. `best.pt` is selected using validation road IoU, never test performance. Validation must contain both positive and negative support.

## 6. Evaluation and point predictions

Thresholding avoids calculating sigmoid in deployment. For configured probability threshold \(\tau\):

\[
\hat y_i=\mathbf{1}\left[z_{r_i,c_i}\ge\log\frac{\tau}{1-\tau}\right].
\]

At the default \(\tau=0.5\), this is a comparison with zero. `point_predictions()` gathers pixels in the original point order and emits `uint8[N]`. Predictions have the same point count even when reference labels are unavailable or excluded from scoring.

`metrics.BinaryMetrics` accumulates a confusion matrix with target rows and prediction columns over the whole evaluation split. Masked pixels are removed first. With TN, FP, FN, and TP:

\[
IoU_{road}=\frac{TP}{TP+FP+FN},\quad
IoU_{nonroad}=\frac{TN}{TN+FP+FN},
\]
\[
Precision=\frac{TP}{TP+FP},\quad Recall=\frac{TP}{TP+FN},\quad
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}.
\]

Zero denominators return JSON `null`, not a misleading perfect score. Mean IoU averages defined class IoUs. Counts aggregate before ratios; this avoids averaging a nearly empty frame equally with a densely labeled frame. Evaluation reports sample and segment scope. Threshold/model-width tuning belongs on validation data; reserve test segments for the final comparison.

`evals.py` evaluates PyTorch checkpoints. `benchmark.py` evaluates TensorRT predictions as part of dataset replay and scores each unique archive once, regardless of the number of repeated timing iterations. Compare both reports to quantify FP16 accuracy changes on real data. An export probe alone cannot establish that precision conversion preserves semantic quality.

## 7. Export and Jetson runtime

`export.py` emits a static batch-one ONNX graph with float32 input `features[1,4,H,W]` and output `logits[1,1,H,W]`, using opset 17. The legacy exporter is selected explicitly (`dynamo=False`) to avoid depending on changing default export behavior. ONNX checking and CPU ONNX Runtime comparison against PyTorch run immediately on a deterministic random probe and an all-zero input. Tolerances are `rtol=1e-4, atol=1e-5`.

Export writes model metadata, a SHA-256 checksum, and a validation probe next to the ONNX file. A configuration-only export is explicitly marked `trained=false`; it is useful for early compatibility and latency checks, not accuracy. A checkpoint export is marked trained because it came from a checkpoint; the flag is provenance, not proof of convergence.

`tensorrt_runtime.py` deliberately targets **TensorRT 10.x with JetPack 6**. It rejects other major versions rather than silently using incompatible precision APIs. JetPack 6.2 packages CUDA 12.6 and TensorRT 10.3. Install software matching the actual Jetson image. The build takes place on the Nano, since engines are tied to the target GPU/runtime. Do not build an engine on the RTX 5090 and assume it is portable.

The default build enables FP16 internal tactics, retains float32 I/O, disables TF32 for the FP32 comparison path, and limits tactic workspace to 512 MiB. That workspace limit is **not** a total memory cap. Engine construction can need more RAM than steady-state inference. TensorRT can retain higher precision for some operations; FP16 mode is not a guarantee that every operation runs in half precision. INT8 is intentionally deferred until there is representative calibration data and a measured advantage.

`TensorRTRunner` uses PyCUDA rather than PyTorch:

1. Retain the CUDA primary context and deserialize the engine.
2. Verify the saved engine checksum, names, modes, dtypes, and static dimensions.
3. Allocate pinned host input/output buffers and GPU buffers once; bind tensor addresses once.
4. Fill the existing input buffer with vectorized preprocessing.
5. Enqueue one host-to-device copy, `execute_async_v3`, and one device-to-host logit copy on a single stream.
6. Synchronize, gather point predictions, and reuse buffers for the next call.

Returned logit arrays borrow the runner's reusable output memory. Consume/copy them before the next inference. The runner is synchronous, intended for one thread/context, and is explicitly closed to release resources. The CPU preprocessing path still creates some temporary NumPy arrays; there is no per-point Python loop or repeated GPU allocation in the learned path. GPU thresholding, fully GPU-resident input, CUDA graphs, and overlap/pipelining are possible later improvements if profiling justifies them.

The TensorRT build compares its probe output to saved PyTorch logits with `rtol=0.03, atol=0.003`. A passing result is recorded as `probe_passed=true`; a failure exits without that marker. The prediction/benchmark runner rejects artifacts without a passed probe. Evaluate the resulting engine on real held-out data before using its predictions.

## 8. Timing, memory, and optimization decisions

`benchmark.py` measures **batch size one** for at least the requested duration and iteration count and at least one traversal of the chosen split. Defaults are 20 warmups, 100 minimum iterations, and 120 seconds. It reports:

- Median, p95, and mean preprocessing + transfer + execution + synchronization + postprocessing latency.
- Archive loading time separately and total archive-to-prediction replay latency.
- Sustained replay samples/second, including loop and scoring overhead.
- First/last timing windows to expose warmup or throttling trends.
- Process lifetime peak RSS; sampled device usage; sampled peak system RAM and raw `tegrastats` telemetry when available.
- Requested provenance fields for actual power mode/JetPack, detected L4T/software versions, `nvpmodel -q`, and clock state.
- Held-out confusion counts and metrics, plus optional accuracy/latency gates.

The measured core starts with calibrated XYZ and pixel indices. It does **not** include raw Parquet decoding or SDK motion compensation, which happens offline in this dataset replay workflow. The separate replay measurement includes prepared archive I/O. Neither number is a physical sensor-to-actuator latency. A return sample is not a full dual-return frame. The benchmark does not change power mode or clocks.

Jetson CPU/GPU share physical RAM. Process RSS and sampled device/system usage overlap and must not be summed. Device usage includes other clients; system telemetry is sampled at 100 ms and may miss brief peaks. Raw telemetry is retained to inspect temperature, clocks, and memory behavior. RSS is a high-water mark for the process lifetime, including engine initialization; there is no claim of exact allocator-level peak GPU memory.

A practical experiment is to train/evaluate C=8, 16, and 24 under identical segment splits, then build FP16 and FP32 engines on the Nano and record the reports. Select the lowest measured p95 that meets a chosen validation road-IoU requirement. Without an agreed accuracy requirement, selecting the smallest network solely by speed would be an unsupported choice. The supplied C=16 is a starting candidate. The benchmark accepts `--min-road-iou` and `--max-p95-ms`; omitted gates remain `null` and failed gates exit with status 2.

## 9. Original geometric baseline

The geometric implementation remains intact. `voxelizer.py` assigns each point to

\[
v(p)=\lfloor p/h\rfloor,\qquad h=0.5\text{ m in the benchmark}.
\]

For each voxel, RANSAC samples three points, computes

\[
n=\frac{(p_2-p_1)\times(p_3-p_1)}{\|(p_2-p_1)\times(p_3-p_1)\|},
\]

and counts inliers satisfying \(|(p-p_1)\cdot n|<0.1\) m. Duplicate/collinear samples are skipped. The benchmark uses 100 iterations. The largest consensus set is refit with covariance:

\[
\bar p=\frac1N\sum_i p_i,\qquad
C=\frac1{N-1}\sum_i(p_i-\bar p)(p_i-\bar p)^T.
\]

The smallest-eigenvalue eigenvector minimizes summed squared orthogonal distances to the plane. Degenerate fits return no normal. A valid voxel is called ground when

\[
\arccos(|n_z|)<10^\circ.
\]

This sign-invariant orientation heuristic also accepts roofs and other horizontal surfaces; sparse/degenerate non-ground fallback does not prove obstacles. `VoxelUF` joins classified ground voxels within coordinate offsets -2…2 on all axes, excluding the zero offset, using union-find. This is a 124-neighbor cube adjacency, not a Euclidean ball or a semantic road-region algorithm.

The optional geometric benchmark includes voxel classification, region grouping, and mapping voxel flags back to the same input points. It scores against the same road policy and explicitly labels the conceptual mismatch. This is a useful timing/reference comparison, not an assertion that geometric ground labels equal road labels. RANSAC is stochastic; a fixed seed controls the sequence but repeated calls advance it. Existing per-voxel scans and Python loops may dominate runtime. They are preserved for profiling rather than replaced without evidence.

## 10. Validation evidence and remaining work

The focused local suite uses synthetic organized scans, including ignored labels, empty scans, duplicate/out-of-order/out-of-bounds pixels, nonfinite XYZ, odd image widths, split leakage, confusion aggregation, masked-loss derivatives, checkpoint reload, and random/zero ONNX parity. It does not train a model as a test. The test environment is isolated from the repository's geometric/Open3D environment.

Unvalidated on this machine: local Waymo preparation with actual components; dataset-wide label/geometry quality; RTX 5090 CUDA training and resume; TensorRT engine building, execution, numerical parity, and sustained performance on the 8 GB Nano. Those require the real data and hardware. The implementation does not provide fabricated accuracy, latency, FPS, or peak-memory results. Deployment instructions are in [ML_QUICKSTART.md](ML_QUICKSTART.md).

## References

- [NVIDIA JetPack 6.2 software versions](https://developer.nvidia.com/embedded/jetpack-sdk-62).
- [TensorRT 10 Python API: engine building, tensor addresses, and asynchronous execution](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/python-api-docs.html).
- [PyTorch ONNX export options](https://docs.pytorch.org/docs/stable/onnx.html).
- [PyTorch maintainers on RTX 5090 / CUDA 12.8+ support](https://discuss.pytorch.org/t/support-for-nvidia-rtx-5090-cuda-sm-120/223683/2).
- [Waymo calibrated LiDAR utilities](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/v2/perception/utils/lidar_utils.py).
