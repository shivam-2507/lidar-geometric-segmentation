# LiDAR road segmentation architecture

The unit of comparison is one valid LiDAR point from one identified TOP return. Run each branch on the same motion-compensated vehicle-frame XYZ, then gather its output in the original point order. The supervised product today is binary semantic road under `road-v1`. Geometric ground membership is a separate output. Both can coexist on a roof, sidewalk or road scene without implying that a horizontal plane is drivable.

## Processing boundaries

```mermaid
flowchart TD
    W["Waymo v2 local components"] --> S["Python 3.10 Waymo SDK / TensorFlow on CPU"]
    S --> P["One calibrated return: XYZ, pixels, shape, identity"]
    S --> Y["Original semantic IDs for supervised use"]
    P --> G["NumPy voxel RANSAC + PCA / ground regions"]
    P --> R["Scatter scaled XYZ + valid bit to range image"]
    Y --> T["road-v1 supervision mask"]
    R --> M["RangeNet / workstation PyTorch"]
    T --> L["Masked training loss or evaluation"]
    M --> L
    M --> O["Checkpoint to static ONNX + numerical probe"]
    O --> J["Build FP16 TensorRT engine on Jetson"]
    R --> J
    J --> N["Gather logits at original valid pixels"]
    M --> N
    P -. planned .-> Q["Patchwork++ ground adapter"]
    G -. planned .-> F["Fixed road fusion, then optional adaptive routing"]
    N -. planned .-> F
    Q -. optional .-> F
    F -. planned .-> E["Paired point-level evaluation and full-frame replay"]
    T --> E
```

Offline, `src/ml/prepare.py` reads labeled TOP rows, joins calibration and poses, and writes one NPZ per return plus a relative-path manifest. The Colab helper also supports bounded GCP/Drive access. Production of the prepared representation is the only step here requiring Waymo conversion. Original semantic labels stay with the evaluation/training reader. The runtime requires only XYZ, identity, pixel positions and scan shape. The current replay loader reads all NPZ members, including labels when present.

| Path | Existing implementation to reuse | Boundary for subsequent work |
| --- | --- | --- |
| Calibration | `matching_component_row`, `convert_waymo_frame`, SDK joins and notebook validation | Reuse for reconstruction. A deployment sensor needs its own calibrated, organized scan adapter and motion convention. |
| Geometry | `voxel_classification`, `ransac_cov`, `plane_fit`, fresh `VoxelUF` per return | The voxel map stores one normal, centroid, inlier count and orientation flag per occupied cell. Build a point-index adapter and expose evidence validity before fusion. |
| Neural | `ModelConfig`, `prepare_input`, `RangeNet`, `point_predictions`, `TorchRunner` | Four input channels, one logit per image pixel and binary labels at valid pixels. Add a compatible point-logit output for fusion. |
| Training and scoring | `ScanDataset`, `masked_loss`, `build_road_targets`, `BinaryMetrics`, `src.ml.evals` | Keep `road-v1` frozen. Add provenance, per-return/segment error analysis and paired comparisons. |
| Deployment | `src.ml.export`, `TensorRTRunner`, `src.ml.predict`, `src.ml.benchmark` | Preserve batch-one static shape, checksums, probe and reusable buffers. Add full-frame clocks, stage traces and backends to the same replay protocol. |

The geometrical path computes signed integer voxel keys with floor division by the voxel edge length. Within each occupied voxel, RANSAC selects a consensus and PCA refits the plane. The baseline marks a voxel ground if the refined normal lies within 10 degrees of vertical, ignoring the normal's sign. Every point inherits the voxel flag, including points outside the consensus. Region grouping joins ground cells within two cells in each axis and currently has no effect on that flag. Masking all points once per voxel, random triplet loops and 124 neighbor lookups per ground voxel are CPU profiling candidates.

The trained C16 network takes `[1,4,64,2650]` at inference. It uses strided convolutions, a skip addition and nearest-neighbor upsampling to emit `[1,1,64,2650]` logits. Different fine-scale pixels can share a logit. Look for boundary errors on validation. Training uses PyTorch and AdamW on the workstation. TensorRT uses the exported graph, float32 input/output and target-selected internal precision. The runtime belongs to one calling thread and its output buffer is borrowed until the next inference.

## Planned branches and decisions

1. Preserve an identifiable frozen voxel baseline. Add Patchwork++ behind an adapter after pinning and verifying the chosen implementation, sensor origin/height, frame axes, expected units and its ability to return original point indices. A coordinate change for that library stays inside its adapter. Ambiguous duplicate XYZ coordinates preclude rejoining by nearest point.
2. Establish fixed fusion first. Always execute both branches, retain the ML logit and valid geometric evidence, and produce a road decision on the same points. Calibrate any conversion from geometry to road evidence on development segments. Use the ML result when geometry lacks a fit. Publish the rule and compare against ML-only including disagreement slices.
3. Optional adaptive fusion follows fixed-fusion measurement. A gate must skip a measured cost to claim a speedup. Masking logits after full-frame CNN execution still incurs the CNN cost. Record actual branch execution, coverage, fallback and worst-case latency. Freeze the gate before final replay.
4. Ground scoring requires an explicitly approved ground taxonomy or independent ground reference. The three-class target, abstention, traversability grid and C++ runtime described in the design draft are extensions. Each needs its own contract, validation and, where relevant, vehicle or sensor specification.

The target is the Jetson Orin Nano **8 GB**. The deployment LiDAR, input cadence, power mode, thermal conditions and required accuracy/latency still need agreement. Validate the existing checkpoint export and target runtime before committing workstation time to a larger training experiment. Sensor-specific speed or accuracy requires measurements from that sensor.

[Audit and evidence](CURRENT_STATUS.md) · [Shared interfaces](INTERFACES.md) · [Delivery sequence](IMPLEMENTATION_PLAN.md) · [Benchmark protocol](BENCHMARK_PROTOCOL.md)
