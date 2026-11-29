# **Project Design Report**

Version 1.0 · November 2026 · Proposed research and engineering project

# **EdgeGround: Adaptive Hybrid LiDAR Segmentation for Real-Time Edge Perception**

**Project objective:** Design, train, optimize and deploy a LiDAR perception system that combines geometric ground estimation with deep learning to identify road surfaces, distinguish ground from obstacles, and estimate traversability.

Training platform

**NVIDIA RTX 5090**

Deployment platform

**Jetson Orin Nano 8GB**

Primary dataset

**Waymo Open Dataset**

Core approach

**Adaptive Geometry + ML**

## **Executive summary**

The project addresses a central challenge in autonomous robotics: accurately identifying road and ground surfaces from LiDAR point clouds while operating within the computational and power constraints of embedded hardware.

Traditional algorithms such as RANSAC are computationally efficient but can struggle with complex road geometry. Deep learning models can learn richer semantic representations, but require more processing power and memory. This project investigates whether combining the two approaches can improve reliability without sacrificing real-time performance.

The system will be trained and evaluated using the Waymo Open Perception Dataset on an RTX 5090. An optimized C++/TensorRT implementation will then run on a Jetson Orin Nano 8GB. The final engineering contribution will be a reproducible comparison of geometric-only, neural-only, always-on hybrid, and adaptive hybrid systems.

The intended final deliverable is a standalone edge perception pipeline capable of generating segmented 3D point clouds and an optional traversability grid from recorded LiDAR data, together with measured accuracy, latency, memory usage, and power consumption.

**Project success is not defined by making the hybrid win at all costs.** It is defined by implementing and rigorously evaluating a reliable system, establishing which approach performs best under a documented edge-computing budget.

## **1. Goal and motivation**

### **1.1 Problem statement**

Autonomous vehicles and mobile robots must distinguish the surface they can potentially navigate from surrounding obstacles and terrain.

LiDAR provides accurate 3D geometric measurements, but the sensor does not directly identify whether a measured point represents pavement, a vehicle, a sidewalk, or another object.

A perception system must infer this information reliably, even when the environment contains irregular roads, slopes, curbs, parked vehicles, sparse returns, or partial occlusions.

### **1.2 Why existing approaches are insufficient**

| Method              | Strength                                          | Limitation                                         |
| ------------------- | ------------------------------------------------- | -------------------------------------------------- |
| RANSAC              | Simple, efficient plane estimation                | One global plane poorly represents complex terrain |
| Patchwork++         | Stronger local ground estimation                  | Does not directly predict semantic road classes    |
| Deep learning       | Learns semantic distinctions and complex patterns | Higher computation and memory demands              |
| Fixed hybrid fusion | Combines geometric and learned evidence           | Can add latency and propagate conflicting errors   |

The project investigates whether **adaptive fusion** can preserve the benefits of both geometry and learning while limiting unnecessary computation.

### **1.3 Research question**

> Can an uncertainty-aware geometric–neural segmentation system achieve a better balance of road/ground detection accuracy, reliability, and energy efficiency than standalone geometric and learned methods on an NVIDIA Jetson Orin Nano?

### **1.4 Primary engineering goals**

1. Develop accurate point-wise road and ground segmentation.
2. Establish reproducible RANSAC and Patchwork++ baselines.
3. Train a lightweight semantic segmentation network on the RTX 5090.
4. Develop a fusion algorithm that uses geometric evidence to refine predictions.
5. Investigate adaptive computation using uncertainty and region-specific confidence.
6. Deploy the full system on the Orin Nano using an optimized C++ inference stack.
7. Measure accuracy, throughput, end-to-end latency, memory consumption, and energy per scan.

### **1.5 Project scope**

**In scope:** LiDAR-only perception, supervised semantic segmentation, geometric ground estimation, hybrid fusion, offline benchmarking, recorded-data replay, and Jetson deployment.

**Optional extensions:** Traversability grid, learned fusion model, cross-dataset generalization, and a physical LiDAR sensor demonstration.

**Out of scope:** Full autonomous driving, vehicle motion planning, steering control, safety-certified obstacle avoidance, and sensor fusion with cameras.

## **2. Expected system output**

The primary output will be a semantic label and confidence value for each valid LiDAR point.

Example final point-cloud visualization

[RoboSense RS-Reference For Validation Of Perception Systems - RoboSense | Safer world, Smarter life](https://images.openai.com/static-rsc-4/T2zWodRHPFuYSbS_Etc1aTbjHHLDiALkpAoFX1nIBODh3gBLScvMRIkssC77TA-GF-NWsYTvIVO3NMEj4lfaT9X0IZRRMiAXOlWy1PODUsqEGq9cOt0B46UkOlQEnXvbiD4VAyL3ofqdfBSEvfxfAoB4mPvAud21y3Asz5CLEws?purpose=inline)

[robosense.ai](https://www.robosense.ai/en/news-show-1462?utm_source=chatgpt.com)

Road

Other ground

Non-ground

Unknown

Conceptual visual reference; actual outputs will be generated by the project model and assigned the legend above.

### **2.1 Output 1 — Three-class segmentation**

Each valid LiDAR point receives:

| Class        | Meaning                                                                |
| ------------ | ---------------------------------------------------------------------- |
| Road         | Road surface or lane marking                                           |
| Other ground | Sidewalk, walkable, or other labeled ground                            |
| Non-ground   | Vehicles, pedestrians, curbs, buildings, vegetation, and other objects |

An *unknown* state may be added during inference when confidence or supporting evidence is insufficient. It is a rejection state, not a fourth supervised Waymo class.

The initial Waymo label mapping will be documented and validated against the original 23-class taxonomy.

### **2.2 Output 2 — Geometric ground classification**

Alongside the semantic result, the system outputs:

- Ground versus non-ground prediction.
- Residual distance to the estimated ground surface.
- Geometric confidence.
- Local surface orientation or slope where valid.

This enables a fair ground-segmentation comparison against RANSAC and Patchwork++.

### **2.3 Output 3 — Experimental traversability map**

The optional final output will be a bird's-eye-view occupancy/traversability grid.

Each cell receives a status of *traversable candidate*, *blocked*, or *unknown*, based on observed surface geometry, predicted semantics, obstacle clearance, and a specified vehicle model.

This is a geometric feasibility estimate, not permission to drive or a safety-certified navigation decision.

### **2.4 Output 4 — Performance telemetry**

Every processed frame should have a structured record containing:

```
frame_id
sensor_timestamp
input_point_count
processing_timestamp
geometry_latency_ms
neural_latency_ms
fusion_latency_ms
end_to_end_latency_ms
queue_delay_ms
peak_memory_mb
power_watts
prediction_confidence
algorithm_selected
```

These measurements make it possible to characterize both accuracy and real-time behavior.

## **3. System architecture**

The complete system has two environments: an offline development workstation and the deployed edge device.

**Offline development — RTX 5090**

Waymo dataset ingestion and label generation

Geometric methods

RANSAC / Patchwork++

ML training

PyTorch / validation

Fusion development, checkpoint selection, ONNX export

Exported ONNX + configuration

**Edge deployment — Jetson Orin Nano 8GB**

Waymo scan replay → preprocessing

CPU

Geometry branch

GPU

TensorRT inference

Hybrid fusion and confidence estimation

Segmented point cloud + performance logs

### **3.1 Why use separate training and inference hardware?**

The RTX 5090 will run PyTorch training, augmentation, model selection, and large-scale evaluation. The Jetson will execute forward inference only.

Separating these workloads enables extensive experimentation without placing the training environment on a memory-constrained device.

The deployed TensorRT engine will be built on the Jetson using its supported toolchain rather than copying an engine compiled for the RTX 5090.

### **3.2 Dataset and input representation**

The Waymo Open Perception Dataset provides 3D semantic segmentation for 23 classes. The underlying driving segments are recorded at 10 Hz, while point-level semantic annotations are available at 2 Hz.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://waymo.com\&sz=32)

Waymo Open Dataset+1



The first implementation will use the top LiDAR. Its range image, calibration, valid-return mask, point features and point-to-label correspondence must be preserved.

For a range-image-based network, an initial input feature tensor might contain range, XYZ coordinates, intensity, elongation and a validity mask. These features must be normalized consistently across training and deployment.

Avoid arbitrary image resizing that breaks LiDAR geometry or label alignment.

## **4. Algorithm design**

### **4.1 Geometric branch**

The initial baseline will use plane-fitting RANSAC:

\\[ ax+by+cz+d=0 \\]

The algorithm estimates a ground plane, then classifies points according to distance from that plane.

Patchwork++ will provide a stronger, locally adaptive geometric baseline.

The geometric branch will output ground membership and, where meaningful, ground-distance residuals and confidence estimates.

### **4.2 Machine learning branch**

The primary model will be a lightweight range-image U-Net implemented in PyTorch.

The architecture consists of an encoder, decoder, skip connections and a three-class prediction head.

The network will learn semantic road and ground distinctions that cannot always be recovered using local geometry alone.

A stronger model such as SalsaNext can be added as an optional reference, but the initial priority is one accurate, efficient, deployable neural network.

### **4.3 Hybrid fusion**

The proposed fusion system operates on the predictions of the geometric and learned branches.

An illustrative fusion feature vector for point \\(i\\) is:

\\[ \mathbf{f}\_i = \left[ P_i^{road}, P_i^{ground}, P_i^{nonground}, d_i, s_i, c_i \right] \\]

Here, \\(P_i^{ground}\\) refers to the other-ground semantic class in the three-class output, \\(d_i\\) is an estimated ground residual, \\(s_i\\) is local slope, and \\(c_i\\) is geometric confidence.

The first fusion implementation will use interpretable rules. A subsequent learned fusion model may use a small MLP to combine these signals.

The system must not assume that geometric disagreement implies the neural network is wrong. For example, a steep road can legitimately be rejected by a global plane estimator.

### **4.4 Adaptive fusion**

The more ambitious contribution is to decide when geometry alone, ML alone, or both should be executed.

A practical initial strategy is to use a cheap geometric assessment as a first stage and invoke additional processing when a spatial region is ambiguous.

However, adaptive execution must save actual computational work. Choosing between RANSAC and ML after running both on the entire scan is *confidence-based fusion*, not computational adaptation.

Because a full range-image U-Net normally processes the whole image, true selective computation may require a separate design, such as region-based refinement, a small fallback model, or a frame-level decision policy. This will be implemented only after profiling establishes that the additional complexity is justified.

## **5. Training and model development**

Training will happen on the RTX 5090.

| Parameter            | Initial configuration                           |
| -------------------- | ----------------------------------------------- |
| Framework            | PyTorch                                         |
| Model                | Lightweight range-image U-Net                   |
| Input                | Waymo top-LiDAR features                        |
| Target classes       | Road, other ground, non-ground                  |
| Optimizer            | AdamW                                           |
| Loss                 | Weighted cross-entropy, with optional Dice term |
| Precision            | Mixed precision                                 |
| Validation           | Segment-separated held-out driving sequences    |
| Checkpoint selection | Road IoU, ground IoU and inference cost         |

These are starting configurations, not final hyperparameters.

Training will proceed through dataset validation, initial model convergence, class-imbalance analysis, hyperparameter experiments and checkpoint selection.

The trained network will be evaluated against Waymo ground truth before any fusion is applied.

**Training deliverables:** Reproducible configuration files, model checkpoints, loss curves, class-wise segmentation metrics, visualizations and ONNX exports.

## **6. Proposed system optimizations**

This is one of the most important engineering sections. Since no implementation or profiling results have been provided yet, the items below are **planned optimizations**, not improvements already achieved.

| Area         | Proposed optimization                   | Expected benefit             | How to validate                |
| ------------ | --------------------------------------- | ---------------------------- | ------------------------------ |
| Model        | Reduce channels or input resolution     | Lower inference cost         | Accuracy–latency sweep         |
| Precision    | TensorRT FP16                           | Faster GPU inference         | PyTorch vs. TensorRT           |
| Memory       | Reuse preallocated buffers              | Lower allocation overhead    | Peak memory, allocation counts |
| Transfers    | Minimize CPU↔GPU copies                 | Reduce transfer latency      | Timeline profiling             |
| Geometry     | Restrict candidate regions              | Lower RANSAC workload        | Timing and accuracy ablation   |
| Execution    | Parallel CPU geometry and GPU inference | Reduce critical-path latency | Serial vs. concurrent timing   |
| Fusion       | Confidence-guided selective processing  | Reduce average computation   | Accuracy, p95 latency, energy  |
| Runtime      | Bounded input queues                    | Avoid uncontrolled backlog   | Sustained 10 Hz replay         |
| Quantization | Optional calibrated INT8                | Potential further speedup    | Latency vs. IoU degradation    |

### **6.1 Optimization workflow**

Every optimization should follow the same process:

1. Measure the unoptimized system.
2. Identify the dominant bottleneck.
3. Make one targeted change.
4. Re-run the same benchmark.
5. Record the performance difference and accuracy impact.
6. Retain the optimization only if the tradeoff is justified.

This produces an evidence-based engineering story.

### **6.2 Latency budget**

The initial objective is to process the recorded 10 Hz LiDAR stream without accumulating an unbounded backlog.

Illustrative end-to-end latency budget

Input + preprocessing

15 ms

Geometric estimation

20 ms

Neural inference

35 ms

Fusion + output

15 ms

**Illustrative serial total**

## **85 ms**

Planning allocation only; these numbers are not measurements. Concurrency may reduce critical-path time but can introduce resource contention.

The system should record both processing time and total scan age, including queue delays.

### **6.3 Energy efficiency**

For steady-state operation, report energy per processed scan:

\\[ E\_{\text{scan}} = \frac{\text{Average measured power (W)}} {\text{Processed scans per second}} \\]

For example, a hypothetical 15 W measured device operating at 10 scans/s consumes 1.5 joules per scan. This is an arithmetic illustration, not a Jetson measurement.

Use the same power-measurement boundary for all algorithms. For a rigorous comparison, distinguish module power readings from whole-device wall power.

NVIDIA's supported Super configuration provides up to 67 sparse INT8 TOPS and configurable power operation up to 25 W, although actual performance will depend on the installed software, clocks, model and workload.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

User Guide+1



## **7. Experimental evaluation**

The evaluation will test whether the hybrid system improves the accuracy–latency–energy tradeoff.

### **7.1 Systems under comparison**

| System          | Purpose                                           |
| --------------- | ------------------------------------------------- |
| RANSAC          | Simple global geometric baseline                  |
| Patchwork++     | Strong geometric baseline                         |
| ML-only         | Learned semantic segmentation baseline            |
| Fixed hybrid    | Determine if geometry improves ML predictions     |
| Adaptive hybrid | Determine if selective processing saves resources |

### **7.2 Accuracy metrics**

Ground segmentation is the common evaluation target for all systems.

\\[ IoU\_{\text{ground}} = \frac{TP}{TP+FP+FN} \\]

Road semantic IoU will be measured only for systems that produce road predictions, primarily ML-only and hybrid.

Report road precision, recall, IoU, ground IoU, class-wise F1, and segmentation errors near obstacles and curbs.

A particularly important failure metric is the **false-ground rate on non-ground points**. This measures cases where obstacles are incorrectly classified as part of the ground.

### **7.3 Reliability and robustness tests**

The validation set should include:

- Flat roads and straight segments.
- Inclines and changing road elevation.
- Intersections and curved roads.
- Curbs and road boundaries.
- Parked vehicles and roadside objects.
- Sparse returns and partial occlusion.
- Differences in distance from the LiDAR.

Use scene-level or segment-level stratification where possible, and report the number of evaluated samples in each category.

### **7.4 Embedded performance metrics**

Report p50, p95 and p99 end-to-end latency; sustained throughput; maximum queue depth; peak memory; average power; and energy per scan.

A 30-minute sustained replay test should check for memory growth, dropped frames, thermal throttling and timing instability.

### **7.5 Ablation experiments**

To isolate contributions, measure the network alone, the network with geometric corrections, the network with Patchwork++-derived information, and any adaptive variants.

Run all experiments on the same held-out scenes. If a difference is small, report uncertainty or confidence intervals rather than declaring a winner based on a single score.

## **8. Expected results and success criteria**

The following are **project targets**, not predicted results or guarantees.

| Metric               | Minimum viable target                                   | Stretch target                                                  |
| -------------------- | ------------------------------------------------------- | --------------------------------------------------------------- |
| Accuracy             | Match or improve a reasonable geometric ground baseline | Demonstrate significant hybrid improvements in difficult scenes |
| Road IoU             | Establish a reliable learned baseline                   | Improve road IoU without large latency penalty                  |
| Sustained processing | 10 scans/s                                              | 20 scans/s processing capacity                                  |
| End-to-end latency   | Under 100 ms p95                                        | Under 50 ms p95                                                 |
| Memory               | Stable within Jetson 8 GB                               | Additional headroom for integration                             |
| Fusion value         | Quantified cost and effect                              | Better accuracy–energy Pareto point                             |
| Stability            | Repeatable short runs                                   | 30-minute sustained replay                                      |
| Reproducibility      | Scripted evaluation                                     | Full setup and benchmark reproduction                           |

The 20 scans/s stretch target refers to processing capacity under accelerated replay; it does not imply that Waymo's original LiDAR sensor stream was captured at 20 Hz.

### **What a successful outcome could show**

**Outcome A — Hybrid wins:** Geometry helps recover failure cases in the learned model, improving relevant segmentation metrics with acceptable additional latency.

**Outcome B — Adaptive hybrid wins:** The system preserves most of the best segmentation accuracy while using less energy or computation than always-on fusion.

**Outcome C — ML alone wins:** Geometry adds complexity without enough accuracy gain. The correct engineering conclusion may be to deploy the simpler model.

All three outcomes are valid if the experiments are sound.

## **9. Project risks and mitigations**

| Risk                                                              | Mitigation                                                                |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------- |
| RANSAC ground and Waymo road labels represent different concepts  | Use separate semantic-road and geometric-ground evaluations               |
| Waymo labels do not provide universal traversability ground truth | Make traversability an explicitly defined, separately validated extension |
| Range-image reprojection introduces alignment errors              | Test point indices and mapping against known labeled scans                |
| GPU model is too slow on Jetson                                   | Deploy a smaller model, reduce resolution carefully, use FP16             |
| Hybrid costs more than it improves                                | Run ablations and retain an ML-only fallback                              |
| Adaptive processing introduces unpredictable latency              | Measure worst-case execution, bound queues, and define fallback behavior  |
| High benchmark performance does not generalize                    | Use unseen segments and optionally a second dataset                       |
| Display rendering distorts latency measurements                   | Measure perception separately from visualization                          |

The final report should disclose these limitations rather than hiding them.

## **10. Implementation roadmap**

Week 1

**Dataset and ground truth**

Implement Waymo loaders, semantic label mapping, visualization and segment-based train/test splits.

Deliverable: Validated data pipeline

Week 2

**Geometric algorithms**

Implement RANSAC and Patchwork++, tune on validation data and evaluate ground segmentation.

Deliverable: Geometric baseline report

Weeks 3–4

**ML development**

Train U-Net on RTX 5090, validate road/ground predictions and export an ONNX model.

Deliverable: Trained model and accuracy report

Week 5

**Fusion and ablations**

Implement fixed hybrid fusion, investigate geometric confidence and compare against ML-only.

Deliverable: Hybrid experiment results

Week 6

**Jetson deployment**

Implement C++ preprocessing, TensorRT inference, geometry and fusion on Orin Nano.

Deliverable: Standalone edge application

Week 7

**Embedded optimization**

Profile bottlenecks, improve memory management and concurrency, investigate selective computation.

Deliverable: Before/after performance results

Week 8

**Final evaluation and publication**

Run sustained benchmarks, finalize experiments, prepare technical report and record demonstration.

Deliverable: Public portfolio release

Eight weeks is an ambitious target. If the project runs longer, prioritize benchmarking and deployment over adding more architectures.

## **11. Final deliverables**

The project should end with four completed artifacts.

**Open-source implementation**

A documented repository containing the Waymo preprocessing pipeline, geometric methods, training scripts, fusion algorithms, C++ Jetson runtime, automated tests, and reproducible benchmark configurations.

**Hardware demonstration**

A Jetson Orin Nano running the perception pipeline independently, replaying Waymo LiDAR scans at recorded cadence and producing labeled 3D point clouds with measured performance.

**Quantitative benchmark**

A comparative accuracy, latency, power and memory study of RANSAC, Patchwork++, ML-only, fixed hybrid and adaptive hybrid methods, including ablations and failure cases.

**Final technical report and portfolio presentation**

A research-style write-up with system architecture, mathematical methodology, measured optimizations, experimental results, limitations and a short demonstration video.

## **12. Project completion criteria**

The project is considered technically complete when:

- The three-class model has been trained and evaluated using correctly aligned Waymo labels.
- RANSAC, Patchwork++ and ML-only benchmarks are reproducible.
- A hybrid approach has been implemented, evaluated and compared against simpler alternatives.
- The Jetson independently processes recorded LiDAR scans using a documented inference pipeline.
- Accuracy, end-to-end latency, memory and power have been measured on actual hardware.
- The final architecture has been justified using experimental evidence.
- The repository and final report clearly distinguish measured findings from unvalidated assumptions.

## **13. Conclusion**

EdgeGround will investigate the intersection of classical geometric perception, deep learning and embedded systems engineering.

Its primary contribution is a complete, reproducible study of how different LiDAR segmentation methods perform under the accuracy, latency and energy constraints of the Jetson Orin Nano 8GB.

Training on the RTX 5090 enables extensive algorithm development, while deployment on the Jetson creates a realistic constraint for model architecture and runtime design.

The hybrid approach offers an opportunity to improve segmentation reliability through geometric evidence and uncertainty-aware computation. However, that improvement remains a hypothesis to be tested.

The intended result is **a technically rigorous, self-contained robotics perception system**, supported by real hardware measurements, quantitative comparisons, and well-documented design decisions.

## **References and implementation resources**

The most useful starting references for the project are:

- [Waymo Open Perception Dataset](https://waymo.com/open/data/perception/?utm_source=chatgpt.com) — official dataset documentation, label taxonomy and sensor representations.
- [Waymo Open Dataset repository](https://github.com/waymo-research/waymo-open-dataset?utm_source=chatgpt.com) — data access and processing examples.
- [Patchwork++ (IROS 2022)](https://arxiv.org/abs/2207.11919?utm_source=chatgpt.com) — robust geometric ground segmentation.
- [SalsaNext](https://arxiv.org/abs/2003.03653?utm_source=chatgpt.com) — LiDAR range-image semantic segmentation reference.
- [NVIDIA Jetson Orin Nano documentation](https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/index.html?utm_source=chatgpt.com) — hardware and deployment setup.
- [NVIDIA TensorRT documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/?utm_source=chatgpt.com) — optimized neural network inference.

## **What the final result should communicate**

For a robotics engineering portfolio, the final presentation should be able to answer four questions clearly:

**What did you build?** A complete hybrid LiDAR perception system, from offline model training to embedded inference.

**What engineering problem did you solve?** The accuracy, latency and energy tradeoff between geometric and learning-based segmentation.

**What did you optimize?** Specific measured bottlenecks in model inference, data processing, memory management or adaptive computation.

**What improved?** Quantified segmentation quality, runtime performance, or resource efficiency relative to appropriate baselines.

That's the evidence that would make this project particularly compelling for robotics perception, autonomy and research-engineering applications.