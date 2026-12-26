# Defending the LiDAR road segmentation design

Practice deriving the plane normal, the logit correction and the paired confusion counts on a whiteboard. Then explain one case where each behaves poorly. The [algorithm walkthrough](ALGORITHM_EXPLANATIONS.md) traces an actual car point misclassified by the CNN, and the [technical report](FINAL_REPORT.md) contains the current comparisons.

## Sensor geometry and labels

**1. What output does this system produce, and what would a planner still need?**

It emits one road-v1 binary decision per valid TOP LiDAR return point. Road and lane-marker labels are positive. The plane normal estimates local orientation, which can help the road decision. A planner still needs obstacle occupancy, clearance, kinematics and the uncertainty of unobserved space to reason about traversability. Consider two equally horizontal surfaces at road level and car-roof level. They can have the same normal and entirely different implications for a vehicle. [Target policy](../../src/ml/targets.py) · [Point outputs](../../src/hybrid/predict.py)

**2. Why are two sensor poses involved in one scan?**

The rotating sensor acquires different rays at different times. Compose the per-pixel vehicle-to-world transform with the inverse world-from-vehicle transform at the reference timestamp. For a static object, all transformed measurements then refer to the same vehicle frame. Relative translation of 0.1 m while acquiring a scan is already the size of the RANSAC inlier tolerance. The SDK also uses the sensor extrinsic and calibrated inclinations. With neither pose supplied the parser permits calibrated geometry, but the prepared benchmark requires motion-compensated inputs. [Parser and key checks](../../src/data_parser.py) · [Prepared data writer](../../src/ml/prepare.py)

**3. How do you prove that point 37 still has label 37 after reordering voxels?**

Each return supplies an ordered list of unique valid pixel indices. Check segment, time, laser, return and strict row-major ordering, then keep the inverse voxel index for every original row. Geometry maps cell values through that inverse. The CNN gathers at the original pixels. The cache checks the source digest and exact ordered pixel array. Nearest-XYZ matching is ambiguous when two rays yield identical coordinates. A test can deliberately duplicate coordinates while preserving distinct row identities. [Input validator](../../src/ml/preprocessing.py) · [Cache validation](../../src/hybrid/cache.py) · [Geometry tests](../../tests/test_hybrid_geometry.py)

**4. Why can the inputs contain measurements whose labels are ignored?**

The sensor observed a physical surface even if the annotation is undefined or outside the chosen target. The observation can provide spatial context. The target mask excludes its loss gradient and confusion count. Turning label 0 into non-road supplies false negative-class supervision. Turning an ignored point into an empty pixel destroys context. [Target policy](../../src/ml/targets.py) · [Masked loss](../../src/ml/train.py)

**5. Why can two returns at one beam have different labels?**

Each echo has its own measured range and impact point. An early echo can come from branches and a later echo from pavement or a different object. Shared ray coordinates and beam timing allow alignment, while assigning the same class to both can propagate an occluder's label. Report counts for each return and keep both returns from a timestamp in the same split. [Waymo return data model](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/dataset.proto) · [Paired inference](../../src/hybrid/paired_return.py)

## Geometric estimation

**6. Why does RANSAC need three points for this model?**

Two independent difference vectors in 3D determine a plane tangent space. Their cross product is perpendicular to it. With points on a line the cross product is zero. Randomly choosing distinct indices alone cannot prevent this because distinct indices can have the same XYZ. The code checks the cross-product magnitude relative to the product of the difference-vector lengths, then normalizes it before measuring distances in meters. [Plane fitting](../../src/hybrid/geometry.py)

**7. What does the RANSAC iteration count buy you?**

For eight inliers among ten points, 56 of 120 possible distinct triples are all-inlier. With independent draws, the chance of never sampling one after $J$ trials is $(1-56/120)^J$. More trials raise the chance of finding a supported plane at the cost of more point–plane comparisons. The hybrid enumerates all triples in small cells and caps larger cells at the ledger's 32 samples. The winning plane can still represent a real vehicle panel. [Triplet sampler](../../src/hybrid/geometry.py) · [Frozen geometry settings](../../configs/hybrid/road-c16-cohort.json)

**8. Derive the PCA normal and explain the units of its eigenvalues.**

Let $X$ contain centered XYZ rows in meters and $C=X^TX/(k-1)$. For a unit normal $n$, $\|Xn\|^2=(k-1)n^TCn$ is squared orthogonal fitting error. In an orthonormal eigenbasis this quadratic form is a weighted sum of eigenvalues with nonnegative weights summing to one. Its minimum occurs at an eigenvector of the smallest eigenvalue. The eigenvalues have units of m². For an exact horizontal square, the smallest is zero and the corresponding direction is vertical. [PCA refinement](../../src/hybrid/geometry.py)

**9. Why does a small smallest eigenvalue alone fail as a quality check?**

A line has two zero eigenvalues and no unique plane normal. Check that the second-smallest eigenvalue is appreciable relative to the largest. Beyond rank, a sample of three points can fit a perfect plane by construction. The evidence weight also discounts small consensus counts, low inlier fractions and poorly separated eigenvalues. A repeated-point fixture should produce zero confidence and preserve the neural score. [Geometry extractor](../../src/hybrid/geometry.py) · [Invalid-fit fusion tests](../../tests/test_hybrid_fusion.py)

**10. Are tilt and height redundant?**

Tilt measures orientation. Height compares a point to lower supported planes from surrounding XY tiles. Lifting a horizontal plane by 1.5 m preserves its normal and tilt. Its height residual can change by 1.5 m if neighboring pavement anchors remain. Steep but genuine roads challenge the vertical-axis assumption, and missing neighboring tiles can remove the height reference entirely. [Neighbor height estimator](../../src/hybrid/geometry.py)

**11. What exactly is one connected region?**

It is a connected component of ground-like voxels using a Chebyshev neighborhood of radius two in 3D integer cell coordinates. Diagonal steps and a one-cell gap can connect. Cells A and C can end up in the same component through B even if they are too far apart to connect directly. Region size counts occupied cells, and a single erroneous bridge can merge a sidewalk and road. [Region grouping](../../src/region_growing.py)

**12. Which geometric method performed best on ground, and how should an engineer read that number?**

On one development scene, Patchwork++ reached 89.81% ground IoU versus 70.94% for voxel RANSAC/PCA. It also raised the obstacle false-ground rate from 9.20% to 16.75%. Its ring-and-sector patches and iterative local fits recover more ground while accepting more curb and obstacle points. The reference counts sidewalks as ground and the road target counts them as negative. Cite the one-scene ground experiment and its distinct policy whenever using these numbers. [Ground experiment provenance and equations](ALGORITHM_EXPLANATIONS.md#compare-patchwork-on-the-ground-task) · [Patchwork++ paper](https://arxiv.org/abs/2207.11919)

## Neural segmentation and fusion

**13. Why use a 2D CNN for 3D points?**

The sensor already provides an ordered angular grid and a direct index per observation. This gives the model regular tensors and standard convolution kernels with fixed shapes. Neighbors in the image are adjacent rays and can be far apart in 3D at a building edge. The network must learn that distinction from XYZ context. A point-based alternative could use metric neighborhoods but would also need a spatial search. [Input scatter](../../src/ml/preprocessing.py) · [RangeNet C16 implementation](../../src/ml/model.py)

**14. Where can the network lose narrow curbs?**

The decoder makes one logit per half-resolution feature location. Nearest interpolation repeats those logits at full resolution. A curb and neighboring road pixel can share an output value even though they have distinct original indices and labels. A stronger decoder, higher-resolution skip or geometric correction could help, at different computational costs. An improvement claim requires measuring curb errors and road recall together. [Decoder and head](../../src/ml/model.py) · [Per-class breakdown](hybrid/test.json)

**15. Why keep the validity channel when empty XYZs are filled with zero?**

A dense convolution otherwise sees a zero vector for both missing data and a valid observation at the coordinate origin. More broadly, a sparsely populated neighborhood should carry different evidence than a measured flat neighborhood. The fourth channel explicitly encodes which rays have a measurement, including when one or more XYZ channels happen to be zero. [`prepare_input`](../../src/ml/preprocessing.py)

**16. What determines the direction of a masked BCE update?**

For a supervised target $y$ the derivative of binary cross-entropy with respect to a logit is $\sigma(z)-y$, scaled by the number of supervised pixels. At zero logit, a road target gives −0.5 before averaging, so descending the loss increases its logit. Ignored targets contribute zero. Strong positive weighting changes the relative penalty on missed road. In the archived expanded runs it raised validation recall to 94.28% but reduced precision to 64.58% and IoU to 62.14%. [Loss](../../src/ml/train.py) · [Archived comparison context](ALGORITHM_EXPLANATIONS.md#predict-semantic-road-with-the-c16-network)

**17. Why add geometry to logits?**

Adding $wq$ to a logit multiplies the road odds by $e^{wq}$. It gives an explicit identity fallback at $q=0$ and a bound on the maximum possible decision change. At $w=4$ and $q=-0.5$, odds shrink by a factor $e^{-2}\approx0.135$. The rule coefficients are engineering priors selected on validation. Treating this factor as a measured likelihood ratio would require a separate probabilistic derivation. [`rule_evidence` and `fused_logits`](../../src/hybrid/fusion.py)

**18. Why can high fit confidence reduce the road probability?**

Confidence weights the reliability of the surface measurements. A densely observed, steep car side can have a well-separated eigenvalue and high inlier fraction. In the worked car example the confidence is 0.819, the tilt is 69.35°, and absent neighboring height prevents a positive height bonus. Geometry changes a mildly positive neural logit from 0.093 to −3.184. [Worked scan point](ALGORITHM_EXPLANATIONS.md#combine-road-logits-with-surface-evidence)

**19. Would a hard ground veto remove more errors?**

It would suppress roads too. In the pilot validation data, 688,690 eligible points were predicted road by the CNN and flagged non-ground by geometry, including 318,513 true roads. A veto would lose every one of those true positives. Many reflect slopes, low support or geometric/semantic differences. The continuous rule can leave a CNN decision intact when evidence is weak. [Agreement counts](hybrid/validation.json)

**20. Why is the pilot fusion gain insufficient evidence for the retrained C16?**

The correction flips a decision only when the original logit is close enough to the cutoff and the geometric term has the right sign and magnitude. Retraining changes which points occupy that interval. The pilot had 465,689 false road calls on the two inspected scenes. The retrained base had 189,186 at the same cutoff, leaving different opportunities for correction. Replay the unchanged rule first, then choose any new settings on validation. [Paired pilot results](hybrid/test.json) · [Retrained checkpoint study](FINAL_REPORT.md)

**21. How can you use the other echo without changing the number of input channels?**

Build the second CNN input from the first-return image and overwrite any valid second-return pixel with its measured XYZ and occupancy. Gather the outputs only at second-return pixels. A neighboring empty second-return ray may now contribute useful first-echo context. Across a depth discontinuity the background context may refer to another surface. A simpler control borrows the first-return logit only for shared beams whose 3D points lie within 1 m. Test against independent inference on the same checkpoint, then measure both pooled and return-specific errors. [Context and close-echo implementations](../../src/hybrid/paired_return.py)

## Numerical computation, measurement and experimental design

**22. Why compare logits directly, and what is a threshold boundary test?**

The sigmoid is monotone, so comparing a logit to $a=\log[\tau/(1-\tau)]$ gives the same mathematical decision. The code includes equality. A float32 cutoff can land on the opposite side of a value compared with a float64 threshold during a sweep. Test a score exactly at the deployment cutoff and the adjacent representable floats, then compare the scoring sweep with the inference function. [Grid cutoff handling](../../src/hybrid/experiment.py) · [Fusion tests](../../tests/test_hybrid_fusion.py)

**23. Which metric exposes the second-return failure, and why does pooling hide it?**

Use road IoU and recall for each return with positive and negative support counts. On the two development-test scenes the retrained independent CNN recovered only 181 of 26,601 true road points at the 0.5 cutoff. Pooled IoU was 65.67% because the dense first return supplies most eligible road points. Accuracy on a mostly non-road return can be high even if recall is almost zero. [Stratified evaluation](FINAL_REPORT.md)

**24. How do you tell whether a precision gain cost too many genuine roads?**

Count removals and additions separately on positive and negative ground truth. Then compute $TP/(TP+FP+FN)$ using all eligible points. The pilot rule removed 242,658 false roads and added 6,184. It recovered 7,615 missed roads and lost 8,493 previously correct roads. Reporting only the former pair would hide the recall loss. Per-class counts reveal whether the removed errors were vegetation, vehicles or sidewalks. [Paired transitions and class denominators](hybrid/test.json)

**25. If there are five million predictions, why ask for more scenes?**

Consecutive frames contain many of the same objects, and points on a single object move together in the error analysis. Splitting neighboring frames or their two returns across train/test leaks geometry and context. A million correlated points can give a precise description of one scene and a poor estimate for roads elsewhere. Split by segment, freeze using validation and reserve fresh segments for the final estimate. Record the segment exposures of each training and selection stage. [Cohort ledger](../../configs/hybrid/road-c16-cohort.json) · [Split validator](../../src/ml/splits.py)

**26. Could you skip geometry for high-confidence points to cut latency?**

A bounded hard decision can be certified unchanged outside $z-w<a\le z+0.25w$ for the fixed rule. Skipping an entire return works only when no base score can cross. In the pilot, zero of 96 validation returns qualified. Removing individual points can change their neighbors' fitted planes or connectivity, including decisions that remain uncertain. A faster geometry implementation should preserve the evidence used by all scored points or undergo a fresh accuracy comparison. [Gate and trace](hybrid/cpu-benchmark.json) · [`decision_gate`](../../src/hybrid/benchmark.py)

**27. How would you time a GPU pipeline whose launches are asynchronous?**

Time a warmed batch-one frame from prepared inputs through both point-aligned outputs. Complete outstanding GPU work before the timed boundary ends. Measure returned outputs as well as CPU geometry, data loading, input construction, transfers, neural compute, fusion and gather as defined by the benchmark. Report p50/p95/p99 across complete timestamps and throughput across the replay. Summing two independent p95s need not equal the p95 of a frame. Warm-cache archive I/O and offline calibration deserve explicit boundaries. [Benchmark protocol and current measurements](FINAL_REPORT.md)

**28. Why are parameter bytes a poor proxy for deployment feasibility?**

C16 has 72,225 parameters or 288,900 bytes in FP32. The input alone holds $4\times64\times2650$ float32 values, about 2.59 MiB at batch one. Activations, framework context, convolution workspaces, pinned copies and CPU geometry also consume memory. Report measured peak process GPU memory with the allocator/cache accounting explained, plus host RSS. A workstation cap or reservation tests available headroom under its stated boundary. An Orin Nano also shares physical memory with the OS and CPU and has different thermal and bandwidth constraints. [Runtime and memory measurements](FINAL_REPORT.md) · [TensorRT buffer ownership](../../src/ml/tensorrt_runtime.py)

**29. What does ONNX parity prove, and how would you validate an FP16 engine?**

Matching dense scores to a tolerance and matching point decisions on real returns check the tested graph, shape, gather and runtime. A target engine may use different precision or kernels. Run the exported model and engine on the same frames, record logit differences and threshold-crossing counts, then compare scene-, return- and distance-sliced road metrics. Build on the intended JetPack/TensorRT stack and record sustained end-to-end times there. [Export probes](../../src/ml/export.py) · [Target runtime](../../src/ml/tensorrt_runtime.py)

**30. What would make you deploy the simpler neural-only path?**

Compare paired false-road suppression, road recall, tail latency and memory at operating points selected on validation. If the simpler path meets an agreed road-error and obstacle-error budget and the hybrid misses the frame deadline, faster inference is a concrete reason to choose it. If geometry prevents enough high-cost errors within that deadline, the hybrid can be justified. The thresholds and deployment sensor determine which conclusion the measurements support. [Engineering decisions](ENGINEERING_DECISIONS.md) · [Technical report](FINAL_REPORT.md)

**31. Why did a higher pooled road IoU accompany more false roads on fresh scenes?**

IoU rewards recovered true positives as well as fewer errors. On two previously unexposed scenes, the validation-selected settings raised recall from 65.64% to 71.95% and IoU from 60.84% to 64.03%, while false-road decisions rose from 99,884 to 156,864. Even the transferred rule at the unchanged cutoff raised the fresh false-road count to 109,892. Its strong suppression on the two development-test scenes did not generalize to these two scenes. A false-positive requirement calls for its own selection criterion and fresh verification. [Fresh metrics](release/paired-final.json) · [Development-test metrics](release/paired-dev-test.json)

**32. How can changing an algorithm with nominally constant-time hash lookups make it faster when the replacement uses binary search?**

In the reference region traversal, every Python loop iteration builds a tuple and checks dictionaries for neighbors. The optimized traversal sorts padded integer voxel addresses and performs vectorized searches for 62 undirected offsets. It can do more comparisons inside compiled loops while spending less wall time. Padding prevents wraparound, and ordering unions by the earlier endpoint preserves the historical root IDs. Under the 8 GiB allocator cap, the same frozen rule produced identical fused-output hashes for all 48 validation frames while its paired frame p95 fell from 337.51 to 274.64 ms. This comparison isolates region traversal at the full-pipeline boundary. [Matched timing and digests](hybrid/performance-rtx-baselines.json) [Indexed region implementation](../../src/optimized_regions.py) · [Reference traversal](../../src/region_growing.py)
