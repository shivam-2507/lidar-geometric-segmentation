# C16-100 validation ablations

On 48 paired TOP frames, adding a local height penalty to contextual C16 raised pooled road IoU from 77.444% to 77.690%. At identical cutoffs the penalty corrected 5,381 false roads and removed 178 true roads. The original voxel rule scored 77.757%. It produced 828 fewer false roads than the tile candidate and scored lower on the second return. [Candidate metrics](c16-100-hybrid/candidates.json) · [Frozen metrics](c16-100-hybrid/frozen-validation.json)

The checkpoint and all candidate choices used the project's three validation scenes. These comparisons are selection evidence. Each timestamp supplies both returns. The 6,455,281 scored point rows follow the existing road-v1 policy, with road and lane marker positive, and undefined and other-ground labels ignored. The point cache binds each return to its scene, timestamp, laser, pixel indices, physical XYZ and source archive hash. The reports identify the input archive for every scored return. [Failure modes and validation identities](c16-100-hybrid/failure_modes.json)

## Separating the input, threshold and geometry effects

R1 always uses its independent image. A contextual R2 input starts with the R1 image and substitutes the actual R2 XYZ and validity at every measured R2 beam. The model gathers R2 scores at those same pixels. A voxel rule fits its geometry independently on each physical return. The tile rule builds one elevation reference from R1 and queries it at each return's physical position. All rows below use inclusive probability cutoffs. Precision, recall and FP are pooled over both returns. [Frozen rules](c16-100-hybrid/frozen-validation.json) · [Matched controls](c16-100-hybrid/failure_modes.json) · [Candidate and threshold controls](c16-100-hybrid/candidates.json)

| R2 input | Geometry | R1 / R2 cutoff | Road IoU % | R2 IoU % | Precision % | Recall % | FP |
|---|---|---|---:|---:|---:|---:|---:|
| Independent | None, incumbent | .5 / .5 | 77.179 | 38.765 | 85.415 | 88.894 | 215,198 |
| Independent | Original frozen voxel rule | .5 / .5 | **77.757** | 39.778 | 86.156 | 88.860 | 202,436 |
| Independent | None | .4 / .4 | 76.058 | 41.666 | 81.688 | 91.691 | 291,407 |
| Independent | Frozen independent voxel rule | .4 / .4 | 76.924 | 43.219 | 82.817 | 91.533 | 269,262 |
| Independent | Voxel control | .4 / .7 | 76.884 | 27.896 | 83.516 | 90.639 | 253,643 |
| Contextual | None | .4 / .7 | 76.399 | 43.102 | 82.407 | 91.289 | 276,305 |
| Contextual | Frozen paired voxel rule | .4 / .7 | 77.195 | **43.381** | 83.465 | 91.133 | 255,969 |
| Contextual | None | .5 / .5 | 77.207 | 42.381 | 85.237 | 89.125 | 218,851 |
| Independent | None | .5 / .7 | 77.126 | 27.662 | 85.864 | 88.344 | 206,209 |
| Contextual | None | .5 / .7 | 77.444 | 43.102 | 85.789 | 88.841 | 208,645 |
| Contextual | Height penalty | .5 / .7 | 77.690 | 43.344 | 86.103 | 88.828 | 203,264 |

At .4/.4 the voxel rule recovers 0.866 percentage points of IoU over independent neural inference at the same cutoffs. Both score below the .5/.5 neural incumbent. Raising only the independent R2 neural cutoff from .5 to .7 drops R2 IoU by 11.103 points. At the same .5/.7 cutoffs, introducing R1 context raises R2 IoU from 27.662% to 43.102%, with both an increase in TP and an increase in FP. The R1 predictions are identical in that comparison.

At .5/.5, context alone increases R2 TP from 18,534 to 21,811 and FP from 11,216 to 14,869. The contextual .7 cutoff retains 17,783 true roads and produces 4,663 false roads. This motivated keeping .5 on R1 and testing .7 on contextual R2 for the C16-100 candidate. The tile penalty removes another 230 R2 false roads, with the same R2 TP count. Its R2 precision is 80.05% and recall 48.59%. Its R1 precision is 86.20% and recall 89.89%. [Per-return counts and operating points](c16-100-hybrid/candidates.json)

Of the 453,916 scored R2 hits, 2,343 had an R1 hit on the same beam within 1 m in vehicle XYZ. The other 451,573 had a same-beam separation greater than 1 m. Thus a coincident beam index usually identifies two distinct physical locations in this cohort. Contextual inference preserves those locations. R2 IoU improved from 38.81% to 43.36% on the greater-than-1 m subset with the tile system. [Cross-return slices](c16-100-hybrid/failure_modes.json) · [Candidate slices](c16-100-hybrid/candidates.json)

## Failure modes and candidate choice

The original rule corrected 6,558 false roads on vehicles, road users and roadside objects and introduced 300 on those points. On sidewalks it added 3,533 and corrected 2,346. These asymmetric changes motivated an elevation feature that can suppress an elevated prediction without promoting a flat surface. A 2 m grid, a 0.15 m deadband and a 0.60 m transition reuse physical scales from the original geometry. The fixed correction is capped at one log-odds unit. Its reference uses the lower median elevation of nearby supported tile minima. The implementation requires three R1 points in each supporting tile and three supported neighbors, and gives zero penalty when support is insufficient. One fixed tile configuration was evaluated. [Candidate specifications](c16-100-hybrid/candidates.json) · [Implementation](../../src/hybrid/c16_100_diagnostics.py)

The next table compares each entire system to independent C16 at .5/.5. Each four-count cell lists **true roads recovered / false roads added / false roads corrected / true roads lost**. A point may belong to several slices. Only road-positive points can contribute a recovery or a lost road. [All methods and slice definitions](c16-100-hybrid/failure_modes.json) · [Candidate transitions](c16-100-hybrid/candidates.json)

| Slice | Labeled points | Original voxel rule | Context with height penalty |
|---|---:|---:|---:|
| All scored points | 6,455,281 | 5,689 / 8,617 / 21,379 / 6,172 | 5,086 / 2,876 / 14,810 / 6,015 |
| Sidewalk | 184,591 | 0 / 3,533 / 2,346 / 0 | 0 / 348 / 1,670 / 0 |
| Curb | 65,183 | 0 / 460 / 2,909 / 0 | 0 / 146 / 277 / 0 |
| Road boundary proxy | 128,101 | 1,538 / 943 / 4,479 / 3,107 | 114 / 81 / 304 / 147 |
| Vehicles and road users | 668,132 | 0 / 11 / 2,152 / 0 | 0 / 8 / 1,133 / 0 |
| Roadside objects | 2,286,898 | 0 / 289 / 4,406 / 0 | 0 / 347 / 5,011 / 0 |
| Inclined road proxy | 80,922 | 973 / 0 / 0 / 714 | 375 / 0 / 0 / 839 |
| All points at least 60 m away | 140,865 | 0 / 0 / 10 / 1 | 11 / 5 / 56 / 9 |
| Road points at least 60 m away | 5,412 | 0 / 0 / 0 / 1 | 11 / 0 / 0 / 9 |
| Sparse R2 hits | 102,396 | 9 / 10 / 200 / 10 | 1,954 / 908 / 2,925 / 2,335 |
| Invalid voxel fits | 410,252 | 0 / 0 / 0 / 0 | 1,532 / 1,104 / 3,689 / 2,237 |
| Weak valid voxel fits | 1,622,118 | 178 / 204 / 391 / 116 | 2,955 / 1,143 / 4,242 / 2,505 |

The boundary proxy uses adjacent same-return beams with opposite scored labels and measured 3D separation at most 1 m, including the azimuth seam. Inclined-road points have a fitted normal 5–20° from vertical, fit confidence at least 0.05 and a road or lane label. Vehicle attitude and local surface structure influence this proxy. Weak fits have confidence below 0.05. A sparse R2 point has at most one other measured R2 hit among its four adjacent beams. Distance is horizontal radius in the vehicle frame.

The height system and its matched contextual control both sacrifice some inclined-road recall. Recall on that subset moves from 83.33% for the incumbent to 82.77% with context and to 82.76% with the penalty. At least 60 m away, the full candidate recovers a net two of the 5,412 road points. On sparse R2 hits, road IoU moves from 27.64% to 29.01%, despite a net loss of 381 true roads. Most of the sparse-echo change comes from the contextual model and threshold. [Diagnostic counts](c16-100-hybrid/failure_modes.json) · [Matched candidate counts](c16-100-hybrid/candidates.json)

## Scene variability

| Validation scene prefix | Independent ML IoU % | Original rule IoU % | Context .5 / .7 IoU % | Context + height IoU % |
|---|---:|---:|---:|---:|
| 10203656… | 78.850 | 79.198 | 78.665 | 78.891 |
| 17135518… | 75.604 | 77.768 | 76.997 | 77.398 |
| 95790418… | 75.035 | 74.748 | 75.260 | 75.418 |

The original rule gained the most on scene 17135518… and lost 0.287 points on 95790418…. The height candidate gained on all three, ranging from 0.041 to 1.794 points over the incumbent. Three validation scenes give limited evidence about scene-to-scene variation. The original geometry remained a useful precision baseline on this cohort. The tile feature measured the benefit available from a cheaper suppression rule at matched cutoffs. [Full scene IDs and counts](c16-100-hybrid/candidates.json) · [Workstation cost](C16_100_PERFORMANCE.md) · [Evaluation and architecture decision](C16_100_HYBRID_RESULTS.md)
