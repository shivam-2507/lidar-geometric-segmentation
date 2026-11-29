# Waymo road segmentation, 100 driving segments

The experiment expands the historical eight-scene training set to **100 distinct official training segments**. Each segment contributes 16 timestamps and both TOP LiDAR returns, for 3,200 training examples. Three fixed validation scenes add 96 examples. Seven previously inspected evaluation scenes are excluded from training. Two further validation-partition scenes are reserved for the new final test. [Exact split, timestamp and source-object manifest](../../configs/experiments/road-100-cohort.json) · [Historical exposure ledger](../../configs/hybrid/release-scenes.json)

| Role | Distinct segments | Timestamps | Return images | Use |
|---|---:|---:|---:|---|
| Training | 100 | 1,600 | 3,200 | Optimize C16 weights |
| Fixed validation | 3 | 48 | 96 | Historical validation frames for model selection |
| Development test | 2 | 32 | 64 | Replay the original prepared cohort for matched comparisons |
| Previously inspected fresh test | 2 | 32 | 64 | Archived evidence, excluded from training and new final testing |
| New final test | 2 | 32 reserved | 64 reserved | Score both frozen models once |

## Discovery and diversity

The source is the licensed Waymo Open Dataset Perception v2.0.1 bucket `waymo_open_dataset_v_2_0_1`. The November 28, 2026 inventory listed 798 training and 202 validation segment identifiers with all five component objects. Local caches already supplied eight complete training scenes and all three fixed validation scenes. For the selected train and validation cohorts the five raw inputs total 19,991,273,748 bytes across both stores. After the selection pass had fetched the candidate labels and statistics, resolving the missing selected inputs required another 17,757,168,573 bytes. All 515 train/validation source objects passed size and CRC32C verification. The new raw cache occupies 17,885,894,260 bytes including the shortlisted training labels, metadata and two key-checked final label files. The two final scenes together have 396,213,691 bytes of pinned raw objects.

We retained the original eight training scenes and selected 92 additional scenes. A seed-42 SHA-256 ranking chose 160 additional training candidates for inexpensive profiling. All 168 had sufficient TOP timestamps. Each candidate's profile records the official location, weather and time of day and eight statistics from one deterministic timestamp. For each return those statistics measure the proportion of pixels with eligible road-v1 supervision and the fractions of eligible pixels labeled road/lane marker, curb/sidewalk or vehicle/road user. The recipe advances to the next ranked timestamp if an entire probe has no eligible labels. Every candidate, probe timestamp and measured value is saved in the manifest.

Starting from the eight historical scenes, each selection adds the candidate whose nearest already-selected scene is farthest away. Distance is the sum of squared differences over min–max-scaled numerical features and one mismatch indicator per context field. Seeded SHA-256 order breaks ties. This changes scene selection only. Training retains its existing sampling and loss.

| Selected scene metadata | Counts |
|---|---|
| Location | 51 `location_sf`, 35 `location_phx`, 14 `location_other` |
| Time of day | 70 Day, 19 Night, 11 Dawn/Dusk |
| Weather | 99 sunny, 1 rain |
| Probe R1 labeled-pixel density | 53.33%–94.56% |
| Probe R2 labeled-pixel density | 1.51%–24.52% |

Locations and label mixtures describe observed coverage. The metadata used here does not quantify road width, intersection layout, urban/suburban class or slope. Single-timestamp profiles also underrepresent within-segment variation. The validation report gives distance slices and actual return validity across the prepared data. [Dataset validation](DATASET_VALIDATION.md)

## Split integrity

The exact 100 training IDs appear in the portable manifest's `train` array. `timestamps` maps every training and validation ID to its exact microsecond timestamps. Historical validation and development-test membership is identical to the earlier release. The former final scenes, `3731719923709458059_1540_000_1560_000` and `6324079979569135086_2372_300_2392_300`, were previously scored and are recorded as exposed.

The two new final scenes are **`8133434654699693993_1162_020_1182_020`** and **`5289247502039512990_2640_000_2660_000`**. Reservation excluded all 15 previously used scenes and ranked the remaining official validation object names by SHA-256 of `42/road100-final/<segment>`. Only label-file key columns were queried to confirm enough unique TOP timestamps. The two IDs, 32 timestamps and ten versioned object references are sealed under `final`, `final_timestamps` and `final_objects`. The preparation job contains train and validation payloads. The post-freeze evaluation command resolves the reserved payloads. [Comparison protocol](EXPERIMENT_COMPARISON.md)

Every role uses the same frame policy. Rank unique labeled TOP timestamp keys within each scene by SHA-256 of the UTF-8 text `42/<segment>/<timestamp>`, take the first 16 and store them chronologically. Both returns use the same keys. Preparation uses `convert_waymo_frame` with TOP pixel pose, vehicle pose and calibration. Each return has its own mask and row-major valid-pixel ordering. The archives retain vehicle-frame XYZ in meters and original labels. The training loader divides XYZ by 75 meters, scatters the three float32 coordinates to their original pixels and sets a fourth channel to one at valid pixels. All four channels are zero at invalid pixels of the 64 × 2650 grid. IDs 18/19 are road, 0/20 are ignored, and the remaining supported classes are negative. [Preprocessing and execution](TRAINING_100_SEGMENTS.md)

## Reproduce

From the repository root, use the existing Waymo SDK environment. Materialization first checks any matching files in the two workstation raw roots, verifies versioned GCS sizes and CRC32C, and downloads only missing selected sources. Object generation, byte size and CRC32C are pinned for all selected objects. Successful scene entries are atomically appended to the local plan with SHA-256 digests and absolute paths. An interrupted run can reuse complete files and verify existing plan entries. Specify one or more `--root /path/to/waymo-root` options to use relocated official `training/<component>/` and `validation/<component>/` trees. Use a fresh `--cache` path if moving stores after creating a plan.

```bash
.venv-waymo/bin/python -m src.ml.discover_100 materialize --download
```

For a complete licensed local mirror omit `--download`. The saved cohort resolves the selected objects directly. To reproduce discovery itself, the following command rebuilds the selection from the bucket or cached metadata. It verifies equality if a ledger already exists. This checkout also reproduced the entire ledger offline from its cached catalog, candidate profile inputs and reserved frame keys using the same selection command without `--download`.

```bash
.venv-waymo/bin/python -m src.ml.discover_100 select --download
.venv-ml/bin/python -m pytest -q tests/test_road100_discovery.py
```

The local plan is `.cache/road-100/plan.json`. Source Parquets, selected-frame NPZ archives, training checkpoints and logs stay in ignored directories. The old raw and prepared stores are opened read-only. [CPU preparation commands](DATASET_VALIDATION.md)
