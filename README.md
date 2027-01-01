# SLAM_Visual_LSDSLAM

**PAI-SG Phase 11 `LSD-SLAM` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| LSD-SLAM | `state_spatial.mapping_slam` | non_learning | not_applicable | pass | 0.978 | 5 / 5 |

## Method

Direct and semi-dense: every pixel with a strong gradient has an inverse depth and a variance; tracking and depth filtering alternate, starting from random depths. Reference: an estimator that never moves; minimum 0.90 (position error below 10 % of the size of the path).

Paper: Engel, Schoeps & Cremers, LSD-SLAM: Large-scale direct monocular SLAM, ECCV 2014

### Step by step

```text
LSD-SLAM - large-scale direct monocular SLAM (Engel, Schoeps, Cremers, ECCV 2014).

Direct (brightness, no key points) and SEMI-DENSE: every pixel with a strong gradient has an inverse depth and a variance.
  1. TRACKING: a new image is aligned with the keyframe. Residuals are divided by their expected variance; this includes how much an
     uncertain depth moves the pixel.
  2. DEPTH MAP: for every such pixel a short search along the epipolar line in the new image gives a new inverse depth with a variance
     (geometric error + brightness noise). It is fused with the old value like in a Kalman filter.
  3. SMOOTHING: each value becomes the weighted mean of its neighbours, unless they differ too much (depth edges are kept).
  4. NEW KEYFRAME: when the camera has moved far enough, the depth map is projected into the new keyframe.
Start: RANDOM depths with a large variance. The map converges by itself when the camera moves sideways.
Not in this file: the pose graph with similarity transforms that corrects the scale after loops.
```

Read `code/slam_lsdslam.py` from top to bottom: the functions follow these steps. `code/slam_core.py` holds the common tools (rotations, projection, bundle adjustment, simulated room); `code/slam_run.py` only computes the score.

## Results

Data: simulated textured room (ray-cast grey images 320x240 with noise), smooth camera path with known ground truth, new room and noise for every seed.

Value: 1 - ATE / ATE of the reference; ATE = RMS position error after alignment with scale (one camera cannot observe it).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cpu_sl_lsdslam` | 0.978 | 0.000 | 0.900 | - | pass |
| 778 | `cpu_sl_lsdslam_s778` | 0.977 | 0.000 | 0.900 | - | pass |
| 779 | `cpu_sl_lsdslam_s779` | 0.977 | 0.000 | 0.900 | - | pass |
| 780 | `cpu_sl_lsdslam_s780` | 0.978 | 0.000 | 0.900 | - | pass |
| 781 | `cpu_sl_lsdslam_s781` | 0.981 | 0.000 | 0.900 | - | pass |

All 5 finished seeds: mean 0.978, range 0.977 - 0.981 (failed runs included).

![true and estimated path, seed 777](trajectory.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| ate_m | 0.0183 |
| ate_reference_m | 0.8479 |
| reference | still |
| path_points | 240 |
| seconds_per_run | 103.2 |
| keyframes | 13 |
| known_pixels_last_keyframe | 64513 |
| mean_brightness_error | 0.0148 |
| peak_vram_gb | 0.0 |

</details>

This is a compact re-implementation written to UNDERSTAND the algorithm, not the official code. It was tested only on simulated data with known ground truth; nothing here says how the official system performs on real sequences, and the speed is that of a study file in Python. The code was written and debugged with the simulated seeds 777-779, so a pass on them shows that the implementation works; seeds 780 and 781 were not used during development. Left out or simplified: the pose graph with similarity transforms (loop closure) is missing, so this file covers the odometry and depth-map part.

S rule: completed, finite output, the repeated run gives the same result, value >= minimum (fixed before the run). Nothing is trained.

## Weights

No weights are released: the algorithm has none.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python slam_run.py --model lsdslam --name cpu_sl_lsdslam
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
