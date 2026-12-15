# EKF-SLAM v8 — Final configurable edition

This is the cleaned generic-only final v8. The original EKF motion and measurement equations, sequential association/correction, candidate confirmation, feature models, scan synchronization, worlds and RViz configuration remain in use. Tunable constants have been moved to parameters, keeping the original values. No public-dataset tools are added.


## Project overview

This ROS 2 Python package implements landmark-based Extended Kalman Filter SLAM for a TurtleBot 4 equipped with a 2D LiDAR. SLAM estimates the robot pose (x, y, heading) and the locations of environmental landmarks together, rather than relying on odometry alone. The map is a sparse geometric landmark map, not an occupancy grid or a complete navigation stack. The same estimation and feature extraction code is used in simulation, on hardware, and in standalone offline experiments.

### How the components work together

```text
/odom --> slam_node --> EKF prediction --> predicted robot pose and covariance
/scan --> slam_node --> feature_extraction --> range/bearing observations
                                             --> EKF association and correction
                                             --> updated robot pose and landmarks
                                             --> ROS topics and TF --> RViz
track_driver --> track_logic --> /cmd_vel --> robot motion --> sensors
config/*.yaml --> launch + tuning --> startup settings for the components
```

The extractor segments scan points, fits geometric models, and produces round (circle centre), corner (vertex), or compact blob (centroid) features with additional uncertainty. It does not need a catalogue of known object shapes or positions. It is not guaranteed to recognize every arbitrary shape. The EKF predicts from odometry, associates observations using uncertainty-aware gating, confirms new landmark candidates over repeated observations, and corrects the joint robot/landmark state. Simulation ground truth is used for diagnostics and evaluation, not as a landmark measurement supplied to the filter.

The track controller is a separate waypoint follower, not a PID or obstacle-avoidance system. It uses proportional heading feedback, saturated angular velocity, forward speed reduced by heading error and distance to the target, and a rotate-in-place threshold. It advances when within the waypoint tolerance. The offline test shares the same controller logic but gives it the true simulated pose.

## Workspace and source structure

```text
ekf_ws_final/
├── README_FINAL.md              # This guide
├── validation/
│   ├── parameterized_noise_free.txt
│   └── parameterized_noisy.txt
└── src/
    └── tb4_ekf_slam/            # ROS package root ($PKG)
        ├── package.xml
        ├── setup.py
        ├── setup.cfg
        ├── DEBUG_NOTES.md
        ├── resource/
        │   └── tb4_ekf_slam
        ├── tb4_ekf_slam/        # Importable Python package
        │   ├── __init__.py
        │   ├── EKF.py
        │   ├── feature_extraction.py
        │   ├── slam_node.py
        │   ├── tuning.py
        │   ├── layout.py
        │   ├── track_logic.py
        │   └── track_driver.py
        ├── config/
        │   ├── sim.yaml
        │   └── real.yaml
        ├── launch/
        │   ├── sim_slam.launch.py
        │   └── real_slam.launch.py
        ├── worlds/
        │   ├── slam_landmarks.sdf
        │   └── slam_mixed.sdf
        ├── rviz/
        │   └── slam.rviz
        ├── scripts/
        │   ├── offline_test.py
        │   ├── run_validation.sh
        │   ├── gen_world.py
        │   ├── install_world.sh
        │   └── record_bag.sh
        └── tests/
            └── test_tuning.py
```

`src/` contains one ROS package. The two nested directories called `tb4_ekf_slam` are intentional: the outer is the ROS package root, while the inner is the Python module namespace. Colcon generates `build/`, `install/` and `log/` at workspace level; these are not source files and are omitted from the distribution.

### Core Python files (`src/tb4_ekf_slam/tb4_ekf_slam/`)

| File | Responsibility |
|---|---|
| `__init__.py` | Empty package initializer; makes the directory an importable Python package. |
| `EKF.py` | Core EKF-SLAM mathematics: motion model, Jacobians, covariance propagation, range/bearing measurement update, sequential association, candidate confirmation, duplicate suppression and landmark pruning. The joint state contains robot pose and landmark coordinates. |
| `feature_extraction.py` | The sole current LiDAR extractor. Preprocesses ranges, segments adjacent returns, fits circles and lines, classifies object features, identifies structural corners, and returns feature observations and uncertainty metadata. `FParams` defines its tunable settings. |
| `slam_node.py` | ROS integration. Receives timestamped odometry and scans, synchronizes motion and observations, handles LiDAR-to-base transforms, injects optional odometry noise, calls the extractor and EKF, publishes pose, landmark/detection markers, paths and map-to-odom TF, and reports diagnostics. |
| `tuning.py` | Converts shared configuration dictionaries into keyword arguments for `FParams` and `EKFSLAM`. Maps `generic_min_points` to `min_points` and exposes defaults. It is not an automatic parameter optimizer. |
| `layout.py` | Defines the simulation arena, cylinder and box geometry, reference waypoints and geometric helpers for world generation, offline ray casting and ground-truth scoring. Not a known-landmark prior for EKF correction. |
| `track_logic.py` | ROS-independent waypoint controller and geometry helpers. Computes linear/angular velocity commands from pose and target. Shared by the ROS driver and offline test. |
| `track_driver.py` | ROS waypoint-driving node. Reads pose/odometry and TF, manages waypoint and lap progression, publishes velocity commands and the track visualization. Uses `track_logic.py` rather than implementing a second controller. |

### Configuration, launch and visualization

| File | Responsibility |
|---|---|
| `config/sim.yaml` | Simulation parameters for SLAM and track driver; enables simulation-specific timing and truth diagnostics, defines the default layout and sensor blind sector. |
| `config/real.yaml` | Hardware profile; disables ground-truth input and simulation time, uses robot sensor topics and TF, and exposes the same generic extractor and EKF settings. Verify calibration before using. |
| `launch/sim_slam.launch.py` | Starts official TurtleBot Ignition bringup, custom world, truth bridge, SLAM node, optional driver and RViz. Applies YAML and explicit launch overrides. Includes NVIDIA PRIME rendering environment settings. |
| `launch/real_slam.launch.py` | Starts SLAM, optional driver and RViz without Gazebo. Assumes the physical robot bringup and sensors are already working. |
| `worlds/slam_landmarks.sdf` | Gazebo arena with eight cylindrical poles. |
| `worlds/slam_mixed.sdf` | Gazebo arena with nine mixed cylinders and boxes of varying sizes. |
| `rviz/slam.rviz` | Preconfigured RViz displays for the scan, robot, map landmarks, reference track, detections and pose trajectories. |

### Utilities, tests and package metadata

| File | Responsibility |
|---|---|
| `scripts/offline_test.py` | Standalone numerical SLAM test without ROS/Gazebo. Simulates motion, casts synthetic LiDAR rays against the selected layout, applies odometry noise, runs actual feature extraction and EKF, and prints pose and mapping statistics. Defaults to simulation YAML. |
| `scripts/run_validation.sh` | Runs unit tests and regenerates only the two parameterized one-lap reports (noise scales 0 and 1). |
| `scripts/gen_world.py` | Generates both SDF world files from the geometry in `layout.py`. Overwrites the corresponding source SDFs. |
| `scripts/install_world.sh` | Copies custom worlds into the installed `turtlebot4_ignition_bringup` world directory using sudo, so the official simulator can find them. |
| `scripts/record_bag.sh` | Records approximately 90 seconds of simulated scan, odometry, clock, TF and truth topics and creates `/tmp/tb4_slam_bag.zip`. Replaces the previous temporary bag directory. The offline test is synthetic; it does not read these bags. |
| `tests/test_tuning.py` | Five unit tests for YAML defaults, parameter coverage, override propagation, Q scaling and invalid EKF parameter rejection. These check configuration correctness, not real-world SLAM accuracy. |
| `package.xml` | ROS package name, dependencies and `ament_python` build type. |
| `setup.py` | Installs Python package and data assets; registers `slam_node` and `track_driver` as ROS executables. |
| `setup.cfg` | Configures installation locations for ROS Python executable scripts. |
| `resource/tb4_ekf_slam` | Empty ament resource marker for ROS package discovery. |
| `DEBUG_NOTES.md` | Historical debugging notes for earlier revisions. Some commands refer to removed legacy extractors; use this README for current operation. |

### Where to start reading the code

Read `config/sim.yaml`, then `slam_node.py` to understand data flow. Next read `feature_extraction.py` and `EKF.py` for algorithm details. For motion control, read `track_logic.py` before `track_driver.py`. For reproducible evaluation, read `offline_test.py` and then `test_tuning.py`.

## Installation

### Prerequisites

For the supplied simulation launch, use Ubuntu 22.04 with ROS 2 Humble, the compatible TurtleBot 4 Ignition simulation stack, ROS-Gazebo bridge, RViz, Colcon, NumPy and PyYAML. This project does not bundle the simulator or TurtleBot bringup. The real robot must already have its supported ROS distribution and functioning bringup installed. The offline tests need Python 3, NumPy and PyYAML only; they can run without building ROS.

On a configured Ubuntu/ROS development machine, install basic tools and resolve declared dependencies if needed:

```bash
sudo apt update
sudo apt install python3-colcon-common-extensions python3-rosdep python3-numpy python3-yaml zip
source /opt/ros/humble/setup.bash
cd ~/ekf_ws_final
# If rosdep has never been initialized: sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src -r -y
```

Run these after extracting the workspace. Install the compatible official TurtleBot simulation stack separately if rosdep cannot resolve it. Do not blindly install Humble simulation packages on a Jazzy hardware system; the package manifest also lists simulation dependencies that are not needed by the real launch. The included simulation launch explicitly expects `turtlebot4_ignition_bringup`.

Extract beside the old workspace (do not overlay a running workspace). In a fresh Ubuntu terminal:

```bash
source /opt/ros/humble/setup.bash
cd ~/ekf_ws_final
colcon build --symlink-install --packages-select tb4_ekf_slam
source install/setup.bash
ros2 pkg prefix tb4_ekf_slam
PKG="$HOME/ekf_ws_final/src/tb4_ekf_slam"
```

Use the actual ROS distribution installed on the real robot (e.g. Jazzy on the previously used TurtleBot 4), rather than sourcing Humble there. This is the original v8 package; real deployment needs the robot bringup, LiDAR, odometry and TF already working. No Gazebo is started by the real launch.

## Main tuning files

`$PKG/config/sim.yaml` and `$PKG/config/real.yaml` contain the SLAM and track-driver parameter groups. Use an explicit source file path so that editing it does not require a rebuild. Treat parameters as startup settings: stop and relaunch to apply changes. Keep floats written as floats (e.g. `0.0`, not `0`) for ROS parameter type consistency. The launch files force `use_sim_time` according to launch mode. The simulation `world:=` argument also selects the matching ground-truth layout.

### Simulation

If your custom worlds are not installed already, run the original world installer once (copies SDF files into the TurtleBot Ignition package):

```bash
bash "$PKG/scripts/install_world.sh"
ros2 launch tb4_ekf_slam sim_slam.launch.py config:="$PKG/config/sim.yaml"
```

Original command-line arguments still work and override corresponding YAML values when explicitly provided:

```bash
ros2 launch tb4_ekf_slam sim_slam.launch.py \
  config:="$PKG/config/sim.yaml" world:=slam_mixed noise_scale:=1.0 speed:=0.15
```

`blind_from_deg:=0.0 blind_to_deg:=0.0`, `drive:=false` and `rviz:=false` are supported. With no explicit overrides the original launch defaults are retained: `slam_landmarks`, generic features, zero injected odometry noise, automatic track driving, RViz enabled. Empty override defaults in `--show-args` mean use YAML, not a missing parameter.

### Real robot

```bash
ros2 launch tb4_ekf_slam real_slam.launch.py config:="$PKG/config/real.yaml" drive:=false rviz:=true
```

Use `rviz:=false` on a headless robot. `drive:=false` remains the default on hardware. The fixed track controller is not obstacle avoidance; enable automatic motion only in a clear, supervised test arena with suitable waypoints and an emergency stop. Use verified TF; if `use_lidar_tf: false`, offsets are used directly. No changes were made to the LiDAR mounting calibration. The RViz config expects the original topic and frame names; adjust its displays if you change them. Keep driver and SLAM odom/map frame names consistent.

## What to tune

| Group | Parameters and interpretation |
|---|---|
| EKF | `q_rate`: 3 pose variance rates per second (x, y in m²/s, heading in rad²/s); `r_var`: range variance in m² and bearing variance in rad²; `initial_cov_diag`: 3 initial pose variances; `initial_dt`: fallback timestep, seconds. Actual odometry timestamps set dt. |
| Association | `gate_match` and `gate_new` are squared Mahalanobis distance thresholds; below match gate update, above new gate consider a candidate. The intermediate zone is ignored. `corner_gate` is bisector difference in radians. |
| Candidate management | `confirm_hits`, `cand_radius`, `cand_min_travel`, `cand_min_rot`, `blob_hits`, `blob_min_travel`, `blob_min_rot`, `candidate_drift_factor`, `candidate_limit`, duplicate distance thresholds. Translation OR rotation qualifies in v8. |
| Pruning | `prune_enabled`, `prune_range` (m), `prune_misses`, `prune_confirmed` (counts). |
| LiDAR | `min_range`, `max_range`, `structure_range`, `blob_max_range` (m), `blind_from_deg`/`blind_to_deg` (degrees), `lidar_dx`/`lidar_dy` (m), `lidar_yaw` (rad), `use_lidar_tf`. |
| Generic features | All `FParams` fields, including round/corner/blob enable flags, size, arc, circle-fit RMS, edge length, line RMS, segmentation, classification thresholds, and shape noise factors. `generic_min_points` controls generic extraction. |
| Motion/scheduling | `min_travel` (m), `min_rot` (rad), `max_odom_gap` (s), `straight_w_threshold` (rad/s). |
| Injected noise | `noise_scale`, `noise_v_std` (m/s), `noise_w_std` (rad/s), `w_bias` (rad/s), `rng_seed`. |
| Diagnostics | `report_period`, `path_publish_period` (s), `path_min_spacing` (m), `path_max_points`, `false_detection_tol`, `map_score_tol` (m), `false_log_limit`. |
| Track driver | `v_max` (m/s), `w_max` (rad/s), `k_w`, `tol` (m), `laps`, `start_delay`, `control_period`, `track_publish_period`, `turn_only_angle`, `slow_distance`, `min_speed_fraction`, progress thresholds, `waypoints` (flat list of x,y coordinates in map frame). |

Default Q and R remain `[0.02, 0.02, 0.01]` and `[0.003, 0.005]`. These are variances, not standard deviations. Q is multiplied by dt inside EKF. The generic extractor adds its original feature-dependent variance to R. Increase R to trust measurements less; increase Q to model greater process uncertainty. Choose values based on testing, not merely proximity to dead reckoning. The profile comments identify key units. Structural constants (state dimension, numerical epsilons, fixed Gazebo geometry, marker colors, topic names for output displays) remain code/assets rather than tuning parameters.

### Inspect live settings

```bash
ros2 param get /ekf_slam_node q_rate
ros2 param get /ekf_slam_node r_var
ros2 param dump /ekf_slam_node
ros2 param dump /track_driver
```

Do not use `ros2 param set` for tuning a running filter: most parameters are read at startup and do not take effect until relaunch. The generic extractor uses the startup R.

## Validation

Run from the package root (`$PKG`):

```bash
bash scripts/run_validation.sh
```

This runs all five unit tests and two one-lap mixed-world offline experiments using `config/sim.yaml`: injected odometry noise scales 0 and 1. The two reports are saved in the workspace `validation/` folder. The zero-noise run still has the original synthetic LiDAR range noise (1 cm standard deviation). The offline simulator uses idealized geometry, timing and true-pose waypoint control; it is not a substitute for ROS/Gazebo or hardware tests. `offline_test.py` defaults to `config/sim.yaml`; explicit CLI settings override it.

Only the current shape-agnostic extractor remains. EKF.py and the current extractor are unchanged. Build artifacts are omitted; rebuild locally.


## Everyday command reference

Run the following in every new ROS terminal (substitute your actual workspace path and ROS distribution):

```bash
source /opt/ros/humble/setup.bash
cd ~/ekf_ws_final
source install/setup.bash
PKG="$PWD/src/tb4_ekf_slam"
```

### Simulation scenarios

```bash
# Eight-pole arena, no injected odometry noise
ros2 launch tb4_ekf_slam sim_slam.launch.py config:="$PKG/config/sim.yaml" world:=slam_landmarks noise_scale:=0.0
# Mixed arena, no injected odometry noise
ros2 launch tb4_ekf_slam sim_slam.launch.py config:="$PKG/config/sim.yaml" world:=slam_mixed noise_scale:=0.0
# Mixed arena with injected odometry noise
ros2 launch tb4_ekf_slam sim_slam.launch.py config:="$PKG/config/sim.yaml" world:=slam_mixed noise_scale:=1.0
# Disable autonomous driving (use separate supervised control if desired)
ros2 launch tb4_ekf_slam sim_slam.launch.py config:="$PKG/config/sim.yaml" world:=slam_mixed drive:=false
# Headless RViz option (does not disable Gazebo itself)
ros2 launch tb4_ekf_slam sim_slam.launch.py config:="$PKG/config/sim.yaml" rviz:=false
# Show supported arguments
ros2 launch tb4_ekf_slam sim_slam.launch.py --show-args
```

Stop the existing launch with Ctrl+C before starting another. For machines without NVIDIA graphics, remove or condition the two NVIDIA environment settings in `sim_slam.launch.py` if they prevent rendering. The existing launch sets `__NV_PRIME_RENDER_OFFLOAD=1` and `__GLX_VENDOR_LIBRARY_NAME=nvidia` automatically.

### Physical TurtleBot 4

Connect using the robot's actual address and credentials (example placeholders):

```bash
ssh ubuntu@ROBOT_IP
```

On a robot running Jazzy, for example:

```bash
source /opt/ros/jazzy/setup.bash
cd ~/ekf_ws_final
colcon build --symlink-install --packages-select tb4_ekf_slam
source install/setup.bash
PKG="$PWD/src/tb4_ekf_slam"
ros2 topic list
ros2 topic echo /odom --once
ros2 topic echo /scan --once
ros2 run tf2_ros tf2_echo base_link rplidar_link
ros2 launch tb4_ekf_slam real_slam.launch.py config:="$PKG/config/real.yaml" drive:=false rviz:=false
```

The LiDAR frame in the TF command is an example; inspect the scan header and use the actual frame ID. Do not proceed with autonomous driving if sensor messages or TF are missing. Hardware setup, network connectivity, ROS domain/discovery compatibility, docking state, and supported velocity interfaces depend on the robot installation. This project does not configure those automatically. On another compatible ROS machine with the workspace built and discovery working, RViz can be started separately using:

```bash
rviz2 -d "$PKG/rviz/slam.rviz"
```

For simulation RViz started separately, add `--ros-args -p use_sim_time:=true`. Do not enable automatic driving on hardware until the waypoints and command topic have been verified and the area is clear.

### Inspect the running system (second terminal)

```bash
ros2 node list
ros2 node info /ekf_slam_node
ros2 topic list
ros2 topic info /odom -v
ros2 topic hz /odom
ros2 topic hz /scan
ros2 topic echo /ekf_slam/pose --once
ros2 run tf2_ros tf2_echo slam_map odom
ros2 param dump /ekf_slam_node
```

The default ROS interfaces are:

| Topic/frame | Meaning |
|---|---|
| `/odom` | Incoming robot odometry. |
| `/scan` | Incoming 2D laser scan. |
| `/cmd_vel` | Default waypoint driver velocity output; verify hardware compatibility. |
| `/truth/poses` | Simulation-only ground-truth pose bridge. |
| `/ekf_slam/pose` | EKF pose estimate with covariance. |
| `/ekf_slam/landmarks` | Confirmed landmark markers. |
| `/ekf_slam/detections` | Current feature detection markers. |
| `/ekf_slam/truth` | Reference markers when truth visualization is enabled. |
| `/ekf_slam/path_est`, `/ekf_slam/path_dr`, `/ekf_slam/path_truth` | EKF, dead-reckoning and reference trajectories (truth when available). |
| `/ekf_slam/track` | Waypoint track marker, published by the driver. |
| `slam_map -> odom` | Map-to-odometry correction TF published by SLAM. |

### Offline testing and validation commands

```bash
cd ~/ekf_ws_final/src/tb4_ekf_slam
python3 -m unittest discover -s tests -v
python3 scripts/offline_test.py --help
OPENBLAS_NUM_THREADS=1 python3 scripts/offline_test.py --config config/sim.yaml --layout slam_mixed --laps 1 --noise 0
OPENBLAS_NUM_THREADS=1 python3 scripts/offline_test.py --config config/sim.yaml --layout slam_mixed --laps 1 --noise 1
bash scripts/run_validation.sh
```

The last command overwrites the two reports in `../../validation/`. Unit test output goes to the terminal. To run a different experiment without overwriting the standard reports, use `offline_test.py` directly and optionally pipe to `tee` with a different filename. Options include `--seed`, `--laps`, `--max-range`, `--no-prune`, `--ghosts` and `--ghosts-anywhere`; inspect `--help` before changing them. Noise scale 0 disables artificial odometry noise, not all sensor noise.

### Included validation results

The distributed reports are synthetic one-lap mixed-world experiments using simulation YAML, not results from the physical robot or Gazebo.

| Metric | Noise scale 0 | Noise scale 1 |
|---|---:|---:|
| Simulated duration | 167 s | 167 s |
| Final EKF position error | 0.028 m | 0.026 m |
| Final EKF heading error | 1.8° | 1.3° |
| Final dead-reckoning error (rounded) | 0.00 m | 2.45 m |
| Mean / maximum heading error | 1.7° / 4.4° | 1.5° / 3.9° |
| Confirmed map landmarks | 23 | 23 |
| Round / corner / blob | 5 / 14 / 4 | 5 / 14 / 4 |
| Phantom landmarks | 0 | 0 |
| Objects covered | 9/9 | 9/9 |
| Mean detections per scan | 6.41 | 6.41 |

Multiple features can belong to one object, so 23 landmarks does not mean 23 physical objects. Coverage and phantom counts are geometric scoring metrics against the known synthetic environment. Final error alone is not an overall accuracy metric, and the noisy run's slightly lower final error does not imply that adding noise improves SLAM. Repeat with different seeds and environments for broader conclusions.

### World editing, recording and rebuilding

```bash
cd "$PKG"
# After editing layout.py, regenerate SDFs and refresh the installed worlds
python3 scripts/gen_world.py
bash scripts/install_world.sh
# While simulation runs, in a second sourced terminal
bash scripts/record_bag.sh
ros2 bag info /tmp/tb4_slam_bag
```

The recorder expects simulation time and a running simulator. It overwrites the temporary bag directory; copy important recordings elsewhere first. Bag playback is a separate ROS workflow and is not implemented by the standalone offline test.

After changing package metadata, adding installed assets, or changing executable entry points, rebuild from the workspace root:

```bash
cd ~/ekf_ws_final
colcon build --symlink-install --packages-select tb4_ekf_slam
source install/setup.bash
```

If stale artifacts remain after replacing a previous version, stop all nodes, verify you are in the correct workspace, and delete only generated directories before rebuilding:

```bash
cd ~/ekf_ws_final
rm -rf build install log
colcon build --symlink-install --packages-select tb4_ekf_slam
source install/setup.bash
```

### Troubleshooting quick reference

| Symptom | Check first |
|---|---|
| Package not found | Source the ROS underlay and workspace overlay; verify `ros2 pkg prefix tb4_ekf_slam`. |
| Custom world not found | Verify the official Ignition bringup package exists and rerun `install_world.sh`. |
| Gazebo starts but RViz does not | Check `rviz:=true`, terminal errors and graphics drivers; start RViz separately if needed. |
| No scan or odometry | Verify actual messages with `ros2 topic echo`/`hz`, not just topic names; check bringup, discovery, QoS and sensor timestamps. |
| No accepted features | Check scan frame, TF, valid ranges, blind sector and extractor thresholds; review node diagnostics before changing EKF equations. |
| Map or scan appears rotated | Check heading error, TF consistency and injected angular bias; compare with `noise_scale:=0.0` to isolate artificial odometry drift. |
| Robot does not move | Check `drive`, driver logs, waypoint settings, velocity topic, docking and hardware safety state. Do not bypass safety controls. |
| YAML changes not applied | Use an explicit `config:=` source path, preserve types, and restart the launch; check for overriding launch arguments. |
| Unit tests fail after deliberate tuning | Some tests enforce the distributed baseline defaults; review expected values before deciding whether a change is a bug. |

## Scope and limitations

This is a research/educational landmark SLAM implementation. It does not provide obstacle avoidance, occupancy-grid mapping, a general autonomous navigation stack, automatic calibration, or a public-dataset loader. The offline reports validate the supplied synthetic scenarios only; real-world accuracy depends on odometry, LiDAR calibration, environment geometry, association and tuning. The supplied hardware launch is not a replacement for the official robot bringup.
