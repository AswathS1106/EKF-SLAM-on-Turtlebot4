# EKF-SLAM on TurtleBot 4

I implemented Extended Kalman Filter SLAM from scratch in Python to see how well a TurtleBot 4 could correct odometry drift by recognising familiar landmarks.

This ROS 2 package combines wheel odometry with 2D LiDAR for simultaneous localisation and mapping (SLAM). It estimates the robot’s position and heading while building a **sparse landmark map** of features such as pole centres and box corners.

**Status** — Tested in Gazebo and with an offline simulator. Validation on a physical TurtleBot 4 is still pending.

[Quick start](#quick-start) · [Gazebo and RViz](#gazebo-and-rviz) · [Results](#offline-results) · [How it works](#how-it-works) · [Configuration](#configuration)

## Quick start

The quickest way to try the filter is to run one lap of the offline simulator. It generates synthetic LiDAR scans and runs the same feature extraction and EKF code as the ROS 2 node. You only need Python 3, NumPy and PyYAML.

On Ubuntu, clone the repository into a ROS workspace so you can use the same checkout for Gazebo later.

```bash
sudo apt install git python3-numpy python3-yaml
mkdir -p ~/ekf_ws/src
cd ~/ekf_ws/src
git clone https://github.com/AswathS1106/EKF-SLAM-on-Turtlebot4.git tb4_ekf_slam
cd tb4_ekf_slam

OPENBLAS_NUM_THREADS=1 python3 scripts/offline_test.py \
  --config config/sim.yaml --layout slam_mixed --laps 1 --noise 1
```

The terminal prints the position error, heading error and landmark count. Run it again with `--noise 0` to disable the extra odometry noise and angular bias. Both runs retain simulated LiDAR noise.

## Gazebo and RViz

I used **Ubuntu 22.04 and ROS 2 Humble**. These instructions assume ROS 2 Desktop, an initialised `rosdep` and the TurtleBot 4 Ignition simulator (`turtlebot4_ignition_bringup`) are installed.

```bash
source /opt/ros/humble/setup.bash
cd ~/ekf_ws
sudo apt install python3-colcon-common-extensions
rosdep update
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install --packages-select tb4_ekf_slam
source install/setup.bash
```

Install the two custom worlds once. The [world installer](scripts/install_world.sh) uses `sudo` to copy the SDF files into the TurtleBot 4 simulator package.

```bash
bash src/tb4_ekf_slam/scripts/install_world.sh
ros2 launch tb4_ekf_slam sim_slam.launch.py world:=slam_mixed noise_scale:=1.0
```

The simulated robot follows a waypoint loop automatically. In [RViz](rviz/slam.rviz), watch what happens after each turn. A small heading error can make the red path drift sideways as the robot moves forward.

| Path | What it shows |
| --- | --- |
| Green | Actual trajectory in Gazebo |
| Red | Dead reckoning from odometry alone |
| Orange | EKF estimate after LiDAR corrections |
| Cyan | Planned waypoint loop |

For a simpler arena with eight poles, use `world:=slam_landmarks`. Add `drive:=false` for manual control or `rviz:=false` to skip RViz. In a new terminal, source both `/opt/ros/humble/setup.bash` and `~/ekf_ws/install/setup.bash` before launching.

## Offline results

In the [noisy run](validation/parameterized_noisy.txt), dead reckoning finished **2.45 m** from the true position. The EKF finished **2.6 cm** away. Here is how the position error changed over that lap.

| Simulated time | Dead reckoning | EKF-SLAM |
| --- | ---: | ---: |
| 60 s | 1.536 m | 0.031 m |
| 120 s | 2.345 m | 0.034 m |
| 167 s · finish | 2.45 m | 0.026 m |

The filter mapped **23 landmarks across all 9 objects**. A single box can contribute several corners, which is why the map contains more landmarks than objects.

These figures come from one synthetic lap in `slam_mixed`. The offline waypoint controller uses the true simulated pose to steer. The EKF estimates pose independently from odometry and LiDAR. The [run without added odometry noise](validation/parameterized_noise_free.txt) provides a baseline.

## How it works

1. **Predict motion.** [slam_node.py](tb4_ekf_slam/slam_node.py) aligns messages from `/odom` and `/scan` by timestamp. The filter uses odometry to predict the robot's pose and uncertainty.
2. **Extract landmarks.** [feature_extraction.py](tb4_ekf_slam/feature_extraction.py) groups nearby LiDAR returns and estimates the range and bearing to circle centres, corners and the centroids of compact clusters.
3. **Match and correct.** [EKF.py](tb4_ekf_slam/EKF.py) checks how closely each observation matches a predicted landmark, accounting for uncertainty. A match updates the robot and map together. New features need repeated observations before they enter the map.

A separate [waypoint controller](tb4_ekf_slam/track_logic.py) steers towards the next waypoint and slows down during turns. It follows a predefined route and has no obstacle avoidance.

## Configuration

Edit [sim.yaml](config/sim.yaml) for simulation or [real.yaml](config/real.yaml) for hardware. Restart the launch after changing parameters.

| Parameter | What it controls |
| --- | --- |
| `noise_scale` | How much artificial drift to add to odometry |
| `q_rate` | How quickly uncertainty in position and heading grows during prediction |
| `r_var` | Assumed variances of LiDAR range and bearing measurements |
| `gate_match`, `gate_new` | When to match a landmark, ignore an ambiguous observation or consider a new one |
| `confirm_hits` | Number of observations needed to confirm an ordinary landmark candidate |

## Physical TurtleBot 4

Build and source the package using the robot’s ROS 2 installation. With the robot’s bringup running, check `/odom`, `/scan` and the transform from the robot base to the LiDAR. To run SLAM without automatic driving or RViz, use the following command.

```bash
ros2 launch tb4_ekf_slam real_slam.launch.py drive:=false rviz:=false
```

## Tests

The [validation script](scripts/run_validation.sh) runs the configuration tests and both offline experiments.

```bash
cd ~/ekf_ws/src/tb4_ekf_slam
bash scripts/run_validation.sh
```

With the workspace layout above, the script writes fresh reports to `~/ekf_ws/validation/`. The [reports in the repository](validation/) stay unchanged.

## License

[MIT](LICENSE)
