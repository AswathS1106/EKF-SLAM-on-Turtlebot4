#!/usr/bin/env bash
# The official TB4 launch file only looks for worlds inside its own package, so copy ours there once
# (all worlds in worlds/: slam_landmarks.sdf = 8 poles, slam_mixed.sdf = cylinders + boxes of different sizes).
set -e
SRC="$(cd "$(dirname "$0")/.." && pwd)/worlds"
DEST="$(ros2 pkg prefix turtlebot4_ignition_bringup)/share/turtlebot4_ignition_bringup/worlds"
echo "Copying $SRC/*.sdf -> $DEST"
sudo cp "$SRC"/*.sdf "$DEST/"
echo "Done. Launch with:"
echo "  ros2 launch tb4_ekf_slam sim_slam.launch.py                     # 8 poles"
echo "  ros2 launch tb4_ekf_slam sim_slam.launch.py world:=slam_mixed   # mixed shapes and sizes"
