#!/usr/bin/env bash
# Record ~90 s of raw sensor data while the sim runs, so the extractor can be replayed offline.
# Usage (second terminal, after sourcing ROS + workspace):  bash scripts/record_bag.sh
cd /tmp && rm -rf tb4_slam_bag
timeout 90 ros2 bag record -o tb4_slam_bag --use-sim-time /scan /odom /clock /tf /tf_static /truth/poses
cd /tmp && zip -qr tb4_slam_bag.zip tb4_slam_bag && ls -la /tmp/tb4_slam_bag.zip
