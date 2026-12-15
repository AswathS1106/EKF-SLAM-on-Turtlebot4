#!/usr/bin/env python3
"""Drive a fixed SLAM-map-frame loop using /odom feedback.

The route in layout.TRACK is expressed in the fixed slam_map/world frame. This matters
when the robot is undocked before this node starts: the first /odom pose is then NOT the
original spawn pose. Targets are transformed slam_map -> odom through the EKF TF before
being passed to the controller.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, Point
from visualization_msgs.msg import Marker
from tf2_ros import Buffer, TransformListener, TransformException
from rclpy.time import Time

from tb4_ekf_slam.layout import TRACK
from tb4_ekf_slam.track_logic import control


# Convert ROS quaternion orientation into planar heading (radians).
def yaw_from_quat(q):
    return np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class TrackDriver(Node):
    def __init__(self):
        super().__init__("track_driver")
        # Declare startup parameters, allowing YAML and launch overrides.
        d = self.declare_parameter
        d("odom_topic", "/odom")
        d("cmd_topic", "/cmd_vel")
        d("map_frame", "slam_map")
        d("odom_frame", "odom")
        d("v_max", 0.15)          # m/s; modest speed while collecting lidar scans
        d("w_max", 0.45)           # rad/s
        d("k_w", 1.5)
        d("tol", 0.20)             # waypoint reached radius [m]
        d("laps", 2)
        d("start_delay", 8.0)      # s after first /odom (lets controllers + TF come up)
        d('turn_only_angle', 0.9)
        d('slow_distance', 0.6)
        d('min_speed_fraction', 0.35)
        d('control_period', 0.05)
        d('track_publish_period', 1.0)
        d('progress_delta', 0.05)
        d('progress_timeout', 25.0)
        d('tf_warn_period', 5.0)
        d('stop_repeats', 5)
        d("waypoints", [float(v) for xy in TRACK for v in xy])
        g = lambda k: self.get_parameter(k).value
        # Collect the seven controller parameters passed to track_logic.control; this node handles ROS plumbing.
        self.p = dict(v_max=g("v_max"), w_max=g("w_max"), k_w=g("k_w"), tol=g("tol"),
                      turn_only_angle=g("turn_only_angle"), slow_distance=g("slow_distance"),
                      min_speed_fraction=g("min_speed_fraction"))
        self.laps, self.start_delay = int(g("laps")), float(g("start_delay"))
        self.map_frame, self.odom_frame = g("map_frame"), g("odom_frame")
        # Convert the flat YAML list [x1,y1,x2,y2,...] into waypoint pairs.
        wp = g("waypoints")
        if len(wp) < 2 or len(wp) % 2:
            raise ValueError("waypoints must contain x,y pairs")
        self.wps = list(zip(wp[::2], wp[1::2]))
        self.progress_delta = g("progress_delta")
        self.progress_timeout = g("progress_timeout")
        self.tf_warn_period = g("tf_warn_period")
        self.stop_repeats = g("stop_repeats")
        # Track the active waypoint index, completed laps and completion flag.
        self.i, self.lap, self.done = 0, 0, False
        self.pose = self.start = self.t_first = None
        self.best, self.t_best = np.inf, 0.0
        # Listen for the EKF map-to-odom transform so map targets can be expressed in the odometry frame.
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Publish linear/angular velocity commands; subscribe to pose feedback and use timers for control and RViz.
        self.cmd_pub = self.create_publisher(Twist, g("cmd_topic"), 10)
        self.mk_pub = self.create_publisher(Marker, "ekf_slam/track", 10)
        self.create_subscription(Odometry, g("odom_topic"), self.odom_cb, qos_profile_sensor_data)
        self.create_timer(g("control_period"), self.tick)
        self.create_timer(g("track_publish_period"), self.publish_track)
        self.get_logger().info(
            f"Track driver ready: {len(self.wps)} map-frame waypoints, {self.laps} laps; "
            f"route frame={self.map_frame}, feedback frame={self.odom_frame}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # Cache the latest odometry pose; the first message also establishes the startup delay reference.
    def odom_cb(self, msg):
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                     yaw_from_quat(msg.pose.pose.orientation))
        if self.start is None:
            self.start, self.t_first = self.pose, self.now()
            self.get_logger().info(
                f"Current post-undock odom pose: {np.round(self.start, 2)}; "
                f"first map waypoint {self.wps[0]} in {self.start_delay:.0f}s")

    def map_target_to_odom(self, point):
        """Transform one (x,y) target from slam_map into odom using latest EKF TF."""
        # Request T_odom_map (the inverse of the EKF broadcast direction) and apply its rotation and translation.
        tf = self.tf_buffer.lookup_transform(self.odom_frame, self.map_frame, Time())
        tr = tf.transform.translation
        yaw = yaw_from_quat(tf.transform.rotation)
        c, s = np.cos(yaw), np.sin(yaw)
        return (tr.x + c * point[0] - s * point[1],
                tr.y + s * point[0] + c * point[1])

    # Send repeated zero-velocity messages to stop at completion or shutdown.
    def stop(self):
        if not rclpy.ok():
            return
        for _ in range(self.stop_repeats):
            self.cmd_pub.publish(Twist())

    # Periodic control loop: wait for feedback, startup delay and usable TF before computing commands.
    def tick(self):
        if self.pose is None or self.done or self.now() - self.t_first < self.start_delay:
            return
        try:
            target = self.map_target_to_odom(self.wps[self.i])
        except TransformException as exc:
            self.get_logger().warn(
                f"Waiting for TF {self.map_frame} -> {self.odom_frame}: {exc}",
                throttle_duration_sec=self.tf_warn_period)
            return

        # The shared controller uses proportional heading correction, saturation, and distance-dependent forward speed; not PID.
        v, w, reached = control(self.pose, target, **self.p)
        # Advance the waypoint or lap when inside the arrival tolerance; stop after the requested laps.
        if reached:
            self.i += 1
            self.best, self.t_best = np.inf, self.now()
            if self.i >= len(self.wps):
                self.i, self.lap = 0, self.lap + 1
                self.get_logger().info(f"Lap {self.lap}/{self.laps} complete")
                if self.lap >= self.laps:
                    self.stop()
                    self.done = True
                    self.get_logger().info("Track finished, robot stopped.")
            return

        # Monitor progress independently of steering; a timeout warns about a possible stall but does not stop the robot.
        dist = np.hypot(target[0] - self.pose[0], target[1] - self.pose[1])
        if dist < self.best - self.progress_delta:
            self.best, self.t_best = dist, self.now()
        elif self.now() - self.t_best > self.progress_timeout:
            self.get_logger().warn(
                f"No progress towards map waypoint {self.i} for {self.progress_timeout:g} s - robot stuck?",
                throttle_duration_sec=self.progress_timeout)
        # Send forward velocity in linear.x and yaw rate in angular.z to the mobile base.
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(v), float(w)
        self.cmd_pub.publish(cmd)

    # Create a visualization-only polyline in the map frame; this marker does not command motion.
    def publish_track(self):
        m = Marker()
        m.header.frame_id, m.header.stamp = self.map_frame, self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = "track", 0, Marker.LINE_STRIP, Marker.ADD
        m.scale.x = 0.03
        m.color.r, m.color.g, m.color.b, m.color.a = 0.2, 0.8, 1.0, 1.0
        m.pose.orientation.w = 1.0
        points = list(self.wps)
        # Draw the connector from the actual post-undock start to the first waypoint.
        # The start is in odom; convert it back to map for a consistent RViz marker.
        if self.start is not None:
            try:
                tf = self.tf_buffer.lookup_transform(self.map_frame, self.odom_frame, Time())
                tr = tf.transform.translation
                yaw = yaw_from_quat(tf.transform.rotation)
                c, s = np.cos(yaw), np.sin(yaw)
                sx = tr.x + c * self.start[0] - s * self.start[1]
                sy = tr.y + s * self.start[0] + c * self.start[1]
                points.insert(0, (sx, sy))
            except TransformException:
                pass  # The fixed route itself can still be displayed before TF is ready.
        # Close the loop visually; all route points are already in map_frame.
        points.append(self.wps[0])
        for x, y in points:
            m.points.append(Point(x=float(x), y=float(y), z=0.02))
        self.mk_pub.publish(m)


# Initialize ROS, spin callbacks, and attempt a stop before destroying the node on exit.
def main():
    rclpy.init()
    node = TrackDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
