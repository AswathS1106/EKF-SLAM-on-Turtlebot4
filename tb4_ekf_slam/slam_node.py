#!/usr/bin/env python3
"""
ROS 2 node: EKF-SLAM i.e. EKF.py) + LIDAR landmark extraction. Same node for sim and real TB4.

Subscribes : /odom, /scan, (sim only) ground-truth pose /model/turtlebot4/pose
Publishes  : ekf_slam/pose, ekf_slam/landmarks, ekf_slam/truth, ekf_slam/path_{est,truth,dr}, TF slam_map -> odom

What is new vs the first version
  * scans are processed when odometry has caught up with the scan time stamp (no pose/scan time mismatch)
  * ground-truth robot pose from Gazebo -> numeric pose error (EKF vs truth vs dead-reckoning) every 3 s
  * ground truth also fixes the truth-marker frame (works for any spawn pose)
  * paths: EKF (orange), truth (green), dead-reckoning (red) to compare in RViz
  * noise_scale parameter (0 = use Gazebo odometry as is; 1 = inject the noise below)
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseStamped, TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster, Buffer, TransformListener, TransformException

from tb4_ekf_slam.EKF import EKFSLAM, wrap
from tb4_ekf_slam.feature_extraction import extract_features, FParams
from tb4_ekf_slam import layout as layout_mod
from tb4_ekf_slam.tuning import (EKF_DEFAULTS, FEATURE_DEFAULTS,
                                feature_kwargs, ekf_kwargs)


def yaw_from_quat(q):
    return np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class SlamNode(Node):
    def __init__(self):
        super().__init__("ekf_slam_node")
        # Declare startup ROS parameters for topics, frames, extraction, noise, and EKF behavior.
        d = self.declare_parameter
        d("odom_topic", "/odom")
        d("scan_topic", "/scan")
        d("truth_topic", "")                   # sim: /model/turtlebot4/pose ; real robot: leave empty
        d("truth_model", "turtlebot4")
        d("map_frame", "slam_map")
        d("base_frame", "base_link")
        d("q_rate", [0.02, 0.02, 0.01])        # variance per SECOND (EKF.py scales Q by dt)
        d("r_var", [0.003, 0.005])             # range [m^2], bearing [rad^2]
        d("lidar_dx", 0.0)                     # fallback only: the real offset is read from TF
        d("lidar_dy", 0.0)
        d("lidar_yaw", 0.0)
        d("min_travel", 0.02)                  # skip updates while stationary [m]
        d("min_rot", 0.02)                     # [rad]
        d("max_range", 5.0)                  # generic: round/corner objects (lidar reaches 12 m)
        d("blob_max_range", 3.0)             # generic: centroid features only trusted this close
        d("structure_range", 6.0)            # generic: wall corners
        d("min_range", 0.30)
        d("layout", "slam_landmarks")        # sim only: which ground-truth layout matches the running world
        d("radius_hint", 0.0)                # generic: optional cylinder radius to sharpen round landmarks (0 = none)
        d("blind_from_deg", 0.0)             # lidar-frame bearing range [from, to] deg whose returns are discarded
        d("blind_to_deg", 0.0)               #   (sim: the Gazebo GPU lidar produces ghost returns at -174..-152 deg); equal = off
        d("min_size", 0.08)                  # generic: smallest object extent [m]
        d("max_size", 1.5)                   # generic: larger clusters are treated as walls [m]
        d("show_truth", False)
        d("noise_scale", 0.0)                  # 0 = no injected odometry error, 1 = full values below
        d("noise_v_std", 0.02)
        d("noise_w_std", 0.02)
        d("w_bias", 0.01)

        d('odom_frame', 'odom')
        d('initial_dt', 0.01)
        d('initial_cov_diag', [0.0, 0.0, 0.0])
        d('max_odom_gap', 0.5)
        d('rng_seed', 1)
        d('use_lidar_tf', True)
        d('measurement_range_floor', 0.3)
        d('report_period', 3.0)
        d('path_publish_period', 1.0)
        d('path_min_spacing', 0.05)
        d('path_max_points', 4000)
        d('false_detection_tol', 0.35)
        d('map_score_tol', 0.3)
        d('false_log_limit', 60)
        # Preserve the pre-existing ROS parameter names and defaults.
        for name, value in {**FEATURE_DEFAULTS, **EKF_DEFAULTS}.items():
            if not self.has_parameter(name):
                d(name, value)
        # Read the resolved parameter values after declaration (including YAML/launch overrides).
        g = lambda k: self.get_parameter(k).value
        values = {name: g(name) for name in set(FEATURE_DEFAULTS) | set(EKF_DEFAULTS)}

        # Validate dimensions and signs before constructing diagonal covariance matrices.
        q, r, p0 = (np.asarray(g(k), dtype=float) for k in ("q_rate", "r_var", "initial_cov_diag"))
        if any(a.shape != (n,) or not np.all(np.isfinite(a)) for a, n in ((q, 3), (r, 2), (p0, 3))):
            raise ValueError("q_rate and initial_cov_diag require 3 finite values; r_var requires 2")
        if np.any(q < 0) or np.any(p0 < 0) or np.any(r <= 0):
            raise ValueError("q_rate and initial_cov_diag must be nonnegative; r_var must be positive")
        if not 0 < values["gate_match"] <= values["gate_new"]:
            raise ValueError("Require 0 < gate_match <= gate_new")
        if values["candidate_limit"] < 1 or g("path_max_points") < 1:
            raise ValueError("candidate_limit and path_max_points must be positive")
        # Create the joint robot/landmark filter; Q is a pose variance rate, R is range/bearing variance.
        self.ekf = EKFSLAM(np.diag(q), np.diag(r), g("initial_dt"), **ekf_kwargs(values))
        self.ekf.sigma = np.diag(p0)
        # Construct the shape-agnostic extractor from the YAML settings.
        self.fp = FParams(**feature_kwargs(values))
        self.odom_frame = g("odom_frame")
        self.max_odom_gap = g("max_odom_gap")
        self.use_lidar_tf = g("use_lidar_tf")
        self.measurement_range_floor = g("measurement_range_floor")
        self.report_period = g("report_period")
        self.path_min_spacing = g("path_min_spacing")
        self.path_max_points = g("path_max_points")
        self.false_detection_tol = g("false_detection_tol")
        self.map_score_tol = g("map_score_tol")
        self.false_log_limit = g("false_log_limit")
        # Load simulation reference geometry for diagnostics, not for EKF prediction or correction.
        self.objs = layout_mod.objects(g("layout"))               # ground truth (sim only)
        self.truth_pts = layout_mod.truth_points(self.objs)
        self.lidar_off = (g("lidar_dx"), g("lidar_dy"), g("lidar_yaw"))
        self.lidar_off_from_tf = False
        self.map_frame, self.base_frame = g("map_frame"), g("base_frame")
        self.min_travel, self.min_rot = g("min_travel"), g("min_rot")
        k = g("noise_scale")
        self.noise = (k * g("noise_v_std"), k * g("noise_w_std"), k * g("w_bias"))
        self.rng = np.random.default_rng(g("rng_seed"))
        self.show_truth = g("show_truth")
        self.truth_model = g("truth_model")

        # Initialize timing, motion accumulated since correction, scan buffering and comparison poses.
        self.last_t = None
        self.odom_pose = (0.0, 0.0, 0.0)
        self.travel = 0.0
        self.rot = 0.0
        self.pending = None                    # newest scan waiting for odometry to reach its time stamp
        self.dr = np.zeros(3)                  # dead-reckoned pose (same noisy twist, no landmarks)
        self.truth0 = None                     # first ground-truth pose in the world frame
        self.truth_start = None                # latest ground-truth pose expressed in the robot START frame
        self.truth_lm = None                   # Nx3 [x, y, tol] reference points in the start frame
        self.objs_start = None                 # objects in the start frame (for markers / coverage)
        self.truth_warned = False
        self.scan_logged = False
        # Accumulate extraction and association statistics between periodic reports.
        self.acc = dict(scans=0, det=0, matched=0, cand=0, created=0,
                        valid=0, near=0, clusters=0, short=0, wide=0,
                        no_edge=0, far=0, size=0, false_det=0, n_round=0, n_corner=0, n_blob=0)
        self.false_logged = 0                  # how many false detections were described in detail so far
        self.paths = {n: Path() for n in ("est", "truth", "dr")}
        for p in self.paths.values():
            p.header.frame_id = self.map_frame

        # Listen for sensor mounting transforms and broadcast the EKF correction to odometry.
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_br = TransformBroadcaster(self)
        # Publish estimates and visualization markers; register odometry and LiDAR callbacks.
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "ekf_slam/pose", 10)
        self.lm_pub = self.create_publisher(MarkerArray, "ekf_slam/landmarks", 10)
        self.truth_pub = self.create_publisher(MarkerArray, "ekf_slam/truth", 10)
        self.det_pub = self.create_publisher(MarkerArray, "ekf_slam/detections", 10)
        self.path_pub = {n: self.create_publisher(Path, f"ekf_slam/path_{n}", 10) for n in self.paths}
        self.create_subscription(Odometry, g("odom_topic"), self.odom_cb, qos_profile_sensor_data)
        self.create_subscription(LaserScan, g("scan_topic"), self.scan_cb, qos_profile_sensor_data)
        if g("truth_topic"):
            self.create_subscription(TFMessage, g("truth_topic"), self.truth_cb, qos_profile_sensor_data)
        self.create_timer(self.report_period, self.report)
        self.create_timer(g("path_publish_period"), self.publish_paths)
        self.get_logger().info(f"EKF-SLAM node up | injected odom noise (v,w,bias) = {self.noise}")

    # ---------------- helpers ----------------
    # The first three state entries are x, y, heading; remaining entries are landmark coordinate pairs.
    def robot_pose(self):
        return self.ekf.mu[0, 0], self.ekf.mu[1, 0], self.ekf.mu[2, 0]

    def landmark_positions(self):
        return self.ekf.mu[3:, 0].reshape(-1, 2)

    # Express world coordinates in the robot initial frame by translating and rotating by minus initial heading.
    def to_start(self, x, y):
        x0, y0, th0 = self.truth0
        c, s_ = np.cos(-th0), np.sin(-th0)
        return c * (x - x0) - s_ * (y - y0), s_ * (x - x0) + c * (y - y0)

    def truth_landmarks_start(self):
        """Ground-truth reference points [x, y, tol] expressed in the robot START frame (= SLAM frame)."""
        if self.truth0 is None:
            return None
        if self.truth_lm is None:
            rows = [(*self.to_start(x, y), tol) for x, y, tol, _ in self.truth_pts]
            self.truth_lm = np.array(rows)
            self.objs_start = []
            for o in self.objs:
                ox, oy = self.to_start(o["x"], o["y"])
                self.objs_start.append(dict(o, x=ox, y=oy, yaw=wrap(o.get("yaw", 0.0) - self.truth0[2]),
                                            circ=layout_mod.circumradius(o)))
        return self.truth_lm

    def gap_to_truth(self, xy):
        """Distance from each point to the nearest legitimate reference point (minus its tolerance, >=0)."""
        tl = self.truth_landmarks_start()
        return np.array([max(0.0, float(np.min(np.hypot(tl[:, 0] - x, tl[:, 1] - y) - tl[:, 2]))) for x, y in xy])

    def raw_error_to_truth(self, xy, kinds):
        """TRUE landmark error [m]: distance to the nearest exact reference point (cylinder centre / box corner / room
        corner). gap_to_truth() subtracts a tolerance and clips at 0, so it prints 0.00 even for 5 cm of error.
        Blobs are skipped (their reference point is a face centroid, not an exact point)."""
        tl = self.truth_landmarks_start()
        tight = tl[tl[:, 2] <= 0.06]
        return np.array([float(np.min(np.hypot(tight[:, 0] - x, tight[:, 1] - y)))
                         for (x, y), k in zip(xy, kinds) if k != "blob"])

    # ---------------- ground truth (sim) ----------------
    # Capture simulator truth for comparison only; transform it into the initial robot frame.
    def truth_cb(self, msg: TFMessage):
        for tr in msg.transforms:
            n = tr.child_frame_id
            if n == self.truth_model or n.endswith("/" + self.truth_model):
                p = (tr.transform.translation.x, tr.transform.translation.y,
                     yaw_from_quat(tr.transform.rotation))
                if self.truth0 is None:
                    self.truth0 = p
                    self.get_logger().info(f"Ground-truth start pose (world frame): x={p[0]:.2f} y={p[1]:.2f} yaw={p[2]:.2f}")
                x0, y0, th0 = self.truth0
                c, s = np.cos(-th0), np.sin(-th0)
                dx, dy = p[0] - x0, p[1] - y0
                self.truth_start = np.array([c * dx - s * dy, s * dx + c * dy, wrap(p[2] - th0)])
                return
        if not self.truth_warned:
            self.truth_warned = True
            names = [t.child_frame_id for t in msg.transforms][:10]
            self.get_logger().warn(f"Ground-truth topic has no transform named '{self.truth_model}'. Seen: {names}")

    # ---------------- prediction from odometry twist ----------------
    # Use timestamped odometry twist as the motion input, while retaining the raw odom pose for TF.
    def odom_cb(self, msg: Odometry):
        t = sec(msg.header.stamp)
        self.odom_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                          yaw_from_quat(msg.pose.pose.orientation))
        # The first odometry message establishes time; reject subsequent nonpositive or excessively large steps.
        if self.last_t is None:
            self.last_t = t
            return
        dt = t - self.last_t
        self.last_t = t
        if dt <= 0.0 or dt > self.max_odom_gap:
            return
        # Read forward and yaw velocities, optionally injecting repeatable Gaussian noise and heading-rate bias.
        v = msg.twist.twist.linear.x
        w = msg.twist.twist.angular.z
        sv, sw, bias = self.noise                      # simulated odometry error (all zero by default)
        v += self.rng.normal(0, sv) if sv else 0.0
        w += (self.rng.normal(0, sw) if sw else 0.0) + bias
        # Propagate EKF pose and covariance with the measured twist and actual elapsed time.
        self.ekf.prediction_update(np.array([[v], [w]]), dt)
        th = self.dr[2]                                # dead reckoning with the same (noisy) twist
        self.dr += [v * np.cos(th + 0.5 * w * dt) * dt, v * np.sin(th + 0.5 * w * dt) * dt, w * dt]
        # Accumulate absolute translation and rotation to avoid repeatedly fusing nearly identical stationary scans.
        self.travel += abs(v) * dt
        self.rot += abs(w) * dt
        self.publish_tf(msg.header.stamp)
        # NEW: run a waiting scan as soon as odometry has reached the scan's time stamp
        if self.pending is not None and sec(self.pending.header.stamp) <= t:
            scan, self.pending = self.pending, None
            self.process_scan(scan)

    # ---------------- scans ----------------
    # Store only the newest pending scan; an odometry callback processes it when its timestamp is reached.
    def scan_cb(self, scan: LaserScan):
        if not self.scan_logged:
            self.scan_logged = True
            n = len(scan.ranges)
            self.get_logger().info(
                f"First scan: frame={scan.header.frame_id} n={n} angle=[{scan.angle_min:.2f},{scan.angle_max:.2f}] "
                f"inc={np.degrees(scan.angle_increment):.2f} deg range=[{scan.range_min:.2f},{scan.range_max:.1f}] m")
        if self.last_t is not None:
            self.pending = scan

    def update_lidar_offset(self, frame_id):
        """Real lidar pose in base_link from TF (works for sim and real robot)."""
        # Use the configured fallback offsets until the fixed LiDAR-to-base transform becomes available.
        if not self.use_lidar_tf or self.lidar_off_from_tf:
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, frame_id, rclpy.time.Time())
        except TransformException as e:
            self.get_logger().warn(f"No TF {self.base_frame}->{frame_id} yet, using parameter offsets ({e})",
                                   throttle_duration_sec=5.0)
            return
        tr = tf.transform.translation
        self.lidar_off = (tr.x, tr.y, yaw_from_quat(tf.transform.rotation))
        self.lidar_off_from_tf = True
        self.get_logger().info(f"Lidar pose in {self.base_frame} from TF: dx={tr.x:.3f} dy={tr.y:.3f} yaw={np.degrees(self.lidar_off[2]):.1f} deg")

    # Main correction pipeline: sensor alignment, motion gate, extraction, frame conversion, EKF update and publication.
    def process_scan(self, scan: LaserScan):
        self.update_lidar_offset(scan.header.frame_id)
        if self.travel < self.min_travel and self.rot < self.min_rot:
            return   # stationary: re-fusing the same scan makes the EKF overconfident
        # Keep extractor statistics separate from the measurements that actually enter the EKF.
        det_diag = {}
        # Mask unreliable bearings before segmentation; explicitly mark masked finite returns for the generic extractor.
        scan_ranges = self.mask_blind(scan)
        blind = np.isnan(scan_ranges) & np.isfinite(np.asarray(scan.ranges, dtype=float)) if scan_ranges is not None else None
        feats = extract_features(scan_ranges, scan.angle_min, scan.angle_increment,
                                 scan.range_min, scan.range_max, self.fp, det_diag, blind=blind)
        # Convert Feature objects into an M-by-2 array of range/bearing pairs; retain metadata separately.
        lms = np.array([[f.rng, f.brg] for f in feats], dtype=float).reshape(-1, 2)
        details = [dict(rng=f.rng, brg=f.brg, npts=f.npts, width=f.info.get("extent", 0.0), kind=f.kind,
                        first=f.info.get("first", 0), last=f.info.get("last", 0),
                        left_r=f.info.get("left_r", float("nan")), right_r=f.info.get("right_r", float("nan")))
                   for f in feats]
        # Evaluate detections against simulation truth for debugging, then transform measurements into the robot base frame.
        self.classify_detections(scan, lms, details)
        lms_b = self.lidar_to_base(lms)
        e = self.ekf
        # Snapshot cumulative counters so this scan contribution can be measured after correction.
        m0, c0, n0 = e.n_matched, e.n_candidate_obs, e.n_created
        # Handle an empty measurement set with the ordinary EKF update.
        if len(feats) == 0:
            e.update(lms_b.reshape(-1, 1))
        else:
            rv = self.ekf.R.diagonal()
            # Add feature-dependent range and bearing variance; the distance floor avoids excessive division near zero.
            R_list = [(rv[0] + f.sigma_extra ** 2, rv[1] + (f.sigma_extra / max(b[0], self.measurement_range_floor)) ** 2)
                      for f, b in zip(feats, lms_b)]
            aux = [f.aux + self.lidar_off[2] for f in feats]      # corner bisector: lidar frame -> base frame
            # Pass measurements plus kind, orientation and size metadata to the EKF association/correction logic.
            e.update(lms_b.reshape(-1, 1), R_list, [f.kind for f in feats], aux, [f.size for f in feats])
        # Aggregate diagnostic counts; these do not change the EKF state.
        a = self.acc
        a["scans"] += 1
        a["det"] += len(lms)
        a["valid"] += det_diag.get("valid_returns", 0)
        a["near"] += det_diag.get("valid_under_max_range", 0)
        a["clusters"] += det_diag.get("clusters", 0)
        a["short"] += det_diag.get("short_clusters", 0)
        a["wide"] += det_diag.get("wide_clusters", 0)
        a["no_edge"] += det_diag.get("no_edge_clusters", 0)
        a["far"] += det_diag.get("too_far_clusters", 0)
        a["size"] += det_diag.get("size_clusters", 0)
        for k in ("n_round", "n_corner", "n_blob"):
            a[k] += det_diag.get(k, 0)
        a["false_det"] += self._n_false
        a["matched"] += e.n_matched - m0
        a["cand"] += e.n_candidate_obs - c0
        a["created"] += e.n_created - n0
        # Reset the movement gate after correction and publish updated estimates.
        self.travel = self.rot = 0.0
        self.record_paths(scan.header.stamp)
        self.publish_outputs(scan.header.stamp)

    # Remove configured angular-sector returns to suppress known sensor artifacts.
    def mask_blind(self, scan):
        """Return the ranges with the blind sector (lidar frame) set to NaN (= no return)."""
        a0, a1 = self.get_parameter("blind_from_deg").value, self.get_parameter("blind_to_deg").value
        r = np.asarray(scan.ranges, dtype=float)
        if a0 == a1:
            return r
        ang = np.degrees(scan.angle_min + np.arange(r.size) * scan.angle_increment)
        ang = (ang + 180.0) % 360.0 - 180.0
        lo, hi = (a0 + 180.0) % 360.0 - 180.0, (a1 + 180.0) % 360.0 - 180.0
        inside = (ang >= lo) & (ang <= hi) if lo <= hi else (ang >= lo) | (ang <= hi)
        r = r.copy()
        r[inside] = np.nan
        return r

    def classify_detections(self, scan, lms, details):
        """Debug aid (needs ground truth): is each detection really on an object? Publishes ekf_slam/detections
        (cyan = on an object, magenta = FALSE detection) and logs what the first false ones look like."""
        self._n_false = 0
        if self.truth_landmarks_start() is None or self.truth_start is None or len(lms) == 0:
            return
        # use the TRUE pose so that EKF drift cannot be mistaken for a false detection
        tx, ty, tth = self.truth_start
        b = self.lidar_to_base(lms)
        wa = tth + b[:, 1]
        wx, wy = tx + b[:, 0] * np.cos(wa), ty + b[:, 0] * np.sin(wa)
        gap = self.gap_to_truth(zip(wx, wy))
        false = gap > self.false_detection_tol
        self._n_false = int(false.sum())
        arr = MarkerArray()
        for i, (x, y, f) in enumerate(zip(wx, wy, false)):
            m = Marker()
            m.header.stamp, m.header.frame_id = scan.header.stamp, self.map_frame
            m.ns, m.id, m.type = "det", i, Marker.SPHERE
            m.lifetime.sec = 2
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), 0.6
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.15
            m.color.r, m.color.g, m.color.b, m.color.a = (1.0, 0.0, 1.0, 1.0) if f else (0.0, 1.0, 1.0, 1.0)
            arr.markers.append(m)
        self.det_pub.publish(arr)
        for k in np.flatnonzero(false):
            if self.false_logged >= self.false_log_limit or k >= len(details):
                break
            self.false_logged += 1
            dd = details[k]
            self.get_logger().warn(
                f"FALSE detection #{self.false_logged} [{dd.get('kind', 'unknown')}]: world=({wx[k]:.2f},{wy[k]:.2f}) "
                f"off-object by {gap[k]:.2f} m | lidar range {dd['rng']:.2f} m bearing {np.degrees(dd['brg']):.0f} deg | "
                f"cluster {dd['npts']} pts, width {dd['width']:.2f} m, ray idx {dd['first']}-{dd['last']} of "
                f"{len(scan.ranges)}, neighbour ranges L {dd['left_r']:.2f} R {dd['right_r']:.2f} | true robot pose "
                f"({tx:.2f},{ty:.2f},{np.degrees(tth):.0f} deg)")

    # Convert polar measurements to Cartesian, apply sensor mounting pose, and convert back to base-relative polar coordinates.
    def lidar_to_base(self, lms):
        if lms.shape[0] == 0:
            return lms
        dx, dy, yaw = self.lidar_off
        r, b = lms[:, 0], lms[:, 1]
        x = dx + r * np.cos(b + yaw)
        y = dy + r * np.sin(b + yaw)
        return np.c_[np.hypot(x, y), np.arctan2(y, x)]

    # ---------------- diagnostics ----------------
    # Summarize interval statistics and, when simulator truth exists, compare pose and map accuracy.
    def report(self):
        a, self.acc = self.acc, dict(scans=0, det=0, matched=0, cand=0, created=0,
                                     valid=0, near=0, clusters=0, short=0, wide=0,
                                     no_edge=0, far=0, size=0, false_det=0, n_round=0, n_corner=0, n_blob=0)
        N = self.ekf.get_N()
        if a["scans"] == 0:
            self.get_logger().info(f"no scan processed in the last {self.report_period:g} s (robot stationary / waiting for data) | map N={N}")
            return
        ign = a["det"] - a["matched"] - a["cand"]
        s = (f"scans {a['scans']} det/scan {a['det'] / a['scans']:.1f} | "
             f"valid/scan {a['valid'] / a['scans']:.0f} near/scan {a['near'] / a['scans']:.0f} "
             f"clusters/scan {a['clusters'] / a['scans']:.1f} "
             f"reject(short/wide/edge/far/size)={a['short']}/{a['wide']}/{a['no_edge']}/{a['far']}/{a['size']} | "
             f"matched {a['matched']} candidates {a['cand']} (created {a['created']}) "
             f"ignored {ign} | false det/scan {a['false_det'] / a['scans']:.1f} | "
             f"feat round/corner/blob={a['n_round']}/{a['n_corner']}/{a['n_blob']} | map N={N} (pruned {self.ekf.n_pruned})")
        ts = self.truth_start
        if ts is not None:
            x, y, th = self.robot_pose()
            s += (f" | POSE err: EKF {np.hypot(x - ts[0], y - ts[1]):.2f} m {abs(np.degrees(wrap(th - ts[2]))):.1f} deg,"
                  f" dead-reckon {np.hypot(self.dr[0] - ts[0], self.dr[1] - ts[1]):.2f} m")
        tl = self.truth_landmarks_start()
        if tl is not None and N > 0:
            est = self.landmark_positions()
            gap = self.gap_to_truth(est)
            good = gap <= self.map_score_tol
            kinds = {k: self.ekf.kinds.count(k) for k in ("round", "corner", "blob")}
            unmapped = [o for o in self.objs_start
                        if np.min(np.hypot(est[:, 0] - o["x"], est[:, 1] - o["y"])) > o["circ"] + self.map_score_tol]
            missed = len(unmapped)
            raw = self.raw_error_to_truth(est, self.ekf.kinds)
            s += (f" | MAP: {kinds['round']}r/{kinds['corner']}c/{kinds['blob']}b, true err mean/max "
                  f"{(raw.mean() if raw.size else float('nan')) * 100:.1f}/{(raw.max() if raw.size else float('nan')) * 100:.1f} cm, "
                  f"phantoms {int((~good).sum())}, objects not mapped yet {missed}/{len(self.objs_start)}")
            if unmapped:
                s += " [" + ", ".join(
                    (f"cyl r={o['r']:.2f}" if o["shape"] == "cylinder" else f"box {o['sx']:.2f}x{o['sy']:.2f}")
                    + f"@({o['x']:.1f},{o['y']:.1f})" for o in unmapped) + "]"
        elif self.show_truth and ts is None:
            s += " | (no ground-truth pose yet)"
        self.get_logger().info(s)

    # ---------------- outputs ----------------
    # Compute T_map_odom = T_map_base * inverse(T_odom_base), so RViz and the track driver see the corrected frame.
    def publish_tf(self, stamp):
        x, y, th = self.robot_pose()
        xo, yo, tho = self.odom_pose
        th_mo = th - tho                      # map->odom = T_map_base * inv(T_odom_base)
        c, s = np.cos(th_mo), np.sin(th_mo)
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.map_frame
        tf.child_frame_id = self.odom_frame
        tf.transform.translation.x = float(x - (c * xo - s * yo))
        tf.transform.translation.y = float(y - (s * xo + c * yo))
        tf.transform.rotation.z = float(np.sin(th_mo / 2))
        tf.transform.rotation.w = float(np.cos(th_mo / 2))
        self.tf_br.sendTransform(tf)

    KIND_RGB = {"round": (1.0, 0.4, 0.0), "corner": (1.0, 0.9, 0.0), "blob": (0.7, 0.2, 1.0)}

    # Represent estimated point landmarks with color-coded RViz markers, not physical object meshes.
    def landmark_markers(self, stamp):
        arr = MarkerArray()
        for i, (lx, ly) in enumerate(self.landmark_positions()):
            m = Marker()
            m.header.stamp, m.header.frame_id = stamp, self.map_frame
            m.ns, m.id, m.type = "est", i, Marker.CYLINDER
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(lx), float(ly), 0.25
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.12
            m.scale.z = 0.3
            kind = self.ekf.kinds[i] if i < len(self.ekf.kinds) else "round"
            m.color.r, m.color.g, m.color.b = self.KIND_RGB[kind]
            m.color.a = 1.0
            arr.markers.append(m)
        return arr

    def truth_markers(self, stamp):
        """Ground-truth objects drawn with their real shape: cylinders and boxes."""
        self.truth_landmarks_start()
        arr = MarkerArray()
        for i, o in enumerate(self.objs_start):
            m = Marker()
            m.header.stamp, m.header.frame_id = stamp, self.map_frame
            m.ns, m.id = "truth", i
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(o["x"]), float(o["y"]), 0.25
            yaw = o.get("yaw", 0.0) if o["shape"] == "box" else 0.0
            m.pose.orientation.z, m.pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
            if o["shape"] == "cylinder":
                m.type = Marker.CYLINDER
                m.scale.x = m.scale.y = 2 * o["r"]
            else:
                m.type = Marker.CUBE
                m.scale.x, m.scale.y = o["sx"], o["sy"]
            m.scale.z = 0.5
            m.color.r, m.color.g, m.color.b, m.color.a = 0.0, 0.9, 0.2, 0.5
            arr.markers.append(m)
        return arr

    # Store spaced trajectory samples with a bounded history to limit visualization memory.
    def push_path(self, name, p, stamp):
        path = self.paths[name]
        if path.poses:
            last = path.poses[-1].pose.position
            if np.hypot(p[0] - last.x, p[1] - last.y) < self.path_min_spacing:
                return
        ps = PoseStamped()
        ps.header.stamp, ps.header.frame_id = stamp, self.map_frame
        ps.pose.position.x, ps.pose.position.y = float(p[0]), float(p[1])
        ps.pose.orientation.z, ps.pose.orientation.w = float(np.sin(p[2] / 2)), float(np.cos(p[2] / 2))
        path.poses.append(ps)
        if len(path.poses) > self.path_max_points:
            del path.poses[0]

    # Record EKF, noisy dead reckoning and optional ground-truth trajectories separately.
    def record_paths(self, stamp):
        self.push_path("est", self.robot_pose(), stamp)
        self.push_path("dr", tuple(self.dr), stamp)
        if self.truth_start is not None:
            self.push_path("truth", tuple(self.truth_start), stamp)

    def publish_paths(self):
        for n, p in self.paths.items():
            if p.poses:
                p.header.stamp = p.poses[-1].header.stamp
                self.path_pub[n].publish(p)

    # Publish the planar pose and embed its 3-by-3 covariance in the ROS 6-by-6 pose covariance layout.
    def publish_outputs(self, stamp):
        x, y, th = self.robot_pose()
        p = PoseWithCovarianceStamped()
        p.header.stamp, p.header.frame_id = stamp, self.map_frame
        p.pose.pose.position.x, p.pose.pose.position.y = float(x), float(y)
        p.pose.pose.orientation.z = float(np.sin(th / 2))
        p.pose.pose.orientation.w = float(np.cos(th / 2))
        S = self.ekf.sigma[:3, :3]
        cov = np.zeros(36)
        cov[0], cov[1], cov[6], cov[7] = S[0, 0], S[0, 1], S[1, 0], S[1, 1]
        cov[5], cov[11], cov[30], cov[31], cov[35] = S[0, 2], S[1, 2], S[2, 0], S[2, 1], S[2, 2]
        p.pose.covariance = cov.tolist()
        self.pose_pub.publish(p)
        self.lm_pub.publish(self.landmark_markers(stamp))
        if self.show_truth and self.truth_landmarks_start() is not None:
            self.truth_pub.publish(self.truth_markers(stamp))


# Run the ROS node until shutdown; callbacks perform the actual SLAM work.
def main():
    rclpy.init()
    node = SlamNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as e:
        # rclpy raises this while Ctrl+C tears the context down mid-message; it is harmless then
        if 'Unable to convert call argument' not in str(e):
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
