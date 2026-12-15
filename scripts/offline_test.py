#!/usr/bin/env python3
"""Dry run WITHOUT ROS/Gazebo: ray-cast a 640-ray lidar in the chosen world, drive the real TRACK with the real
controller, run extractor + EKF and score the map against the ground truth.

  python3 scripts/offline_test.py [--layout slam_mixed|slam_landmarks]
                                  [--noise 1.0] [--ghosts] [--hint 0.0] [--seed 3]

  --ghosts       : inject Gazebo-like ghost returns (3-6 ray spikes at ~half range)
"""
import argparse, os, sys
import numpy as np
# Add the package root to the import path so this script can run directly without a ROS installation.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tb4_ekf_slam.EKF import EKFSLAM
from tb4_ekf_slam.feature_extraction import extract_features, FParams
from tb4_ekf_slam import layout as L
from tb4_ekf_slam.track_logic import control
from tb4_ekf_slam.tuning import feature_kwargs, ekf_kwargs
from pathlib import Path

# Parse experiment settings from command-line options; None lets a YAML profile supply the value.
ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "sim.yaml"), help="ROS YAML profile (default: config/sim.yaml); synthetic timing and sensor geometry remain unchanged")
ap.add_argument("--layout", default=None)
ap.add_argument("--noise", type=float, default=None)
ap.add_argument("--ghosts", action="store_true", help="ghost returns confined to rays 10-50 (what the Gazebo log shows)")
ap.add_argument("--ghosts-anywhere", action="store_true", help="3 random 3-6 ray ghosts anywhere in the scan (harsher, unrealistic)")
ap.add_argument("--blind", action="store_true", help="discard lidar bearings -180..-150 deg (the launch default)")
ap.add_argument("--no-prune", action="store_true")
ap.add_argument("--hint", type=float, default=None, help="generic mode: optional radius hint for cylinders")
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--laps", type=int, default=None)
ap.add_argument("--max-range", type=float, default=None, help="override extractor max_range")
ap.add_argument("--hits", type=int, default=None)
ap.add_argument("--travel", type=float, default=None)
ap.add_argument("--rot", type=float, default=None)
args = ap.parse_args()
# Read the same parameter groups as the ROS nodes, but do not start ROS or Gazebo.
cfg, driver_cfg = {}, {}
if args.config:
    import yaml
    document = yaml.safe_load(Path(args.config).read_text())
    cfg = document["ekf_slam_node"]["ros__parameters"]
    driver_cfg = document.get("track_driver", {}).get("ros__parameters", {})
# Priority: explicit command-line argument > YAML value > historical offline default.
for attr, key, default in [("layout", "layout", "slam_mixed"), 
                           ("noise", "noise_scale", 1.0), ("hint", "radius_hint", 0.0),
                           ("seed", "rng_seed", 3)]:
    if getattr(args, attr) is None:
        setattr(args, attr, cfg.get(key, default))
if args.laps is None:
    args.laps = driver_cfg.get("laps", 2)
# Forward only the parameters accepted by the shared waypoint controller.
control_kwargs = {k: driver_cfg[k] for k in ("v_max", "w_max", "k_w", "tol", "turn_only_angle",
                                              "slow_distance", "min_speed_fraction") if k in driver_cfg}
# The legacy --blind flag still masks the original 54 bins. A YAML profile can specify an angular sector.
def blind_mask(n):
    if args.blind:
        return np.arange(n) < 54
    a0, a1 = cfg.get("blind_from_deg", 0.0), cfg.get("blind_to_deg", 0.0)
    if a0 == a1:
        return None
    ang = np.arange(n) * 360.0 / n - 180.0
    lo, hi = (a0 + 180.0) % 360.0 - 180.0, (a1 + 180.0) % 360.0 - 180.0
    return (ang >= lo) & (ang <= hi) if lo <= hi else (ang >= lo) | (ang <= hi)


# Seed the random generator for repeatable synthetic odometry and LiDAR noise.
rng = np.random.default_rng(args.seed)
# Use the known arena geometry to generate scans and score the map; the EKF itself is not given these object positions.
OBJS = L.objects(args.layout)
TRUTH = L.truth_points(OBJS)
TRACK = L.TRACK
if "waypoints" in driver_cfg:
    wp = driver_cfg["waypoints"]
    if len(wp) < 2 or len(wp) % 2:
        raise ValueError("waypoints must contain x,y pairs")
    TRACK = list(zip(wp[::2], wp[1::2]))
H = L.WALL_INNER


# Ray/rectangle intersection: compute entry and exit distances along each ray using the x and y bounds.
def _slab(ox, oy, dx, dy, hx, hy, inside=False):
    with np.errstate(divide="ignore", invalid="ignore"):
        tx1, tx2 = (-hx - ox) / dx, (hx - ox) / dx
        ty1, ty2 = (-hy - oy) / dy, (hy - oy) / dy
    tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
    tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
    # For the enclosing arena, use the positive exit distance rather than the entry distance.
    if inside:
        return np.where(tmax > 0, tmax, np.inf)
    return np.where((tmax >= tmin) & (tmin > 0), tmin, np.inf)


def cast(pose, n=640, rmin=0.15, rmax=12.0):
    """Vectorised 2-D ray caster: cylinders, oriented boxes, arena walls."""
    # Create equally spaced beams in world coordinates using the true robot pose; returned bearings remain robot-relative.
    x, y, th = pose
    ang = th - np.pi + np.arange(n) * 2 * np.pi / n
    d = np.c_[np.cos(ang), np.sin(ang)]
    best = np.full(n, np.inf)
    for o in OBJS:
        # Solve the ray-circle quadratic and retain the nearest positive intersection.
        if o["shape"] == "cylinder":
            f = np.array([x - o["x"], y - o["y"]])
            b = d @ f
            disc = b * b - (f @ f - o["r"] ** 2)
            ok = disc >= 0
            t = np.where(ok, -b - np.sqrt(np.where(ok, disc, 0)), np.inf)
            best = np.minimum(best, np.where(t > 0, t, np.inf))
        else:
            # Rotate the ray origin and direction into the box local frame, where the rectangle is axis aligned.
            c, s = np.cos(-o["yaw"]), np.sin(-o["yaw"])
            ox, oy = c * (x - o["x"]) - s * (y - o["y"]), s * (x - o["x"]) + c * (y - o["y"])
            dx, dy = c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]
            best = np.minimum(best, _slab(ox, oy, dx, dy, o["sx"] / 2, o["sy"] / 2))
    # Keep the nearest hit across objects and walls; apply sensor limits and 1 cm standard-deviation range noise.
    best = np.minimum(best, _slab(x, y, d[:, 0], d[:, 1], H, H, inside=True))
    out = np.where((best >= rmin) & (best <= rmax), best + rng.normal(0, 0.01, n), np.inf)
    if args.ghosts_anywhere:   # random ghosts anywhere, 3-6 rays wide, ~half range
        for start in [38] + [int(k) for k in rng.integers(0, n, 2)]:
            for i in range(start, min(start + int(rng.integers(3, 7)) + 1, n)):
                if np.isfinite(out[i]):
                    out[i] *= 0.55
    if args.ghosts:   # persistent: in rays 11-49 every FAR return (>3 m) appears at ~55 % of its range (a half-scale copy
        zone = np.arange(11, 50)          # of the wall that slides through the world as the robot moves) - as in the Gazebo log
        far = np.isfinite(out[zone]) & (out[zone] > 3.0)
        out[zone[far]] *= 0.55
    mask = blind_mask(n)
    if mask is not None:
        out[mask] = np.inf
    return out, -np.pi, 2 * np.pi / n


# Construct measurement/process covariance from the profile or historical defaults. Q_SCALE is an optional process-noise multiplier.
R_VAR = cfg.get("r_var", (0.003, 0.005))
# Advance motion every 0.05 s (20 Hz); generate one scan every five motion steps (4 Hz).
dt, scan_every = 0.05, 5
# noise_scale controls injected odometry noise and angular bias, not the synthetic LiDAR noise.
nv, nw, bias = (cfg.get(k, default) * args.noise for k, default in [("noise_v_std", 0.02), ("noise_w_std", 0.02), ("w_bias", 0.01)])
QS = float(os.environ.get("Q_SCALE", "1"))
ekf = EKFSLAM(np.diag(cfg.get("q_rate", [0.02, 0.02, 0.01])) * QS, np.diag(R_VAR), dt, **ekf_kwargs(cfg))
ekf.sigma = np.diag(cfg.get("initial_cov_diag", [0.0, 0.0, 0.0]))
# Translate YAML names into generic extractor constructor arguments; explicit CLI range/radius hints take precedence.
feature_options = feature_kwargs(cfg)
feature_options["radius_hint"] = args.hint
if args.max_range is not None:
    feature_options["max_range"] = args.max_range
fp = FParams(**feature_options)
max_he, he_sum, he_n = 0.0, 0.0, 0
if args.no_prune: ekf.prune_misses = 10**9
if args.hits is not None: ekf.confirm_hits = args.hits
if args.travel is not None: ekf.cand_min_travel = args.travel
if args.rot is not None: ekf.cand_min_rot = args.rot
# Maintain three separate poses: true simulated pose, noisy dead reckoning (dr), and corrected EKF state.
pose = np.array([-0.35, 0.0, -2.95]); dr = pose.copy()
ekf.mu[:3, 0] = pose
wp_i, lap, t, step = 0, 0, 0.0, 0
det = []
ctr = np.array([[o["x"], o["y"]] for o in OBJS])
crad = np.array([L.circumradius(o) for o in OBJS])
print(f"layout={args.layout} ({len(OBJS)} objects) extractor=generic noise={args.noise} ghosts={args.ghosts}  "
      f"track clearance {L.min_clearance(OBJS, TRACK):.2f} m")
# Simulate until the requested laps finish or the simulated-time limit is reached.
while lap < args.laps and t < 900:
    # Use the same controller as the ROS track driver, but feed it the true simulated pose rather than live odometry/TF.
    v, w, reached = control(pose, TRACK[wp_i], **control_kwargs)
    if reached:
        wp_i += 1
        if wp_i >= len(TRACK): wp_i, lap = 0, lap + 1
        continue
    # Integrate ideal commanded motion with midpoint heading to obtain ground truth.
    pose += [v * np.cos(pose[2] + 0.5 * w * dt) * dt, v * np.sin(pose[2] + 0.5 * w * dt) * dt, w * dt]
    # Corrupt the velocity observations and feed the same noisy values to dead reckoning and EKF prediction.
    vn = v + rng.normal(0, nv); wn = w + rng.normal(0, nw) + bias
    dr += [vn * np.cos(dr[2]) * dt, vn * np.sin(dr[2]) * dt, wn * dt]
    ekf.prediction_update(np.array([[vn], [wn]]), dt)
    t += dt; step += 1
    # Perform measurement correction at scan cadence while moving, rather than at every motion step.
    if step % scan_every == 0 and (abs(v) > 1e-3 or abs(w) > 1e-3):
        # Record wrapped absolute heading error before this scan correction, in degrees.
        he = abs(np.degrees((ekf.mu[2, 0] - pose[2] + np.pi) % (2 * np.pi) - np.pi)); max_he = max(max_he, he); he_sum += he; he_n += 1
        r, amin, inc = cast(pose)
        fs = extract_features(r, amin, inc, 0.15, 12.0, fp, blind=blind_mask(r.size))
        det.append(len(fs))
        if fs:
            # Stack measurements as [range1, bearing1, range2, bearing2, ...] for the EKF.
            Z = np.array([[f.rng, f.brg] for f in fs]).reshape(-1, 1)
            # Increase each feature measurement variance using its extra spatial uncertainty; convert to bearing uncertainty using distance.
            Rl = [(R_VAR[0] + f.sigma_extra ** 2, R_VAR[1] + (f.sigma_extra / max(f.rng, cfg.get("measurement_range_floor", 0.3))) ** 2) for f in fs]
            ekf.update(Z, Rl, [f.kind for f in fs], [f.aux for f in fs], [f.size for f in fs])
    # Print intermediate error metrics every 60 seconds of simulated time.
    if step % int(60 / dt) == 0:
        e = np.linalg.norm(ekf.mu[:2, 0] - pose[:2]); d = np.linalg.norm(dr[:2] - pose[:2])
        print(f"t={t:5.0f}s lap {lap} wp {wp_i:2d} | EKF err {e:.3f} m | dead-reckon err {d:.3f} m | landmarks {ekf.get_N()}")

# ------------------------------------------------------------------ scoring
# Extract the estimated landmark x,y pairs from the joint EKF state after the robot pose.
est = ekf.mu[3:, 0].reshape(-1, 2)
tp = np.array([[a, b] for a, b, _, _ in TRUTH]); tol = np.array([c for _, _, c, _ in TRUTH])
# Score proximity to known reference points after allowing their individual tolerances; this is not exact landmark RMSE.
gap = np.array([np.min(np.linalg.norm(tp - e, axis=1) - tol) for e in est]) if len(est) else np.array([])
good = gap <= 0.30
# Count an object as covered if an estimated landmark lies within its circumradius plus 0.30 m.
covered = [bool(len(est) and np.min(np.linalg.norm(est - c, axis=1)) <= cr + 0.30) for c, cr in zip(ctr, crad)]
# Report landmark types, pose error, false landmarks and association/candidate counters for comparison.
kinds = {k: ekf.kinds.count(k) for k in ("round", "corner", "blob")}
print(f"\nfinished {lap} laps in {t:.0f} s")
print(f"final pose err EKF {np.linalg.norm(ekf.mu[:2,0]-pose[:2]):.3f} m, "
      f"{abs(np.degrees((ekf.mu[2,0]-pose[2]+np.pi)%(2*np.pi)-np.pi)):.1f} deg | dead-reckoning {np.linalg.norm(dr[:2]-pose[:2]):.2f} m")
print(f"heading error over the run: mean {he_sum/max(he_n,1):.1f} deg, MAX {max_he:.1f} deg")
print(f"landmarks in map {len(est)} {kinds} | on-object {int(good.sum())} | PHANTOMS {int((~good).sum())} | "
      f"objects covered {sum(covered)}/{len(OBJS)}")
print(f"mean detections/scan {np.mean(det):.2f}; EKF counters: matched {ekf.n_matched}, candidate obs {ekf.n_candidate_obs}, "
      f"created {ekf.n_created}, pruned {ekf.n_pruned}, duplicates blocked {ekf.n_dup_blocked}")
for i, (o, c) in enumerate(zip(OBJS, covered)):
    desc = f"cyl r={o['r']:.2f}" if o["shape"] == "cylinder" else f"box {o['sx']:.2f}x{o['sy']:.2f}"
    n_on = int(sum(1 for (a, b), g in zip(est, good) if g and np.hypot(a - o['x'], b - o['y']) <= crad[i] + 0.3))
    print(f"  obj{i} {desc:14s} at ({o['x']:.1f},{o['y']:.1f}) -> {'mapped' if c else 'MISSED'} ({n_on} landmarks)")
if (~good).any():
    print("  phantom positions:", [(round(float(a), 2), round(float(b), 2)) for (a, b), g in zip(est, good) if not g])
