"""Pure-python waypoint controller (no ROS) shared by track_driver.py and scripts/offline_test.py."""
import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def to_world(start, p):
    """Waypoint p=(x,y) given in the start frame -> frame in which `start`=(x,y,yaw) is expressed."""
    c, s = np.cos(start[2]), np.sin(start[2])
    return (start[0] + c * p[0] - s * p[1], start[1] + s * p[0] + c * p[1])


def control(pose, target, v_max=0.20, w_max=0.5, k_w=1.5, tol=0.25, turn_only_angle=0.9, slow_distance=0.6, min_speed_fraction=0.35):
    """Returns (v, w, reached). Rotates in place when badly misaligned, slows near the waypoint."""
    dx, dy = target[0] - pose[0], target[1] - pose[1]
    dist = np.hypot(dx, dy)
    if dist < tol:
        return 0.0, 0.0, True
    err = wrap(np.arctan2(dy, dx) - pose[2])
    w = float(np.clip(k_w * err, -w_max, w_max))
    if abs(err) > turn_only_angle:
        v = 0.0
    else:
        v = v_max * max(0.0, np.cos(err)) * float(np.clip(dist / slow_distance, min_speed_fraction, 1.0))
    return v, w, False


def seg_dist(p, a, b):
    a, b, p = map(np.asarray, (a, b, p))
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))
