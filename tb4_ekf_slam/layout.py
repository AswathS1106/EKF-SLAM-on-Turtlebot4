"""Single source of truth for the simulated worlds (world frame == SLAM frame as long as the robot spawns
at the world origin with yaw 0, which is the TB4 default).

A world ("layout") is a list of objects.  Objects can be ANY mix of
    cylinder : dict(shape="cylinder", x, y, r)
    box      : dict(shape="box", x, y, sx, sy, yaw)      (yaw in radians, sx/sy = full side lengths)
The ground-truth reference points used for evaluation are derived from them (see truth_points()):
    cylinder -> its centre, box -> its four corners (+ its centre, with a generous tolerance, because a
    featureless face can only be tracked by its centroid).
The layout name == Gazebo world name == worlds/<name>.sdf, so launching world:=<name> automatically
selects the matching ground truth.
"""
import math

HEIGHT = 0.5         # m  (objects must cross the lidar plane)
ARENA_HALF = 4.0     # m  (square arena, wall centre lines at +-4 m)
WALL_THICKNESS = 0.1 # m  -> the lidar sees the INNER face at +-(ARENA_HALF - WALL_THICKNESS/2)
WALL_INNER = ARENA_HALF - WALL_THICKNESS / 2


def cyl(x, y, r):
    return dict(shape="cylinder", x=x, y=y, r=r)


def box(x, y, sx, sy, yaw_deg=0.0):
    return dict(shape="box", x=x, y=y, sx=sx, sy=sy, yaw=math.radians(yaw_deg))


# --- original world: 8 identical 20 cm poles (kept for backward compatibility) ---
POLES = [(2.0, 0.0), (1.8, 2.4), (-0.8, 3.0), (-2.0, 1.0),
         (-2.2, -1.2), (-0.5, -2.5), (1.5, -2.0), (0.0, 1.2)]
RADIUS = 0.10
LANDMARKS = POLES    # old name, used by older scripts

LAYOUTS = {
    "slam_landmarks": [cyl(x, y, RADIUS) for x, y in POLES],
    # --- mixed world: thin to fat cylinders, small to large boxes at different yaws ---
    "slam_mixed": [
        cyl(2.0, 0.0, 0.06),               # 12 cm thin pole
        box(1.8, 2.4, 0.40, 0.30, 20),     # medium box
        cyl(-0.8, 3.1, 0.25),              # 50 cm cylinder
        box(-2.5, 1.0, 0.60, 0.30, -35),   # elongated box
        cyl(-2.4, -1.4, 0.15),             # 30 cm cylinder
        box(-0.5, -2.6, 0.25, 0.25, 45),   # small box standing on its corner
        box(1.6, -2.1, 0.90, 0.35, 10),    # large slab-like box
        cyl(0.0, 1.0, 0.35),               # 70 cm cylinder
        box(0.9, -3.3, 0.50, 0.20, -20),   # thin box near the south wall
    ],
}
DEFAULT_LAYOUT = "slam_landmarks"


def objects(name=None):
    return LAYOUTS.get(name, LAYOUTS[DEFAULT_LAYOUT])


def circumradius(o):
    return o["r"] if o["shape"] == "cylinder" else 0.5 * math.hypot(o["sx"], o["sy"])


def box_corners(o):
    c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
    pts = []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        lx, ly = sx * o["sx"] / 2, sy * o["sy"] / 2
        pts.append((o["x"] + c * lx - s * ly, o["y"] + s * lx + c * ly))
    return pts


def arena_corners():
    """The four inner room corners: legitimate (view independent) corner landmarks, object_index = -1."""
    return [(sx * WALL_INNER, sy * WALL_INNER) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]


def truth_points(objs):
    """[(x, y, tol, object_index)] reference points a landmark may legitimately sit on."""
    out = [(x, y, 0.05, -1) for x, y in arena_corners()]
    for i, o in enumerate(objs):
        if o["shape"] == "cylinder":
            out.append((o["x"], o["y"], 0.05, i))
        else:
            out += [(x, y, 0.05, i) for x, y in box_corners(o)]
            out.append((o["x"], o["y"], 0.5 * max(o["sx"], o["sy"]) + 0.10, i))   # face-centroid landmarks
    return out


def min_clearance(objs, track):
    """Smallest gap between the driving track and any object's circumscribed circle [m]."""
    best = 1e9
    for o in objs:
        for a, b in zip(track[:-1], track[1:]):
            ax, ay = a; bx, by = b
            ab = (bx - ax, by - ay)
            t = max(0.0, min(1.0, ((o["x"] - ax) * ab[0] + (o["y"] - ay) * ab[1]) / (ab[0] ** 2 + ab[1] ** 2)))
            d = math.hypot(o["x"] - (ax + t * ab[0]), o["y"] - (ay + t * ab[1])) - circumradius(o)
            best = min(best, d)
    return best


# Closed driving track in the fixed SLAM/world frame (metres).
# The standard dock occupies the robot's original spawn area near (0, 0), so the route
# starts/ends at (-0.8, -0.7), not at the dock. The robot undocks first, then approaches
# this loop. Waypoints are absolute in slam_map; do NOT rotate/translate them using the
# robot's post-undock pose.
TRACK = [(-0.8, -0.7), (1.0, -0.8), (2.8, -0.9), (3.0, 1.0),
         (3.0, 3.0), (0.6, 3.0), (0.6, 2.0), (-1.6, 2.0),
         (-1.2, 0.3), (-1.0, -0.8), (-1.3, -1.6), (0.5, -1.2),
         (-0.8, -0.7)]
