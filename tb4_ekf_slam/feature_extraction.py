"""
Shape-agnostic point-landmark extraction from a 2-D LIDAR scan  (pure numpy, no ROS).

A point landmark needs a reference point that does NOT slide on the object when the viewpoint changes.
Which point that is depends on the shape, so every cluster of returns is classified:

  ROUND   circular arc                 -> fitted circle centre        (any radius)
  CORNER  two straight edges, 50-130deg -> the vertex (+ bisector)     (any size: box corners, wall corners)
  BLOB    compact, fully visible, neither of the above (a flat face) -> centroid; NOT view independent, so it is
          reported with a noise that grows with the object size and is only trusted at short range.

Pipeline (one small function per stage):
    preprocess -> segment -> describe (edges, extent) -> classify -> Feature
        classify:  extent > max_size   -> "structure" (wall): only its corners are used, via polyline splitting
                   otherwise           -> fit circle / corner / line and keep the model with the lowest
                                          information cost  rss/sigma^2 + penalty*n_params
                                          (this is what stops a V-shaped box corner being read as a small circle,
                                          and a small circle being read as two lines)

Extra guards: adaptive breakpoint segmentation (Dietmayer) so walls seen at grazing incidence stay in one piece;
blobs need real depth steps on both sides (a segment cut by the masked blind sector is NOT a free-standing blob;
corners and arcs cut by it are still usable because their fits do not need the cut end).
"""
import numpy as np
from dataclasses import dataclass, field


@dataclass
class FParams:
    # ---- ranges [m]
    max_range: float = 5.0            # round / corner features of ordinary objects
    blob_max_range: float = 3.0       # a centroid is only trusted close by
    structure_range: float = 6.0      # wall corners (large, accurate line fits -> useful far away)
    min_range: float = 0.30           # own standoffs / mast
    # ---- segmentation (Dietmayer adaptive breakpoint)
    brk_lambda_deg: float = 10.0      # largest surface incidence the segmenter keeps in one piece is 90-lambda deg
    noise_sigma: float = 0.01         # lidar range noise used by segmentation and model selection [m]
    # ---- size filters
    min_points: int = 3
    min_size: float = 0.08            # smaller than this is indistinguishable from Gazebo ghost spikes
    max_size: float = 1.5             # larger = structure (wall)
    # ---- model selection
    ic_penalty: float = 3.0           # information cost per model parameter
    ambiguity_margin: float = 3.0     # round vs corner closer than this (in cost) -> too ambiguous, emit nothing
    # ---- round
    enable_round: bool = True
    min_round_points: int = 5
    min_arc_deg: float = 90.0     # a real cylinder shows >=120 deg of arc from any distance > 2 radii
    max_radius: float = 0.75
    round_rms_abs: float = 0.015
    round_rms_rel: float = 0.06
    radius_hint: float = 0.0          # >0: refit the centre with this radius if the free fit is close to it
    hint_tol: float = 0.4
    # ---- corner
    enable_corner: bool = True
    enable_structure_corner: bool = True
    min_edge: float = 0.08
    min_edge_points: int = 3
    corner_min_deg: float = 50.0
    corner_max_deg: float = 130.0
    line_rms: float = 0.02
    struct_min_edge: float = 0.40     # both walls meeting at a structure corner must be at least this long
    struct_split_tol: float = 0.04    # polyline splitting tolerance for structures [m]
    # ---- blob
    enable_blob: bool = True
    min_blob_points: int = 8
    blob_min_size: float = 0.15
    min_depth_step: float = 0.10      # background must be this much farther on both sides
    min_radius: float = 0.02
    round_hint_sigma_factor: float = 0.1
    round_free_sigma_factor: float = 0.3
    blob_sigma_factor: float = 0.35
    model_range_noise_rate: float = 0.002
    vertex_tol_base: float = 0.08
    vertex_tol_range_rate: float = 0.03
    breakpoint_noise_factor: float = 3.0
    full_circle_tol: float = 0.05
    extent_exact_max_points: int = 80
    corner_split_window: int = 4
    struct_min_points: int = 4
    occlusion_margin: float = 0.30    # a neighbour this much CLOSER = occlusion edge -> not a free-standing object


@dataclass
class Feature:
    kind: str                  # "round" | "corner" | "blob"
    rng: float                 # range to the reference point (lidar frame) [m]
    brg: float                 # bearing (lidar frame) [rad]
    aux: float = float("nan")  # corner: bisector direction in the lidar frame [rad]
    size: float = 0.0          # object extent [m]
    sigma_extra: float = 0.0   # extra positional std from unmodelled shape bias [m]
    npts: int = 0
    info: dict = field(default_factory=dict)


@dataclass
class Segment:
    idx: np.ndarray            # ray indices in scan order (wrap-around already merged)
    pts: np.ndarray            # (m, 2) lidar-frame points
    extent: float              # largest distance between two points
    mean_r: float
    left: str = ""             # state of the ray just before the segment: open | behind | joined | occluding | blind
    right: str = ""


# =============================================================== geometry
def circle_fit(pts):
    """Kasa fit + Gauss-Newton refinement. Returns (cx, cy, r, rss) or None."""
    x, y = pts[:, 0], pts[:, 1]
    sol, *_ = np.linalg.lstsq(np.c_[x, y, np.ones_like(x)], -(x * x + y * y), rcond=None)
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    if not np.isfinite(r2) or r2 <= 0:
        return None
    r = np.sqrt(r2)
    for _ in range(8):
        d = np.hypot(x - cx, y - cy)
        if np.any(d < 1e-9):
            break
        J = np.c_[-(x - cx) / d, -(y - cy) / d, -np.ones_like(d)]
        step, *_ = np.linalg.lstsq(J, -(d - r), rcond=None)
        cx, cy, r = cx + step[0], cy + step[1], r + step[2]
        if np.max(np.abs(step)) < 1e-6:
            break
    if not (np.isfinite(r) and r > 0):
        return None
    return cx, cy, r, float(np.sum((np.hypot(x - cx, y - cy) - r) ** 2))


def fixed_radius_centre(pts, c0, r, iters=8):
    cx, cy = c0
    x, y = pts[:, 0], pts[:, 1]
    for _ in range(iters):
        d = np.hypot(x - cx, y - cy)
        if np.any(d < 1e-9):
            break
        step, *_ = np.linalg.lstsq(np.c_[-(x - cx) / d, -(y - cy) / d], -(d - r), rcond=None)
        cx, cy = cx + step[0], cy + step[1]
    return cx, cy, float(np.sum((np.hypot(x - cx, y - cy) - r) ** 2))


def line_fit(pts):
    """Total least squares. Returns (centroid, unit direction, rss)."""
    m = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - m, full_matrices=False)
    d = vt[0]
    n = np.array([-d[1], d[0]])
    return m, d, float(np.sum(((pts - m) @ n) ** 2))


def _intersect(ma, da, mb, db):
    M = np.c_[da, -db]
    if abs(np.linalg.det(M)) < 1e-3:
        return None
    ta, _ = np.linalg.solve(M, mb - ma)
    return ma + ta * da


def _vertex_feature(vertex, u, v, p, edge_lens, npts, split_tol):
    """Validate a corner (edge directions u, v pointing away from the vertex) and build the Feature."""
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return None
    u, v = u / nu, v / nv
    ang = np.degrees(np.arccos(np.clip(u @ v, -1, 1)))
    if not (p.corner_min_deg <= ang <= p.corner_max_deg):
        return None
    bis = u + v
    return Feature("corner", float(np.hypot(*vertex)), float(np.arctan2(vertex[1], vertex[0])),
                   aux=float(np.arctan2(bis[1], bis[0])), size=float(max(edge_lens)), npts=npts,
                   info=dict(angle=float(ang)))


# =============================================================== stage 1: preprocess + segmentation
def preprocess(ranges, angle_min, inc, range_min, range_max, p):
    r = np.asarray(ranges, dtype=float).copy()
    valid = np.isfinite(r) & (r >= max(range_min, p.min_range)) & (r <= range_max)
    r[~valid] = np.nan
    ang = angle_min + np.arange(r.size) * inc
    xy = np.c_[r * np.cos(ang), r * np.sin(ang)]
    full_circle = abs(r.size * abs(inc) - 2 * np.pi) < p.full_circle_tol
    return r, xy, valid, full_circle


def segment(r, xy, valid, inc, full_circle, p):
    """Adaptive-breakpoint clustering. Two neighbouring returns belong together if their distance is below
    r_min*sin(dphi)/sin(lambda-dphi) + 3 sigma   (a surface may be inclined up to 90-lambda deg to the ray)."""
    n = r.size
    lam = np.radians(p.brk_lambda_deg)
    dphi = abs(inc)
    nxt = (np.arange(n) + 1) % n
    with np.errstate(invalid="ignore"):
        dmax = np.fmin(r, r[nxt]) * np.sin(dphi) / np.sin(lam - dphi) + p.breakpoint_noise_factor * p.noise_sigma
        link = valid & valid[nxt] & (np.linalg.norm(xy[nxt] - xy, axis=1) <= dmax)
    if not full_circle:
        link[-1] = False
    prev_linked = np.roll(link, 1)
    clusters = []
    for s in np.flatnonzero(valid & ~prev_linked):
        c, i = [s], s
        while link[i] and len(c) < n:
            i = nxt[i]
            c.append(i)
        clusters.append(np.array(c))
    if not clusters and valid.all() and link.all():     # one closed ring without a break
        clusters = [np.arange(n)]
    return clusters


def describe(c, r, xy, valid, blind, full_circle, p):
    pts = xy[c]
    if len(c) <= p.extent_exact_max_points:
        extent = float(np.max(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)))
    else:
        extent = float(np.linalg.norm(pts[-1] - pts[0]))
    seg = Segment(c, pts, extent, float(np.mean(r[c])))
    n = r.size

    def state(i):
        if i < 0 or i >= n:
            return "blind" if not full_circle else "open"
        if blind is not None and blind[i]:
            return "blind"
        if np.isnan(r[i]):
            return "open"
        if r[i] >= seg.mean_r + p.min_depth_step:
            return "behind"
        if r[i] < seg.mean_r - p.occlusion_margin:
            return "occluding"
        return "joined"
    seg.left = state(int(c[0]) - 1 if (c[0] > 0 or not full_circle) else n - 1)
    seg.right = state(int(c[-1]) + 1 if (c[-1] < n - 1 or not full_circle) else 0)
    return seg


# =============================================================== stage 2: model candidates for ordinary objects
def _cost(rss, k, sigma, p):
    return rss / sigma ** 2 + p.ic_penalty * k


def _round_model(seg, p, sigma):
    pts = seg.pts
    if len(pts) < p.min_round_points:
        return None
    f = circle_fit(pts)
    if f is None:
        return None
    cx, cy, r, rss = f
    if not (p.min_radius <= r <= p.max_radius):
        return None
    hinted = p.radius_hint > 0 and abs(r - p.radius_hint) <= p.hint_tol * p.radius_hint
    if hinted:
        cx, cy, rss = fixed_radius_centre(pts, (cx, cy), p.radius_hint)
        r = p.radius_hint
    rms = np.sqrt(rss / len(pts))
    if rms > max(p.round_rms_abs, p.round_rms_rel * r):
        return None
    cen = np.array([cx, cy])
    if np.hypot(*cen) <= seg.mean_r:                      # centre must lie BEHIND the visible arc
        return None
    ref = np.arctan2(-cen[1], -cen[0])
    a = (np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx) - ref + np.pi) % (2 * np.pi) - np.pi
    if np.degrees(a.max() - a.min()) < p.min_arc_deg:
        return None
    feat = Feature("round", float(np.hypot(*cen)), float(np.arctan2(cen[1], cen[0])), size=2 * r,
                   sigma_extra=(p.round_hint_sigma_factor if hinted else p.round_free_sigma_factor) * r, npts=len(pts), info=dict(radius=float(r)))
    return _cost(rss, 3, sigma, p), feat


def _corner_model(seg, p, sigma):
    """Best single bend: try split points around the point farthest from the chord."""
    pts, m = seg.pts, len(seg.pts)
    me = p.min_edge_points
    if m < 2 * me - 1:
        return None
    chord = pts[-1] - pts[0]
    L = np.linalg.norm(chord)
    if L < 1e-6:
        return None
    nrm = np.array([-chord[1], chord[0]]) / L
    k0 = int(np.argmax(np.abs((pts - pts[0]) @ nrm)))
    best = None
    for k in range(max(me - 1, k0 - p.corner_split_window), min(m - me, k0 + p.corner_split_window + 1)):
        A, B = pts[:k + 1], pts[k:]
        if len(A) < me or len(B) < me:
            continue
        ma, da, ra = line_fit(A)
        mb, db, rb = line_fit(B)
        if best is None or ra + rb < best[0]:
            best = (ra + rb, k, ma, da, ra, mb, db, rb)
    if best is None:
        return None
    _, k, ma, da, ra, mb, db, rb = best
    A, B = pts[:k + 1], pts[k:]
    if np.sqrt(ra / len(A)) > p.line_rms or np.sqrt(rb / len(B)) > p.line_rms:
        return None
    if np.linalg.norm(A[0] - A[-1]) < p.min_edge or np.linalg.norm(B[0] - B[-1]) < p.min_edge:
        return None
    vertex = _intersect(ma, da, mb, db)
    if vertex is None or np.linalg.norm(vertex - pts[k]) > p.vertex_tol_base + p.vertex_tol_range_rate * seg.mean_r:
        return None
    feat = _vertex_feature(vertex, A[0] - vertex, B[-1] - vertex, p,
                           (np.linalg.norm(A[0] - vertex), np.linalg.norm(B[-1] - vertex)), m, 0)
    if feat is None or min(np.linalg.norm(A[0] - vertex), np.linalg.norm(B[-1] - vertex)) < p.min_edge:
        return None
    return _cost(ra + rb, 5, sigma, p), feat


def _two_line_cost(seg, p, sigma):
    """Cost of the best two-segment polyline with NO size constraints: the rival every round candidate must beat."""
    pts, m = seg.pts, len(seg.pts)
    if m < 4:
        return np.inf
    best = np.inf
    for k in range(1, m - 1):
        best = min(best, line_fit(pts[:k + 1])[2] + line_fit(pts[k:])[2])
    return _cost(best, 5, sigma, p)


def _line_model(seg, p, sigma):
    """A flat face. Returns the cost only (it is a competitor, never a landmark by itself)."""
    _, _, rss = line_fit(seg.pts)
    return (_cost(rss, 2, sigma, p), None) if np.sqrt(rss / len(seg.pts)) <= p.line_rms else None


def _blob_feature(seg, p):
    if not p.enable_blob or len(seg.pts) < p.min_blob_points or seg.extent < p.blob_min_size:
        return None
    if seg.left not in ("open", "behind") or seg.right not in ("open", "behind"):
        return None                                       # neighbour at the same depth or nearer: not free standing
    cen = seg.pts.mean(axis=0)
    return Feature("blob", float(np.hypot(*cen)), float(np.arctan2(cen[1], cen[0])), size=seg.extent,
                   sigma_extra=p.blob_sigma_factor * seg.extent, npts=len(seg.pts))


def classify_object(seg, p):
    """Round / corner / blob for a segment of ordinary object size. Returns (Feature | None, reason)."""
    sigma = p.noise_sigma + p.model_range_noise_rate * seg.mean_r
    models = []
    if p.enable_round:
        models.append(_round_model(seg, p, sigma))
    if p.enable_corner:
        models.append(_corner_model(seg, p, sigma))
    models.append(_line_model(seg, p, sigma))
    models = sorted((m for m in models if m is not None), key=lambda m: m[0])
    if models:
        cost, feat = models[0]
        if feat is not None:
            rivals = [m[0] for m in models[1:] if m[1] is not None and m[1].kind != feat.kind]
            if feat.kind == "round":
                rivals.append(_two_line_cost(seg, p, sigma))
            if rivals and min(rivals) - cost < p.ambiguity_margin:
                return None, "ambiguous"              # e.g. a small box on its corner vs a small cylinder
            return feat, ""
    feat = _blob_feature(seg, p)
    return (feat, "") if feat is not None else (None, "unclassified")


# =============================================================== stage 3: structures (walls)
def _split_points(pts, tol):
    """Douglas-Peucker: indices of the vertices of a polyline approximating pts within tol."""
    out, stack = {0, len(pts) - 1}, [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        ab = pts[b] - pts[a]
        L = np.linalg.norm(ab)
        seg = pts[a + 1:b]
        d = np.linalg.norm(seg - pts[a], axis=1) if L < 1e-6 else \
            np.abs((seg - pts[a]) @ np.array([-ab[1], ab[0]]) / L)
        k = int(np.argmax(d))
        if d[k] > tol:
            out.add(a + 1 + k)
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(out)


def structure_corners(seg, p):
    """Corners between straight wall pieces of a long segment (a room corner, a wall/box junction...)."""
    if not p.enable_structure_corner:
        return []
    pts = seg.pts
    cuts = _split_points(pts, p.struct_split_tol)
    pieces = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        P = pts[a:b + 1]
        if len(P) >= max(p.min_edge_points, p.struct_min_points) and np.linalg.norm(P[-1] - P[0]) >= p.struct_min_edge:
            m, d, rss = line_fit(P)
            if np.sqrt(rss / len(P)) <= p.line_rms:
                pieces.append((a, b, m, d, P))
                continue
        pieces.append(None)
    out = []
    for i in range(len(pieces) - 1):
        A, B = pieces[i], pieces[i + 1]
        if A is None or B is None or A[1] != B[0]:
            continue
        v = _intersect(A[2], A[3], B[2], B[3])
        if v is None or np.linalg.norm(v - pts[A[1]]) > p.vertex_tol_base + p.vertex_tol_range_rate * seg.mean_r:
            continue
        f = _vertex_feature(v, A[4][0] - v, B[4][-1] - v, p,
                            (np.linalg.norm(A[4][0] - v), np.linalg.norm(B[4][-1] - v)), len(A[4]) + len(B[4]), 0)
        if f is not None:
            f.info["structure"] = True
            out.append(f)
    return out


# =============================================================== entry point
_DIAG_KEYS = ("short_clusters", "wide_clusters", "size_clusters", "no_edge_clusters", "too_far_clusters",
              "n_round", "n_corner", "n_blob")


def extract_features(ranges, angle_min, angle_increment, range_min, range_max, p: FParams = FParams(),
                     diagnostics=None, blind=None):
    """ranges -> list[Feature] in the LIDAR frame.  `blind`: optional boolean array (True = ray was masked out)."""
    r, xy, valid, full_circle = preprocess(ranges, angle_min, angle_increment, range_min, range_max, p)
    diag = diagnostics if diagnostics is not None else {}
    diag.update({k: 0 for k in _DIAG_KEYS})
    diag["valid_returns"] = int(valid.sum())
    diag["valid_under_max_range"] = int((valid & (r <= p.max_range)).sum())
    clusters = segment(r, xy, valid, angle_increment, full_circle, p)
    diag["clusters"] = len(clusters)
    range_limit = {"round": p.max_range, "corner": p.max_range, "blob": p.blob_max_range}

    out = []
    for c in clusters:
        if len(c) < p.min_points:
            diag["short_clusters"] += 1
            continue
        seg = describe(c, r, xy, valid, blind, full_circle, p)
        if seg.extent < p.min_size:
            diag["size_clusters"] += 1
            continue
        if seg.extent > p.max_size:
            feats = [f for f in structure_corners(seg, p) if f.rng <= p.structure_range]
            if not feats:
                diag["wide_clusters"] += 1
        else:
            f, _ = classify_object(seg, p)
            feats = [f] if f is not None else []
            if not feats:
                diag["no_edge_clusters"] += 1
            elif feats[0].rng > range_limit[feats[0].kind]:
                diag["too_far_clusters"] += 1
                feats = []
        for f in feats:
            if f.kind != "round":
                f.size = max(f.size, seg.extent) if not f.info.get("structure") else f.size
            f.info.update(extent=seg.extent, first=int(c[0]), last=int(c[-1]),
                          left_r=float(r[c[0] - 1]) if c[0] > 0 else float("nan"),
                          right_r=float(r[c[-1] + 1]) if c[-1] < r.size - 1 else float("nan"))
            out.append(f)
            diag["n_" + f.kind] += 1
    diag["accepted"] = len(out)
    return out
