"""Deterministic 3D geometry, route validation, metrics, and distinctness checks.

All route validation and metric calculations happen here in deterministic code
(never by the LLM).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

Point3D = tuple[float, float, float]

TOLERANCE_M: float = 1e-6
DISTINCT_THRESHOLD_M: float = 1.5
DISTINCT_SAMPLE_STEP_M: float = 0.02
MAX_WAYPOINTS: int = 30
MIN_WAYPOINTS: int = 2

_INV_PHI: float = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.6180339887
_INV_PHI2: float = (3.0 - math.sqrt(5.0)) / 2.0  # ~0.3819660113


def to_point(p: Sequence[float]) -> Point3D:
    """Convert a 3-element sequence into a float (x, y, z) tuple."""
    if len(p) != 3:
        raise ValueError(f"Expected 3D point with 3 coordinates, got {len(p)}")
    return (float(p[0]), float(p[1]), float(p[2]))


def point_distance(a: Point3D, b: Point3D) -> float:
    """3D Euclidean distance between two points."""
    return math.dist(a, b)


def point_to_box_distance(
    p: Point3D,
    box_min: Point3D,
    box_max: Point3D,
) -> float:
    """Exact Euclidean distance from a 3D point to an axis-aligned box.

    Returns 0.0 if the point is inside or on the surface of the box.
    """
    dx = max(box_min[0] - p[0], 0.0, p[0] - box_max[0])
    dy = max(box_min[1] - p[1], 0.0, p[1] - box_max[1])
    dz = max(box_min[2] - p[2], 0.0, p[2] - box_max[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def segment_intersects_box(
    a: Point3D,
    b: Point3D,
    box_min: Point3D,
    box_max: Point3D,
) -> bool:
    """Slab-method check for whether line segment A->B intersects an AABB."""
    t_min = 0.0
    t_max = 1.0

    for axis in range(3):
        d = b[axis] - a[axis]
        if abs(d) < 1e-12:
            if a[axis] < box_min[axis] or a[axis] > box_max[axis]:
                return False
        else:
            inv_d = 1.0 / d
            t1 = (box_min[axis] - a[axis]) * inv_d
            t2 = (box_max[axis] - a[axis]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False

    return True


def segment_to_box_distance(
    a: Point3D,
    b: Point3D,
    box_min: Point3D,
    box_max: Point3D,
    iterations: int = 65,
) -> float:
    """Exact minimum Euclidean distance from line segment A->B to an AABB.

    Because both a line segment and an axis-aligned box are convex, the
    distance function f(t) = dist(A + t*(B - A), box) is convex (unimodal) on
    t in [0, 1]. Golden-section search converges to machine precision.
    """
    if segment_intersects_box(a, b, box_min, box_max):
        return 0.0

    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]

    if dx == 0.0 and dy == 0.0 and dz == 0.0:
        return point_to_box_distance(a, box_min, box_max)

    def dist_at(t: float) -> float:
        p = (a[0] + t * dx, a[1] + t * dy, a[2] + t * dz)
        return point_to_box_distance(p, box_min, box_max)

    lo = 0.0
    hi = 1.0
    c = lo + _INV_PHI2 * (hi - lo)
    d = lo + _INV_PHI * (hi - lo)
    fc = dist_at(c)
    fd = dist_at(d)

    for _ in range(iterations):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = lo + _INV_PHI2 * (hi - lo)
            fc = dist_at(c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + _INV_PHI * (hi - lo)
            fd = dist_at(d)

    best_t = 0.5 * (lo + hi)
    return min(dist_at(0.0), dist_at(1.0), dist_at(best_t))


def route_length(waypoints: Sequence[Sequence[float]]) -> float:
    """Total Euclidean length of a polyline route in metres."""
    pts = [to_point(p) for p in waypoints]
    total = 0.0
    for i in range(len(pts) - 1):
        total += point_distance(pts[i], pts[i + 1])
    return total


def route_min_clearance(
    waypoints: Sequence[Sequence[float]],
    obstacles: Sequence[dict[str, Any]],
) -> float:
    """Minimum Euclidean distance from any point on any segment to any obstacle box."""
    if not obstacles:
        return 0.0

    pts = [to_point(p) for p in waypoints]
    min_dist = float("inf")

    for i in range(len(pts) - 1):
        a = pts[i]
        b = pts[i + 1]
        for obs in obstacles:
            bmin = to_point(obs["min"])
            bmax = to_point(obs["max"])
            d = segment_to_box_distance(a, b, bmin, bmax)
            if d < min_dist:
                min_dist = d
                if min_dist == 0.0:
                    return 0.0

    return min_dist if math.isfinite(min_dist) else 0.0


def _point_in_bounds(p: Point3D, bmin: Point3D, bmax: Point3D) -> bool:
    return (
        bmin[0] - TOLERANCE_M <= p[0] <= bmax[0] + TOLERANCE_M
        and bmin[1] - TOLERANCE_M <= p[1] <= bmax[1] + TOLERANCE_M
        and bmin[2] - TOLERANCE_M <= p[2] <= bmax[2] + TOLERANCE_M
    )


def validate_route(
    waypoints: Sequence[Sequence[float]],
    scene: dict[str, Any],
) -> dict[str, Any]:
    """Validate an entire route (all segments) against all scene constraints.

    Returns a dictionary containing:
      - valid (bool)
      - checks (dict[str, bool]): obstacle_clearance, bounds, altitude, distance
      - failed_checks (list[str]): subset of the 4 schema check names
      - structural_errors (list[str]): waypoint count / start-goal mismatch issues
      - length_m (float): rounded to 3 decimals
      - min_clearance_m (float): rounded to 3 decimals
      - raw_length_m (float)
      - raw_min_clearance_m (float)
    """
    bmin = to_point(scene["bounds"]["min"])
    bmax = to_point(scene["bounds"]["max"])
    start = to_point(scene["start"])
    goal = to_point(scene["goal"])
    max_altitude = float(scene["max_altitude"])
    max_distance = float(scene["max_distance"])
    clearance = float(scene["clearance"])
    obstacles = scene.get("obstacles", [])

    structural_errors: list[str] = []
    if len(waypoints) < MIN_WAYPOINTS or len(waypoints) > MAX_WAYPOINTS:
        structural_errors.append(
            f"Waypoint count {len(waypoints)} outside [{MIN_WAYPOINTS}, {MAX_WAYPOINTS}]"
        )

    pts = [to_point(p) for p in waypoints]
    if pts:
        if point_distance(pts[0], start) > TOLERANCE_M:
            structural_errors.append("First waypoint does not match start")
        if point_distance(pts[-1], goal) > TOLERANCE_M:
            structural_errors.append("Last waypoint does not match goal")

    # Because bounds and z <= max_altitude are convex half-spaces, every point
    # along every straight segment satisfies them iff every waypoint satisfies them.
    bounds_ok = all(_point_in_bounds(p, bmin, bmax) for p in pts) if pts else False
    altitude_ok = (
        all(p[2] <= max_altitude + TOLERANCE_M for p in pts) if pts else False
    )

    raw_length = route_length(pts) if len(pts) >= 2 else 0.0
    distance_ok = raw_length <= max_distance + TOLERANCE_M

    if obstacles:
        raw_clearance = route_min_clearance(pts, obstacles) if len(pts) >= 2 else 0.0
        clearance_ok = raw_clearance >= clearance - TOLERANCE_M
    else:
        # No obstacles: clearance constraint is vacuously satisfied.
        # Compute distance to nearest bound as a finite non-negative metric.
        raw_clearance = (
            min(
                min(
                    p[0] - bmin[0],
                    bmax[0] - p[0],
                    p[1] - bmin[1],
                    bmax[1] - p[1],
                    p[2] - bmin[2],
                    bmax[2] - p[2],
                )
                for p in pts
            )
            if pts
            else 0.0
        )
        raw_clearance = max(0.0, raw_clearance)
        clearance_ok = True

    checks = {
        "obstacle_clearance": clearance_ok,
        "bounds": bounds_ok,
        "altitude": altitude_ok,
        "distance": distance_ok,
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    is_valid = (len(failed_checks) == 0) and (len(structural_errors) == 0)

    return {
        "valid": is_valid,
        "checks": checks,
        "failed_checks": failed_checks,
        "structural_errors": structural_errors,
        "length_m": round(raw_length, 3),
        "min_clearance_m": round(raw_clearance, 3),
        "raw_length_m": raw_length,
        "raw_min_clearance_m": raw_clearance,
    }


def sample_route_points(
    waypoints: Sequence[Sequence[float]],
    step_m: float = DISTINCT_SAMPLE_STEP_M,
) -> list[Point3D]:
    """Sample points along a polyline every `step_m` metres (including endpoints)."""
    pts = [to_point(p) for p in waypoints]
    if not pts:
        return []

    sampled: list[Point3D] = [pts[0]]
    for i in range(len(pts) - 1):
        a = pts[i]
        b = pts[i + 1]
        seg_len = point_distance(a, b)
        if seg_len < 1e-12:
            continue
        steps = max(1, int(math.ceil(seg_len / step_m)))
        for s in range(1, steps + 1):
            t = s / steps
            sampled.append(
                (
                    a[0] + t * (b[0] - a[0]),
                    a[1] + t * (b[1] - a[1]),
                    a[2] + t * (b[2] - a[2]),
                )
            )
    return sampled


def _has_far_point(
    source_pts: Sequence[Point3D],
    target_pts: Sequence[Point3D],
    threshold_sq: float,
) -> bool:
    """Return True if any point in source_pts is >= sqrt(threshold_sq) from all target_pts."""
    for sx, sy, sz in source_pts:
        is_far_from_all = True
        for tx, ty, tz in target_pts:
            dx = sx - tx
            dy = sy - ty
            dz = sz - tz
            if dx * dx + dy * dy + dz * dz < threshold_sq:
                is_far_from_all = False
                break
        if is_far_from_all:
            return True
    return False


def are_routes_distinct(
    waypoints_a: Sequence[Sequence[float]],
    waypoints_b: Sequence[Sequence[float]],
    threshold_m: float = DISTINCT_THRESHOLD_M,
    step_m: float = DISTINCT_SAMPLE_STEP_M,
) -> bool:
    """Return True iff two routes are distinct under the assignment's exact rule.

    Two routes are distinct if some point of one is at least `threshold_m`
    (1.5 m) away from every point of the other, checked in both directions
    on points sampled every `step_m` (0.02 m).
    """
    pts_a = sample_route_points(waypoints_a, step_m=step_m)
    pts_b = sample_route_points(waypoints_b, step_m=step_m)
    if not pts_a or not pts_b:
        return False

    # Subtract tiny floating-point epsilon so exact 1.5 m passes cleanly.
    threshold_sq = (threshold_m - TOLERANCE_M) ** 2

    if _has_far_point(pts_a, pts_b, threshold_sq):
        return True
    if _has_far_point(pts_b, pts_a, threshold_sq):
        return True
    return False


def route_separation_distance(
    waypoints_a: Sequence[Sequence[float]],
    waypoints_b: Sequence[Sequence[float]],
    step_m: float = DISTINCT_SAMPLE_STEP_M,
) -> float:
    """Symmetric Hausdorff distance (in metres) between two sampled routes."""
    pts_a = sample_route_points(waypoints_a, step_m=step_m)
    pts_b = sample_route_points(waypoints_b, step_m=step_m)
    if not pts_a or not pts_b:
        return 0.0

    def directed_max_min_sq(src: Sequence[Point3D], dst: Sequence[Point3D]) -> float:
        max_min_sq = 0.0
        for sx, sy, sz in src:
            min_sq = float("inf")
            for tx, ty, tz in dst:
                dx = sx - tx
                dy = sy - ty
                dz = sz - tz
                d_sq = dx * dx + dy * dy + dz * dz
                if d_sq < min_sq:
                    min_sq = d_sq
                    if min_sq <= max_min_sq:
                        break
            if min_sq > max_min_sq:
                max_min_sq = min_sq
        return max_min_sq

    d_ab = directed_max_min_sq(pts_a, pts_b)
    d_ba = directed_max_min_sq(pts_b, pts_a)
    return math.sqrt(max(d_ab, d_ba))
