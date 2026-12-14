"""Deterministic feasibility prover, 3D route generator, and route ranker.

Works for any scene matching the assignment JSON format (no hard-coded cases).
"""

from __future__ import annotations

import functools
import heapq
import math
from typing import Any, Sequence

from src.geometry import (
    DISTINCT_THRESHOLD_M,
    MAX_WAYPOINTS,
    TOLERANCE_M,
    Point3D,
    are_routes_distinct,
    point_distance,
    point_to_box_distance,
    sample_route_points,
    segment_to_box_distance,
    to_point,
    validate_route,
)


def _point_clearance(p: Point3D, obstacles: Sequence[dict[str, Any]]) -> float:
    if not obstacles:
        return 1e6
    return min(
        point_to_box_distance(p, to_point(o["min"]), to_point(o["max"]))
        for o in obstacles
    )


def _segment_clearance(
    a: Point3D, b: Point3D, obstacles: Sequence[dict[str, Any]]
) -> float:
    if not obstacles:
        return 1e6
    min_d = float("inf")
    for obs in obstacles:
        d = segment_to_box_distance(a, b, to_point(obs["min"]), to_point(obs["max"]))
        if d < min_d:
            min_d = d
            if min_d == 0.0:
                return 0.0
    return min_d


def _rects_cover_domain_2d(
    rects: list[tuple[float, float, float, float]],
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
) -> bool:
    """Exact 2D coordinate-compression check for whether union of rectangles covers [u_min, u_max] x [v_min, v_max]."""
    if not rects:
        return False

    clipped: list[tuple[float, float, float, float]] = []
    us = {u_min, u_max}
    vs = {v_min, v_max}

    for r_u0, r_u1, r_v0, r_v1 in rects:
        c_u0 = max(u_min, r_u0)
        c_u1 = min(u_max, r_u1)
        c_v0 = max(v_min, r_v0)
        c_v1 = min(v_max, r_v1)
        if c_u1 > c_u0 + 1e-9 and c_v1 > c_v0 + 1e-9:
            clipped.append((c_u0, c_u1, c_v0, c_v1))
            us.add(c_u0)
            us.add(c_u1)
            vs.add(c_v0)
            vs.add(c_v1)

    if not clipped:
        return False

    sorted_u = sorted(us)
    sorted_v = sorted(vs)

    for i in range(len(sorted_u) - 1):
        um = 0.5 * (sorted_u[i] + sorted_u[i + 1])
        for j in range(len(sorted_v) - 1):
            vm = 0.5 * (sorted_v[j] + sorted_v[j + 1])
            covered = any(
                r_u0 - 1e-9 <= um <= r_u1 + 1e-9 and r_v0 - 1e-9 <= vm <= r_v1 + 1e-9
                for r_u0, r_u1, r_v0, r_v1 in clipped
            )
            if not covered:
                return False
    return True


def check_feasibility(scene: dict[str, Any]) -> dict[str, Any]:
    """Check whether a scene can be proven infeasible before route search.

    Returns:
      - feasible (bool): False only when infeasibility is mathematically proven.
      - proven (bool): True when infeasibility is proven.
      - code (str | None): Schema shortfall code if proven infeasible.
      - reason (str): Human-readable justification quoting scene geometry.
    """
    bmin = to_point(scene["bounds"]["min"])
    bmax = to_point(scene["bounds"]["max"])
    start = to_point(scene["start"])
    goal = to_point(scene["goal"])
    max_altitude = float(scene["max_altitude"])
    max_distance = float(scene["max_distance"])
    clearance = float(scene["clearance"])
    obstacles = scene.get("obstacles", [])

    # 1. Start and goal validity checks
    for label, pt in (("start", start), ("goal", goal)):
        if not (
            bmin[0] - TOLERANCE_M <= pt[0] <= bmax[0] + TOLERANCE_M
            and bmin[1] - TOLERANCE_M <= pt[1] <= bmax[1] + TOLERANCE_M
            and bmin[2] - TOLERANCE_M <= pt[2] <= bmax[2] + TOLERANCE_M
        ):
            return {
                "feasible": False,
                "proven": True,
                "code": "START_OR_GOAL_INVALID",
                "reason": f"The {label} point {list(pt)} lies outside the operating bounds {list(bmin)} to {list(bmax)}.",
            }
        if pt[2] > max_altitude + TOLERANCE_M:
            return {
                "feasible": False,
                "proven": True,
                "code": "START_OR_GOAL_INVALID",
                "reason": f"The {label} point altitude z={pt[2]} m exceeds max_altitude={max_altitude} m.",
            }
        for obs in obstacles:
            d = point_to_box_distance(pt, to_point(obs["min"]), to_point(obs["max"]))
            if d < clearance - TOLERANCE_M:
                return {
                    "feasible": False,
                    "proven": True,
                    "code": "START_OR_GOAL_INVALID",
                    "reason": (
                        f"The {label} point {list(pt)} is only {d:.3f} m from obstacle "
                        f"{obs.get('id', '?')}, violating clearance={clearance} m."
                    ),
                }

    # 2. Straight-line lower bound check
    direct_dist = point_distance(start, goal)
    if direct_dist > max_distance + TOLERANCE_M:
        return {
            "feasible": False,
            "proven": True,
            "code": "DISTANCE_LIMIT",
            "reason": (
                f"Straight-line distance from start to goal is {direct_dist:.3f} m, "
                f"which exceeds max_distance={max_distance} m."
            ),
        }

    # 3. Cross-section separation proof (along X, Y, or Z axes)
    eff_min = bmin
    eff_max = (bmax[0], bmax[1], min(bmax[2], max_altitude))
    if eff_max[2] < eff_min[2] - TOLERANCE_M:
        return {
            "feasible": False,
            "proven": True,
            "code": "START_OR_GOAL_INVALID",
            "reason": f"Allowed altitude cap {max_altitude} m is below minimum bound z={bmin[2]} m.",
        }

    axis_names = ("X", "Y", "Z")
    for ax in range(3):
        lo_sg = min(start[ax], goal[ax])
        hi_sg = max(start[ax], goal[ax])
        if hi_sg - lo_sg <= TOLERANCE_M:
            continue

        other_axes = [a for a in range(3) if a != ax]
        a1, a2 = other_axes[0], other_axes[1]

        # Candidate separating planes: midpoints of obstacles strictly between start and goal
        candidate_planes: list[float] = []
        for obs in obstacles:
            o_min = to_point(obs["min"])
            o_max = to_point(obs["max"])
            mid = 0.5 * (o_min[ax] + o_max[ax])
            if lo_sg < mid < hi_sg:
                candidate_planes.append(mid)
            for edge in (o_min[ax], o_max[ax]):
                if lo_sg < edge < hi_sg:
                    candidate_planes.append(edge)

        for plane_val in candidate_planes:
            blocking_rects: list[tuple[float, float, float, float]] = []
            blocking_ids: list[str] = []
            for obs in obstacles:
                o_min = to_point(obs["min"])
                o_max = to_point(obs["max"])
                # On the plane x_ax = plane_val, if plane_val is inside [o_min[ax], o_max[ax]],
                # distance along ax is 0, so any point within clearance on (a1, a2) is forbidden.
                # To be 100% conservative (sound proof for Euclidean clearance):
                # Inside the box's 2D footprint plus strictly perpendicular face margins of
                # `clearance`, Euclidean distance to the box is strictly < clearance.
                # Checking the box footprint expanded by (clearance - 2e-6) along one axis at a time
                # is exact for faces; for single/aligned walls spanning the whole cross-section,
                # the 2D box + face strips cover the entire cross-section.
                if o_min[ax] - TOLERANCE_M <= plane_val <= o_max[ax] + TOLERANCE_M:
                    c_eff = max(0.0, clearance - 2e-6)
                    # Add two exact sound rectangles: expanded in a1 (exact a2), expanded in a2 (exact a1)
                    blocking_rects.append(
                        (o_min[a1] - c_eff, o_max[a1] + c_eff, o_min[a2], o_max[a2])
                    )
                    blocking_rects.append(
                        (o_min[a1], o_max[a1], o_min[a2] - c_eff, o_max[a2] + c_eff)
                    )
                    # Also add inner diagonal square inscribed in corner circle (c_eff / sqrt(2))
                    c_diag = c_eff / math.sqrt(2.0)
                    blocking_rects.append(
                        (o_min[a1] - c_diag, o_max[a1] + c_diag, o_min[a2] - c_diag, o_max[a2] + c_diag)
                    )
                    blocking_ids.append(str(obs.get("id", "?")))

            if _rects_cover_domain_2d(
                blocking_rects,
                eff_min[a1],
                eff_max[a1],
                eff_min[a2],
                eff_max[a2],
            ):
                ids_str = ", ".join(sorted(set(blocking_ids)))
                return {
                    "feasible": False,
                    "proven": True,
                    "code": "WALL_SEPARATES_START_GOAL",
                    "reason": (
                        f"Obstacle(s) [{ids_str}] (with {clearance} m clearance) completely block "
                        f"the allowed {axis_names[a1]}x{axis_names[a2]} cross-section at "
                        f"{axis_names[ax]}={plane_val:.2f} m (altitude cap {eff_max[2]} m), "
                        f"separating start {list(start)} from goal {list(goal)}."
                    ),
                }

    return {
        "feasible": True,
        "proven": False,
        "code": None,
        "reason": "No geometric proof of infeasibility found; start and goal satisfy constraints.",
    }


def _round_pt(p: Point3D) -> list[float]:
    return [round(p[0], 3), round(p[1], 3), round(p[2], 3)]


def _shortcut_waypoints(
    pts: list[Point3D],
    obstacles: Sequence[dict[str, Any]],
    min_allowed_clearance: float,
) -> list[Point3D]:
    """Rubber-band shortcutting: remove unnecessary intermediate waypoints while preserving clearance."""
    if len(pts) <= 2:
        return pts

    result = [pts[0]]
    i = 0
    n = len(pts)
    while i < n - 1:
        best_j = i + 1
        for j in range(n - 1, i + 1, -1):
            if _segment_clearance(pts[i], pts[j], obstacles) >= min_allowed_clearance - TOLERANCE_M:
                best_j = j
                break
        result.append(pts[best_j])
        i = best_j

    return result


def _clamp_point(p: Point3D, eff_min: Point3D, eff_max: Point3D) -> Point3D:
    return (
        min(max(p[0], eff_min[0]), eff_max[0]),
        min(max(p[1], eff_min[1]), eff_max[1]),
        min(max(p[2], eff_min[2]), eff_max[2]),
    )


def _generate_corridor_bypass(scene: dict[str, Any]) -> list[list[list[float]]]:
    """Generate clean 3D detour candidates around blocking obstacles and through inter-obstacle gaps."""
    bmin = to_point(scene["bounds"]["min"])
    bmax = to_point(scene["bounds"]["max"])
    start = to_point(scene["start"])
    goal = to_point(scene["goal"])
    max_altitude = float(scene["max_altitude"])
    clearance = float(scene["clearance"])
    obstacles = scene.get("obstacles", [])

    eff_min = bmin
    eff_max = (bmax[0], bmax[1], min(bmax[2], max_altitude))

    if not obstacles:
        return [[_round_pt(start), _round_pt(goal)]]

    # Determine primary travel axis
    deltas = [abs(goal[i] - start[i]) for i in range(3)]
    primary_ax = deltas.index(max(deltas))
    other_axes = [i for i in range(3) if i != primary_ax]

    # Collect obstacle spans along primary axis
    obs_list = [(to_point(o["min"]), to_point(o["max"])) for o in obstacles]
    span_lo = min(o[0][primary_ax] for o in obs_list)
    span_hi = max(o[1][primary_ax] for o in obs_list)

    direction = 1.0 if goal[primary_ax] >= start[primary_ax] else -1.0
    margins = [clearance + 0.05, clearance + 0.3, clearance + 1.0, clearance + 2.0]

    candidates: list[list[list[float]]] = []

    def build_detour(target_coord_map: dict[int, float], x_pad: float) -> list[list[float]]:
        if direction > 0:
            p1_prim = max(eff_min[primary_ax], span_lo - x_pad)
            p2_prim = min(eff_max[primary_ax], span_hi + x_pad)
        else:
            p1_prim = min(eff_max[primary_ax], span_hi + x_pad)
            p2_prim = max(eff_min[primary_ax], span_lo - x_pad)

        w1 = list(start)
        w2 = list(goal)
        w1[primary_ax] = p1_prim
        w2[primary_ax] = p2_prim
        for ax_idx, val in target_coord_map.items():
            w1[ax_idx] = val
            w2[ax_idx] = val

        p1 = _clamp_point(to_point(w1), eff_min, eff_max)
        p2 = _clamp_point(to_point(w2), eff_min, eff_max)
        return [_round_pt(start), _round_pt(p1), _round_pt(p2), _round_pt(goal)]

    # 1. Around outer edges of individual & combined obstacles on each lateral axis
    for ax in other_axes:
        obs_min_ax = min(o[0][ax] for o in obs_list)
        obs_max_ax = max(o[1][ax] for o in obs_list)

        for m in margins:
            # +ax side
            pos_val = obs_max_ax + m
            if pos_val <= eff_max[ax] + TOLERANCE_M:
                candidates.append(build_detour({ax: min(pos_val, eff_max[ax])}, m))
            # -ax side
            neg_val = obs_min_ax - m
            if neg_val >= eff_min[ax] - TOLERANCE_M:
                candidates.append(build_detour({ax: max(neg_val, eff_min[ax])}, m))

        # Extreme boundary corridors (maximize clearance)
        candidates.append(build_detour({ax: eff_max[ax]}, clearance + 0.5))
        candidates.append(build_detour({ax: eff_min[ax]}, clearance + 0.5))

        # 2. Gaps between obstacles along this axis (e.g., Case B's Y=2.5 gap!)
        intervals = sorted((o[0][ax], o[1][ax]) for o in obs_list)
        merged: list[tuple[float, float]] = []
        for lo, hi in intervals:
            if not merged or lo > merged[-1][1]:
                merged.append((lo, hi))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        for idx in range(len(merged) - 1):
            gap_lo = merged[idx][1]
            gap_hi = merged[idx + 1][0]
            if gap_hi - gap_lo >= 2.0 * clearance - 1e-4:
                gap_mid = 0.5 * (gap_lo + gap_hi)
                candidates.append(build_detour({ax: gap_mid}, clearance + 0.1))

    # 3. Combined lateral + altitude variations (helpful when one side is open and we want distinct routes)
    ax_lat, ax_alt = other_axes[0], other_axes[1]
    obs_max_lat = max(o[1][ax_lat] for o in obs_list)
    obs_min_lat = min(o[0][ax_lat] for o in obs_list)
    for lat_val in (
        min(obs_max_lat + clearance + 0.2, eff_max[ax_lat]),
        eff_max[ax_lat],
        max(obs_min_lat - clearance - 0.2, eff_min[ax_lat]),
        eff_min[ax_lat],
    ):
        for alt_val in (eff_min[ax_alt], eff_max[ax_alt]):
            candidates.append(build_detour({ax_lat: lat_val, ax_alt: alt_val}, clearance + 0.3))

    return candidates


def _run_astar_3d(
    scene: dict[str, Any],
    mode: str = "shortest",
    avoid_points: Sequence[Point3D] | None = None,
    avoid_radius: float = 2.2,
    avoid_weight: float = 8.0,
    clearance_weight: float = 4.0,
) -> list[list[float]] | None:
    """General 3D A* pathfinder with optional avoidance penalty and clearance preference."""
    bmin = to_point(scene["bounds"]["min"])
    bmax = to_point(scene["bounds"]["max"])
    start = to_point(scene["start"])
    goal = to_point(scene["goal"])
    max_altitude = float(scene["max_altitude"])
    clearance = float(scene["clearance"])
    obstacles = scene.get("obstacles", [])

    eff_min = bmin
    eff_max = (bmax[0], bmax[1], min(bmax[2], max_altitude))

    # Adaptive grid step (0.5 m for 10x10x10 rooms; scales for larger rooms)
    dims = [eff_max[i] - eff_min[i] for i in range(3)]
    max_dim = max(dims) if dims else 10.0
    step = max(0.5, max_dim / 20.0)

    def build_axis_coords(lo: float, hi: float, extra: list[float]) -> list[float]:
        coords: list[float] = []
        v = lo
        while v <= hi + 1e-9:
            coords.append(round(min(v, hi), 4))
            v += step
        if not coords or abs(coords[-1] - hi) > 1e-4:
            coords.append(round(hi, 4))
        for e in extra:
            if lo - 1e-6 <= e <= hi + 1e-6:
                coords.append(round(min(max(e, lo), hi), 4))
        # Deduplicate close coordinates
        coords.sort()
        deduped: list[float] = []
        for c in coords:
            if not deduped or abs(c - deduped[-1]) > 0.05:
                deduped.append(c)
        return deduped

    # Inject gap midpoints and start/goal coordinates so tight exact-clearance corridors are always on-grid!
    extra_coords: list[list[float]] = [[start[0], goal[0]], [start[1], goal[1]], [start[2], goal[2]]]
    for ax in range(3):
        intervals = sorted((to_point(o["min"])[ax], to_point(o["max"])[ax]) for o in obstacles)
        for idx in range(len(intervals) - 1):
            g_lo, g_hi = intervals[idx][1], intervals[idx + 1][0]
            if g_hi > g_lo:
                extra_coords[ax].append(0.5 * (g_lo + g_hi))

    xs = build_axis_coords(eff_min[0], eff_max[0], extra_coords[0])
    ys = build_axis_coords(eff_min[1], eff_max[1], extra_coords[1])
    zs = build_axis_coords(eff_min[2], eff_max[2], extra_coords[2])

    nx, ny, nz = len(xs), len(ys), len(zs)

    def nearest_idx(arr: list[float], val: float) -> int:
        return min(range(len(arr)), key=lambda i: abs(arr[i] - val))

    start_node = (nearest_idx(xs, start[0]), nearest_idx(ys, start[1]), nearest_idx(zs, start[2]))
    goal_node = (nearest_idx(xs, goal[0]), nearest_idx(ys, goal[1]), nearest_idx(zs, goal[2]))

    def node_pos(idx: tuple[int, int, int]) -> Point3D:
        return (xs[idx[0]], ys[idx[1]], zs[idx[2]])

    # Pre-cache node clearances lazily
    clearance_cache: dict[tuple[int, int, int], float] = {}

    def get_node_clearance(idx: tuple[int, int, int]) -> float:
        if idx not in clearance_cache:
            clearance_cache[idx] = _point_clearance(node_pos(idx), obstacles)
        return clearance_cache[idx]

    avoid_pts = list(avoid_points) if avoid_points else []
    avoid_r_sq = avoid_radius * avoid_radius
    avoid_cache: dict[tuple[int, int, int], float] = {}

    def avoidance_penalty(idx: tuple[int, int, int], p: Point3D) -> float:
        if not avoid_pts:
            return 0.0
        cached = avoid_cache.get(idx)
        if cached is not None:
            return cached
        min_sq = float("inf")
        px, py, pz = p
        for ax_p, ay_p, az_p in avoid_pts:
            d_sq = (px - ax_p) ** 2 + (py - ay_p) ** 2 + (pz - az_p) ** 2
            if d_sq < min_sq:
                min_sq = d_sq
        if min_sq >= avoid_r_sq:
            val = 0.0
        else:
            val = avoid_weight * (1.0 - math.sqrt(min_sq) / avoid_radius)
        avoid_cache[idx] = val
        return val

    # 26-connected neighbors
    neighbor_offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    g_score: dict[tuple[int, int, int], float] = {start_node: 0.0}
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    open_heap: list[tuple[float, tuple[int, int, int]]] = [
        (point_distance(node_pos(start_node), goal), start_node)
    ]
    closed: set[tuple[int, int, int]] = set()

    max_expansions = 25000
    expansions = 0

    found = False
    while open_heap and expansions < max_expansions:
        _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        expansions += 1

        if current == goal_node:
            found = True
            break

        cur_pos = node_pos(current)
        cur_g = g_score[current]

        for dx, dy, dz in neighbor_offsets:
            ni = current[0] + dx
            nj = current[1] + dy
            nk = current[2] + dz
            if not (0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz):
                continue
            nxt = (ni, nj, nk)
            if nxt in closed:
                continue

            nxt_clr = get_node_clearance(nxt)
            if nxt_clr < clearance - TOLERANCE_M:
                continue

            nxt_pos = node_pos(nxt)
            # Quick midpoint clearance check (full exact segment check runs during shortcut + validate_route)
            mid_pos = (
                0.5 * (cur_pos[0] + nxt_pos[0]),
                0.5 * (cur_pos[1] + nxt_pos[1]),
                0.5 * (cur_pos[2] + nxt_pos[2]),
            )
            if _point_clearance(mid_pos, obstacles) < clearance - TOLERANCE_M:
                continue

            edge_len = point_distance(cur_pos, nxt_pos)
            penalty = avoidance_penalty(nxt, nxt_pos)
            if mode == "clearance":
                # Penalize proximity to obstacles so A* stays as wide as possible
                clr_cost = clearance_weight / max(nxt_clr, 0.05) ** 2
                step_cost = edge_len * (1.0 + clr_cost + penalty)
            else:
                step_cost = edge_len * (1.0 + penalty)

            tentative_g = cur_g + step_cost
            if tentative_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative_g
                came_from[nxt] = current
                h = point_distance(nxt_pos, goal)
                heapq.heappush(open_heap, (tentative_g + h, nxt))

    if not found:
        return None

    # Reconstruct raw path
    raw_pts: list[Point3D] = []
    cur = goal_node
    while cur in came_from:
        raw_pts.append(node_pos(cur))
        cur = came_from[cur]
    raw_pts.append(node_pos(start_node))
    raw_pts.reverse()

    # Snap exact start and goal
    raw_pts[0] = start
    raw_pts[-1] = goal

    if mode == "clearance":
        # Preserve achieved clearance while reducing waypoint count below MAX_WAYPOINTS
        achieved_clr = min(
            _segment_clearance(raw_pts[i], raw_pts[i + 1], obstacles)
            for i in range(len(raw_pts) - 1)
        )
        short = _shortcut_waypoints(raw_pts, obstacles, max(clearance, achieved_clr - 0.02))
        if len(short) > MAX_WAYPOINTS:
            short = _shortcut_waypoints(raw_pts, obstacles, clearance)
    else:
        short = _shortcut_waypoints(raw_pts, obstacles, clearance)

    # Ensure waypoint cap
    if len(short) > MAX_WAYPOINTS:
        step_skip = math.ceil(len(short) / (MAX_WAYPOINTS - 1))
        short = [short[0]] + short[1:-1:step_skip] + [short[-1]]

    return [_round_pt(p) for p in short]


def generate_candidate_routes(
    scene: dict[str, Any],
    strategy: str = "corridor_bypass",
    existing_routes: Sequence[Sequence[Sequence[float]]] | None = None,
) -> list[list[list[float]]]:
    """Generate candidate routes using the requested deterministic strategy.

    Supported strategies:
      - "direct": straight line start -> goal
      - "corridor_bypass": fast geometric detours around boxes and through gaps
      - "astar_shortest": general 3D A* (with avoidance penalties for distinct routes)
      - "astar_clearance": clearance-maximizing 3D A* (with avoidance penalties)
    """
    start = to_point(scene["start"])
    goal = to_point(scene["goal"])

    if strategy == "direct":
        return [[_round_pt(start), _round_pt(goal)]]

    if strategy == "corridor_bypass":
        return _generate_corridor_bypass(scene)

    if strategy in ("astar_shortest", "astar_clearance"):
        mode = "clearance" if strategy == "astar_clearance" else "shortest"
        candidates: list[list[list[float]]] = []
        avoid_routes: list[Sequence[Sequence[float]]] = list(existing_routes or [])[:3]

        weights = [4.0, 12.0, 25.0] if mode == "clearance" else [0.0, 0.0, 0.0]

        for pass_idx in range(3):
            avoid_pts: list[Point3D] = []
            for r in avoid_routes[:4]:
                # Sample intermediate points (exclude near start/goal so A* can leave start and reach goal)
                sampled = sample_route_points(r, step_m=0.8)
                for p in sampled:
                    if point_distance(p, start) > 1.2 and point_distance(p, goal) > 1.2:
                        avoid_pts.append(p)

            cand = _run_astar_3d(
                scene,
                mode=mode,
                avoid_points=avoid_pts if avoid_pts else None,
                avoid_radius=2.2,
                avoid_weight=10.0 + 4.0 * pass_idx,
                clearance_weight=weights[pass_idx],
            )
            if cand is not None:
                candidates.append(cand)
                avoid_routes.append(cand)

        return candidates

    raise ValueError(
        f"Unknown planning strategy '{strategy}'. "
        "Choose from: direct, corridor_bypass, astar_shortest, astar_clearance."
    )


def select_distinct_routes(
    validated_routes: Sequence[dict[str, Any]],
    preference: str = "shortest",
    max_routes: int = 3,
) -> list[dict[str, Any]]:
    """Select up to `max_routes` pairwise-distinct valid routes, favoring the best-ranked ones."""
    ranked_all = rank_routes(validated_routes, preference=preference, limit=None)
    selected: list[dict[str, Any]] = []
    for cand in ranked_all:
        if all(
            are_routes_distinct(cand["waypoints"], prev["waypoints"], threshold_m=DISTINCT_THRESHOLD_M)
            for prev in selected
        ):
            selected.append(cand)
            if len(selected) == max_routes:
                break
    return rank_routes(selected, preference=preference, limit=max_routes)


def rank_routes(
    routes: Sequence[dict[str, Any]],
    preference: str = "shortest",
    limit: int | None = 3,
) -> list[dict[str, Any]]:
    """Deterministically rank valid routes according to Section 4 rules.

    - shortest: ascending length_m
    - clearance: descending min_clearance_m
    - Primary values within 0.001 m are a tie -> secondary metric (more clearance
      for shortest, shorter length for clearance) -> fewer waypoints -> lexicographic
      waypoint order.
    """
    if preference not in ("shortest", "clearance"):
        raise ValueError(f"Invalid preference '{preference}'. Must be 'shortest' or 'clearance'.")

    def compare(a: dict[str, Any], b: dict[str, Any]) -> int:
        len_a, len_b = float(a["length_m"]), float(b["length_m"])
        clr_a, clr_b = float(a["min_clearance_m"]), float(b["min_clearance_m"])

        if preference == "shortest":
            if abs(len_a - len_b) > 0.001:
                return -1 if len_a < len_b else 1
            if abs(clr_a - clr_b) > 1e-9:
                return -1 if clr_a > clr_b else 1
        else:
            if abs(clr_a - clr_b) > 0.001:
                return -1 if clr_a > clr_b else 1
            if abs(len_a - len_b) > 1e-9:
                return -1 if len_a < len_b else 1

        wp_a, wp_b = a["waypoints"], b["waypoints"]
        if len(wp_a) != len(wp_b):
            return -1 if len(wp_a) < len(wp_b) else 1
        if wp_a != wp_b:
            return -1 if wp_a < wp_b else 1
        return 0

    sorted_routes = sorted(routes, key=functools.cmp_to_key(compare))
    if limit is not None:
        sorted_routes = sorted_routes[:limit]

    ranked: list[dict[str, Any]] = []
    for idx, r in enumerate(sorted_routes, start=1):
        entry = dict(r)
        entry["id"] = f"R{idx}"
        entry["rank"] = idx
        ranked.append(entry)
    return ranked
