#!/usr/bin/env python3
"""Boustrophedon coverage-path generator for the combine harvester (Stage 6).

Pure Python (no ROS) so it can be tested / previewed on any machine:
    python coverage_planner.py     # writes coverage_preview.png

Turn styles:
  "omega" : adjacent rows joined by a smooth FORWARD Omega (bulb) loop out in the
            headland. No reversing, no right angles, never crosses other rows.
            Needs a deep headland (~3x turning radius) + lateral swing room.
  "uturn" : skip-ordering + forward semicircle U-turns (rows visited >= 2R apart).

Output poses are (x, y, yaw) in the path frame, REP-103 (X fwd, Y left, yaw CCW).
Field = rectangle in its own frame: `length` along the driving/swath direction,
`width` across swaths; `angle` rotates it about `origin`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

Pose = Tuple[float, float, float]


@dataclass
class FieldSpec:
    origin: Tuple[float, float] = (0.0, 0.0)
    length: float = 80.0      # along driving direction (m); includes both headlands
    width: float = 23.5       # across swaths (m)
    angle: float = 0.0        # field orientation rel. +X (rad)


@dataclass
class CoverageSpec:
    swath_width: float = 2.85
    overlap: float = 0.10
    headland: float = 20.0        # margin per end; must hold the Omega bulb depth
    turning_radius: float = 6.5
    start_left: bool = True
    point_spacing: float = 1.0    # via-point spacing along a swath (m)
    turn_spacing: float = 0.5     # via-point spacing along a turn arc (m)
    turn_style: str = "omega"     # "omega" | "uturn"


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _to_map(field: FieldSpec, u: float, v: float) -> Tuple[float, float]:
    ca, sa = math.cos(field.angle), math.sin(field.angle)
    return (field.origin[0] + u * ca - v * sa, field.origin[1] + u * sa + v * ca)


def _line_points(p0, p1, spacing):
    x0, y0 = p0
    x1, y1 = p1
    d = math.hypot(x1 - x0, y1 - y0)
    if d < 1e-9:
        return [p0]
    n = max(1, int(math.ceil(d / spacing)))
    return [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(n + 1)]


def _swath_centers(field: FieldSpec, cov: CoverageSpec) -> List[float]:
    eff = cov.swath_width * (1.0 - cov.overlap)
    span = field.width - cov.swath_width
    half = cov.swath_width / 2.0
    if span <= 0.0 or eff <= 1e-6:
        return [field.width / 2.0]
    n = int(math.ceil(span / eff)) + 1
    if n == 1:
        return [field.width / 2.0]
    step = span / (n - 1)
    return [half + i * step for i in range(n)]


def _arc(cx, cy, r, a0, a1, ccw, sp):
    if ccw:
        while a1 <= a0:
            a1 += 2 * math.pi
    else:
        while a1 >= a0:
            a1 -= 2 * math.pi
    n = max(2, int(math.ceil(r * abs(a1 - a0) / sp)))
    return [(cx + r * math.cos(a0 + (a1 - a0) * i / n),
             cy + r * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]


def _omega_local(d, R, sp):
    """Bulb/Omega turn in a local frame: exit (0,0) heading +y, entry (d,0)
    heading -y, bulging to +y. Three radius-R arcs, forward-only, smooth.
    Falls back to a plain semicircle when |d| >= 2R."""
    dd = abs(d)
    s = 1.0 if d >= 0 else -1.0
    if dd >= 2.0 * R:
        return [(s * x, y) for x, y in _arc(dd / 2.0, 0.0, dd / 2.0, math.pi, 0.0, False, sp)]
    h = math.sqrt(4.0 * R * R - (2.0 * R - dd) ** 2 / 4.0)
    C1 = (R, 0.0)
    C3 = (dd - R, 0.0)
    C2 = (dd / 2.0, h)
    T1 = ((C1[0] + C2[0]) / 2.0, (C1[1] + C2[1]) / 2.0)
    T3 = ((C3[0] + C2[0]) / 2.0, (C3[1] + C2[1]) / 2.0)
    a1 = _arc(C1[0], C1[1], R, math.atan2(-C1[1], -C1[0]),
              math.atan2(T1[1] - C1[1], T1[0] - C1[0]), False, sp)
    a2 = _arc(C2[0], C2[1], R, math.atan2(T1[1] - C2[1], T1[0] - C2[0]),
              math.atan2(T3[1] - C2[1], T3[0] - C2[0]), True, sp)
    a3 = _arc(C3[0], C3[1], R, math.atan2(T3[1] - C3[1], T3[0] - C3[0]),
              math.atan2(-C3[1], dd - C3[0]), False, sp)
    return [(s * x, y) for x, y in (a1 + a2[1:] + a3[1:])]


def bulb_depth(cov: CoverageSpec) -> float:
    """How far the Omega loop reaches into the headland (m)."""
    eff = cov.swath_width * (1.0 - cov.overlap)
    return max(p[1] for p in _omega_local(eff, cov.turning_radius, cov.turn_spacing))


def _visit_order(n, skip):
    if skip <= 1:
        return list(range(n))
    order = []
    for s in range(skip):
        order.extend(range(s, n, skip))
    return order


def _order(field, cov, n):
    if cov.turn_style == "uturn":
        eff = cov.swath_width * (1.0 - cov.overlap)
        skip = max(1, int(math.ceil(2.0 * cov.turning_radius / eff))) if eff > 1e-6 else 1
        return _visit_order(n, skip)
    return list(range(n))                         # omega: adjacent serpentine


def _turn_uv(p_from, p_to, u_lo, u_hi, cov):
    """Turn points (u,v) from swath exit p_from to next swath entry p_to (both
    at the same u-end). Bulges away from the field interior."""
    u0, v0 = p_from
    _, v1 = p_to
    bulge = 1.0 if u0 > (u_lo + u_hi) / 2.0 else -1.0
    local = _omega_local(v1 - v0, cov.turning_radius, cov.turn_spacing)
    return [(u0 + bulge * ly, v0 + lx) for (lx, ly) in local]


def _poses_from_uv(field, uv):
    xy = [_to_map(field, u, v) for (u, v) in uv]
    out = []
    for i, (x, y) in enumerate(xy):
        if i < len(xy) - 1:
            yaw = math.atan2(xy[i + 1][1] - y, xy[i + 1][0] - x)
        else:
            yaw = out[-1][2] if out else field.angle
        out.append((x, y, yaw))
    return out


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def generate_segments(field: FieldSpec, cov: CoverageSpec):
    """Ordered segments for the mission executor:
        [{"kind": "swath"|"turn", "poses": [(x,y,yaw), ...]}, ...]
    swath = harvesting pass (header DOWN); turn = headland Omega loop (header UP).
    Each turn segment carries the FULL smooth arc so a FollowPath controller can
    track it exactly."""
    centers = _swath_centers(field, cov)
    if not cov.start_left:
        centers = list(reversed(centers))
    n = len(centers)
    u_lo, u_hi = cov.headland, field.length - cov.headland
    if u_hi <= u_lo:
        u_lo, u_hi = 0.0, field.length
    order = _order(field, cov, n)

    segs = []
    prev = None
    for k, idx in enumerate(order):
        v = centers[idx]
        a, b = (u_lo, u_hi) if k % 2 == 0 else (u_hi, u_lo)
        swath_uv = _line_points((a, v), (b, v), cov.point_spacing)
        if prev is not None:
            turn_uv = _turn_uv(prev, (a, v), u_lo, u_hi, cov)
            segs.append({"kind": "turn", "poses": _poses_from_uv(field, turn_uv)})
        segs.append({"kind": "swath", "poses": _poses_from_uv(field, swath_uv)})
        prev = (b, v)
    return segs


def generate_coverage_path(field: FieldSpec, cov: CoverageSpec) -> List[Pose]:
    """Full continuous path as (x, y, yaw) poses (swaths + smooth turns)."""
    out: List[Pose] = []
    for seg in generate_segments(field, cov):
        for p in seg["poses"]:
            if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 1e-6:
                out.append(p)
    return out


def path_length(poses):
    return sum(math.hypot(poses[i + 1][0] - poses[i][0], poses[i + 1][1] - poses[i][1])
               for i in range(len(poses) - 1))


def summarize(field, cov, poses):
    return {
        "swaths": len(_swath_centers(field, cov)),
        "waypoints": len(poses),
        "path_length_m": round(path_length(poses), 1),
        "turn_style": cov.turn_style,
        "headland_m": cov.headland,
        "bulb_depth_m": round(bulb_depth(cov), 1),
        "eff_swath_m": round(cov.swath_width * (1.0 - cov.overlap), 3),
    }


# --------------------------------------------------------------------------- #
# stand-alone preview
# --------------------------------------------------------------------------- #
def _preview(field, cov, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    poses = generate_coverage_path(field, cov)
    xs = [p[0] for p in poses]
    ys = [p[1] for p in poses]
    fig, ax = plt.subplots(figsize=(11, 7))
    for v in _swath_centers(field, cov):
        p0 = _to_map(field, cov.headland, v)
        p1 = _to_map(field, field.length - cov.headland, v)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="0.82", lw=7, solid_capstyle="butt")
    ax.plot(xs, ys, "-", color="tab:green", lw=1.5, label="coverage path (Omega, forward-only)")
    ax.plot(xs[0], ys[0], "*", color="black", ms=15, label="start")
    s = summarize(field, cov, poses)
    ax.set_title("Coverage  |  %s turns, %d swaths, %.0f m, headland %.0f m"
                 % (s["turn_style"], s["swaths"], s["path_length_m"], s["headland_m"]))
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    print("wrote", png)
    print("summary:", s)


if __name__ == "__main__":
    import os
    field = FieldSpec(origin=(-20.0, 0.0), length=80.0, width=23.5, angle=0.0)
    cov = CoverageSpec(headland=20.0, turning_radius=6.5, turn_style="omega")
    here = os.path.dirname(os.path.abspath(__file__))
    _preview(field, cov, os.path.join(here, "coverage_preview.png"))