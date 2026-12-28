"""Account for wheel width near long internal coplanar edges in the public room mesh.
The floor, contact normals, force and terminal tests in physics are untouched.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from v1_robustslide import valid

from .stage_adapter import after, line, masks, point, rot, setup, stamp


def acquire(scene):
    d = json.loads((Path(os.environ["F"]) / "assets/seams03" / (scene + ".json")).read_text())
    return np.asarray(d["edges"]).reshape(-1, 3), np.asarray(d["horizontal"]).reshape(-1, 3)


def offsets(plan):
    return np.array([[x, y] for x in [-0.23, 0.23] for y in [-0.218, 0.218]]) @ rot(plan["base_yaw_deg"]).T


def margin(a, b, axles, rules, span=0.24):
    # Contacts are at the four axles, plus up to 20 mm in the cross-track direction.
    # Concentrate on the slowing segment. Crossing almost at right angles is not scored.
    delta = b - a
    L = np.linalg.norm(delta)
    if L < 0.10:
        return 0.04
    k = int(abs(delta[1]) < abs(delta[0]))
    if abs(delta[k]) / L > 0.15:
        return 0.04
    mesh = rules[k]
    edge = 0.04
    p0 = b - delta * min(L, span) / L
    for point0 in axles:
        right = b + point0
        left = p0 + point0
        lo, hi = sorted([right[1 - k], left[1 - k]])
        relevant = (mesh[:, 2] >= lo - 0.022) & (mesh[:, 1] <= hi + 0.022)
        if not relevant.any():
            continue
        floor = mesh[relevant, 0]
        x0, x1 = sorted([right[k], left[k]])
        gap = np.maximum(np.maximum(x0 - floor, floor - x1), 0.0)
        edge = min(edge, float(gap.min() - 0.020))
    return edge


def guided(route, layer, measurement, plan):
    original = route
    way = np.array(route["waypoints"], float)
    if len(way) < 3:
        return original
    a, b, c = way[-3:].copy()
    if abs((b - a)[0]) > 0.015 or min(np.linalg.norm(b - a), np.linalg.norm(b - c)) < 0.60:
        return original
    axle = offsets(plan)
    lines = acquire(plan["scene"])
    m0 = margin(a, b, axle, lines)
    if m0 > 0.012:
        return original
    setup()
    with np.load(layer) as w:
        G = w["origin"]
        available = stamp(w["stowed"], masks(measurement["yaw"], [w["rest"]], 1, 0.0)[0], G, measurement["xy"])
    clean = ndi.distance_transform_edt(available) * 0.03
    length0 = np.linalg.norm(a - b) + np.linalg.norm(c - b)
    choices = []
    for dx in np.arange(-0.065, 0.0651, 0.0025):
        for dy in np.arange(-0.24, 0.181, 0.030):
            p = b + np.r_[dx, dy]
            extra = np.linalg.norm(a - p) + np.linalg.norm(c - p) - length0
            if extra > 0.080 or clean[point(G, p)] < 0.120:
                continue
            m = margin(a, p, axle, lines)
            if m < max(m0 + 0.008, 0.010):
                continue
            if not all(
                valid(available, line(G, a + [v, 0.0], p - a) + line(G, p + [v, 0.0], c - p))
                for v in (0.0, -0.006, 0.006)
            ):
                continue
            score = extra + 0.18 * abs(dy) + 0.08 * abs(dx) - 9.0 * min(m, 0.020)
            choices.append((float(score), p.tolist(), m, float(extra)))
    if not choices:
        return original
    _, p, m, e = min(choices)
    way[-2] = p
    out = dict(
        route,
        waypoints=way.tolist(),
        length_m=float(np.linalg.norm(np.diff(way, axis=0), axis=1).sum()),
        edge_plan=dict(
            before=b.tolist(),
            now=p,
            old_gap_m=m0,
            new_gap_m=m,
            added_length_m=e,
            choices=len(choices),
            tracking_allowance_m=0.006,
        ),
    )
    return out


def place(plan, layer):
    # Operate only on a lateral candidate with an almost horizontal withdrawal.
    drop = np.array(plan["drop"])
    retreat = np.array(plan["retreat"])
    pick = np.array(plan["pick"])
    if abs((drop - pick)[0]) > 0.005 or abs((drop - retreat)[1]) > 0.01:
        return plan
    axles = offsets(plan)
    seams = acquire(plan["scene"])
    m0 = margin(drop, retreat, axles, seams)
    setup()
    with np.load(layer) as z:
        g = z["origin"]
        reach = z["arc"]
        travel = z["carry"]
        groups = [z[q] for q in ("rest", "arms", "expand")]
        areas = [z[q] for q in ("stowed", "opened", "fold")]
    guards = masks(plan["object_yaw_deg"], groups, 2, 7.0)
    choices = []
    for steps in range(7):
        offset = np.r_[0.0, math.copysign(float(steps) * 0.03, (drop - pick)[1])]
        y = drop + offset
        back = retreat + offset
        landing = np.array(plan["landing"]) + offset
        gap = margin(y, back, axles, seams)
        if not reach[point(g, y)] or not valid(travel, line(g, pick, y - pick)):
            continue
        path = after(areas, g, guards, landing, y, back, plan["start"], plan["goal"], None, True)
        if not path:
            continue
        cost = float(np.linalg.norm(offset) - 8.0 * min(0.030, gap))
        choices.append((cost, steps, y, back, landing, gap, path))
    if not choices:
        return plan
    cost, steps, y, back, landing, gap, path = min(choices, key=lambda q: q[0])
    return dict(
        plan,
        retreat=back.tolist(),
        drop=y.tolist(),
        landing=landing.tolist(),
        distance_m=float(np.linalg.norm(y - pick)),
        planned=path,
        egress=path["exit"],
        withdrawal_guard=dict(old_m=m0, estimated_m=gap, extra_cells=steps, choices=len(choices)),
    )
