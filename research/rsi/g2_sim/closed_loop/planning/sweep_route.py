"""Axis-preferred loaded moves and measured exit turns. Only commit checked candidates.
All static and carry maps are from the same planner. No mesh edits or contact exceptions.
"""

import numpy as np
from v1_robustslide import valid

from .stage_adapter import after, line, masks, point, rot, setup, stamp


def lateral(p, layer):
    setup()
    target = np.asarray(p["landing"])
    center = np.asarray(p["expected_xy"])
    v = target - center
    u = rot(p["base_yaw_deg"])[:, 0]
    b = rot(p["base_yaw_deg"])[:, 1]
    if abs(v @ u) < 0.005 or abs(v @ u) > 0.28 * np.linalg.norm(v):
        return p
    with np.load(layer) as w:
        origin = w["origin"]
        layers = [w[q] for q in ("stowed", "opened", "fold")]
        seeds = [w[q] for q in ("rest", "arms", "expand")]
        reach = w["arc"]
        transfer = w["carry"]
    guard = masks(p["object_yaw_deg"], seeds, p["additional_cells"], 7.0)
    start = np.array(p["pick"])
    backward = np.subtract(p["retreat"], p["drop"])
    for distance in np.arange(0.15, p["distance_m"] + 0.02, 0.03):
        step = b * distance * np.sign(v @ b)
        # Make a parallel move only if it does not lengthen the holding segment.
        if distance > p["distance_m"] + 0.001:
            break
        drop = start + step
        new = center + step
        backup = drop + backward
        if not reach[point(origin, drop)] or not valid(transfer, line(origin, start, step)):
            continue
        route = after(layers, origin, guard, new, drop, backup, p["start"], p["goal"], None, True)
        if route is None:
            continue
        return dict(
            p,
            former_target=list(target),
            drop=drop.tolist(),
            distance_m=float(distance),
            retreat=backup.tolist(),
            landing=new.tolist(),
            planned=route,
            egress=route["exit"],
        )
    return p


def straighten_end(route, layer, obs):
    setup()
    w = np.array(route["waypoints"])
    if len(w) < 4:
        return route
    a, b, c, d = w[-4:]
    if np.linalg.norm(d - b) > 0.9 or abs((b - a)[1]) > 0.035 or abs((b - a)[0]) < 0.4:
        return route
    if abs((c - b)[0]) < 0.13 or abs((c - b)[1]) < 0.13:
        return route
    corner = np.array([d[0], b[1]])
    if np.linalg.norm(corner - b) < 0.05:
        return route
    increment = np.linalg.norm(corner - b) + np.linalg.norm(d - corner) - np.linalg.norm(c - b) - np.linalg.norm(d - c)
    if increment > 0.26:
        return route
    with np.load(layer) as f:
        origin = f["origin"]
        k = masks(obs["yaw"], [f["rest"]], 1, 0.0)[0]
        grid = stamp(f["stowed"], k, origin, obs["xy"])
        if not valid(grid, line(origin, b, corner - b) + line(origin, corner, d - corner)):
            return route
    w[-2] = corner
    return dict(
        route,
        waypoints=w.tolist(),
        corner_source=c.tolist(),
        length_m=float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum()),
    )
