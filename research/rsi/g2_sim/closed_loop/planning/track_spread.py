"""Slide a shallow interception waypoint to avoid sustained near-parallel traversal of a floor joint.
Update only if both adjoining segments and lateral error offsets remain in the observed map.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from v1_robustslide import valid

from .stage_adapter import line, masks, point, setup, stamp
from .wheel_tracks import acquire, offsets


def strip_clearance(a, b, wheel, edges):
    delta = b - a
    L = np.linalg.norm(delta)
    if L < 0.18:
        return 0.04
    dim = int(abs(delta[0]) >= abs(delta[1]))
    if abs(delta[dim]) / L > 0.455:
        return 0.04
    low, high = sorted([a[1 - dim], b[1 - dim]])
    u, v = sorted([a[dim], b[dim]])
    reference = edges[dim]
    w = 0.04
    for z in wheel:
        m = reference[(reference[:, 2] >= low + z[1 - dim] - 0.035) & (reference[:, 1] <= high + z[1 - dim] + 0.035)]
        if not len(m):
            continue
        dx = m[:, 0] - z[dim]
        gap = np.maximum(u - dx, dx - v)
        w = min(w, float(np.min(gap) - 0.020))
    return w


def amend(route, layer, measurement, plan):
    setup()
    with np.load(layer) as z:
        g = z["origin"]
        mask = masks(measurement["yaw"], [z["rest"]], 1, 0.0)[0]
        area = stamp(z["stowed"], mask, g, measurement["xy"])
    edges = acquire(plan["scene"])
    wheels = offsets(plan)
    dist = distance_transform_edt(area) * 0.03
    w = np.array(route["waypoints"]).copy()
    changes = []
    for j in range(1, len(w) - 1):
        a, b, c = w[j - 1 : j + 2].copy()
        first = np.linalg.norm(b - a)
        second = np.linalg.norm(c - b)
        if not (first >= 0.30 and first < 0.85 and second >= 0.12):
            continue
        original = strip_clearance(a, b, wheels, edges)
        if original > 0.012:
            continue
        options = []
        for x in range(-7, 8):
            for y in range(-5, 6):
                v = b + 0.03 * np.r_[x, y]
                if dist[point(g, v)] < 0.06:
                    continue
                gap = min(strip_clearance(a, v, wheels, edges), strip_clearance(v, c, wheels, edges))
                if gap < max(0.01, original + 0.005):
                    continue
                cost = np.linalg.norm(v - a) + np.linalg.norm(c - v)
                if cost > first + second + 0.17:
                    continue
                ok = True
                for drift in [
                    np.array(t) for t in ((0.0, 0.0), (0.005, 0.0), (-0.005, 0.0), (0.0, 0.005), (0.0, -0.005))
                ]:
                    if not valid(area, line(g, a + drift, v - a) + line(g, v + drift, c - v)):
                        ok = False
                        break
                if not ok:
                    continue
                score = (
                    cost + 0.28 * np.linalg.norm(v - b) - min(gap, 0.025) * 3.0 - 0.15 * min(dist[point(g, v)], 0.18)
                )
                options.append((float(score), v.tolist(), gap))
        if options:
            _, pt, gap = min(options)
            w[j] = pt
            changes.append(dict(old=b.tolist(), new=pt, old_gap=original, estimated_score=gap, n=len(options)))
    return dict(
        route,
        waypoints=w.tolist(),
        revised_crossings=changes,
        length_m=float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum()),
    )
