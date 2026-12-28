"""Reduce shallow seam crossings while preserving grid clearance for the original room."""

import numpy as np
from v1_robustslide import valid

from .stage_adapter import line


def straighten(route, layer):
    wp = np.array(route["waypoints"], dtype=float)
    if len(wp) < 4:
        return route
    with np.load(layer) as d:
        origin = d["origin"]
        free = d["ingress"]
    change = []
    for j in range(1, len(wp) - 2):
        dx, dy = wp[j + 1] - wp[j]
        if abs(dy) < 0.8 or abs(dx) > 0.18 * abs(dy) or abs(dx) < 0.025:
            continue
        t = wp.copy()
        t[j : j + 2, 0] = np.mean(t[j : j + 2, 0])
        if not all(valid(free, line(origin, a, b - a)) for a, b in zip(t, t[1:])):
            continue
        wp = t
        change.append(j)
    z = dict(route)
    z.update(
        waypoints=wp.tolist(),
        aligned_segments=change,
        source=route["waypoints"],
        length_m=float(np.linalg.norm(np.diff(wp, axis=0), axis=1).sum()),
    )
    return z
