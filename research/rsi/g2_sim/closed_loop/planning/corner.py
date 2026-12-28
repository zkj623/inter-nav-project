"""Refine long corners on the *measured* departure map, keeping all sampled cells free."""

import numpy as np
from scipy import ndimage as ndi
from v1_robustslide import valid

from .stage_adapter import line, masks, point, setup, stamp


def turn(route, layer, observation):
    wp = np.asarray(route["waypoints"], float).copy()
    setup()
    with np.load(layer) as q:
        origin = q["origin"]
        mask = masks(observation["yaw"], [q["rest"]], 1, 0.0)[0]
        occ = stamp(q["stowed"], mask, origin, observation["xy"])
    dist = ndi.distance_transform_edt(occ) * 0.03
    decisions = []
    for j in range(1, len(wp) - 1):
        start, origin_pt, end = wp[j - 1 : j + 2].copy()
        if min(np.linalg.norm(origin_pt - start), np.linalg.norm(end - origin_pt)) < 0.50:
            continue
        cost = []
        baseline = None
        for dx in range(-7, 8):
            for dy in range(-7, 8):
                v = origin_pt + 0.03 * np.r_[dx, dy]
                path = line(origin, start, v - start) + line(origin, v, end - v)
                if not valid(occ, path):
                    continue
                clearance = min(dist[p] for p in path[len(path) // 7 :])
                pivot = dist[point(origin, v)]
                length = np.linalg.norm(v - start) + np.linalg.norm(end - v)
                movement = np.linalg.norm(v - origin_pt)
                score = length - 0.35 * min(0.24, pivot) - 0.20 * min(0.24, clearance) + 0.12 * movement
                if dx == dy == 0:
                    baseline = (score, length, clearance)
                cost.append((score, dx, dy, length, clearance))
        if not baseline:
            continue
        options = [item for item in cost if item[4] >= baseline[2] - 0.0001 and item[3] < baseline[1] - 0.025]
        if not options:
            continue
        best = min(options)
        if best[0] >= baseline[0] - 0.005:
            continue
        wp[j] += 0.03 * np.asarray(best[1:3])
        decisions.append(
            dict(
                j=j,
                old=origin_pt.tolist(),
                new=wp[j].tolist(),
                old_length=float(baseline[1]),
                new_length=float(best[3]),
                min_gap=float(best[4]),
            )
        )
    r = dict(route)
    r.update(
        optimized=decisions,
        waypoints=wp.tolist(),
        old_waypoints=route["waypoints"],
        length_m=float(np.linalg.norm(np.diff(wp, axis=0), axis=1).sum()),
    )
    return r
