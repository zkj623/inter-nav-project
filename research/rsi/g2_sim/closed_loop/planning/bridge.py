"""Replace two short consecutive bends by one grid-checked intersection.
The candidate must avoid grazing both revisions of the floor-joint detector,
including the cases where the entire short segment was inside the old dead zone.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from v1_robustslide import valid

from .stage_adapter import line, masks, point, setup, stamp
from .wheel_tracks import acquire, offsets


def risk(a, b, wheel, rules):
    delta = b - a
    L = np.linalg.norm(delta)
    if L < 1.0e-6:
        return {"score": -1.0, "angle_sin": 0.0}
    axis = int(abs(delta[0]) >= abs(delta[1]))
    ratio = abs(delta[axis]) / L
    result = dict(score=0.04, angle_sin=float(ratio))
    perpendicular = 1 - axis
    ref = rules[axis]
    if ratio >= 0.52 or not len(ref):
        return result
    u, v = sorted([a[axis], b[axis]])
    lo, hi = sorted([a[perpendicular], b[perpendicular]])
    for z in wheel:
        match = (ref[:, 2] >= lo + z[perpendicular] - 0.035) & (ref[:, 1] <= hi + z[perpendicular] + 0.035)
        if not np.any(match):
            continue
        x = ref[match, 0] - z[axis]
        near = np.maximum(u - x, x - v)
        gap = float(np.min(near) - 0.022)
        if gap < result["score"]:
            result.update(axis=axis, edge=float(x[np.argmin(near)] + z[axis]), axle=z.tolist(), score=gap)
    return result


def connect(route, layer, obs, plan):
    setup()
    pts = np.array(route["waypoints"], float)
    rules = acquire(plan["scene"])
    axle = offsets(plan)
    if len(pts) < 4:
        return route
    with np.load(layer) as r:
        g = r["origin"]
        room = stamp(r["stowed"], masks(obs["yaw"], [r["rest"]], 1, 0.0)[0], g, obs["xy"])
    metric = distance_transform_edt(room) * 0.03
    opts = []
    cases = []
    for i in range(1, len(pts) - 2):
        a, b, c, d = pts[i - 1 : i + 3]
        ab, bc, cd = [np.linalg.norm(q - p) for p, q in [(a, b), (b, c), (c, d)]]
        if ab < 0.24 or not (0.08 <= bc < 0.18) or cd < 0.13:
            continue
        focus = risk(b, c, axle, rules)
        if focus["score"] > 0.01:
            continue
        before = ab + bc + cd
        checks = 0
        for x in range(-11, 12):
            for y in range(-10, 11):
                v = c + 0.03 * np.r_[x, y]
                l1 = np.linalg.norm(v - a)
                l2 = np.linalg.norm(d - v)
                if min(l1, l2) < 0.13 or l1 + l2 > before + 0.100:
                    continue
                cut = min(risk(a, v, axle, rules)["score"], risk(v, d, axle, rules)["score"])
                if cut < 0.020:
                    continue
                r, k = point(g, v)
                if not (0 <= r < room.shape[0] and 0 <= k < room.shape[1]) or metric[r, k] < 0.055:
                    continue
                ok = True
                for drift in map(np.array, ((0.0, 0.0), (0.006, 0.0), (-0.006, 0.0), (0.0, 0.006), (0.0, -0.006))):
                    if not valid(room, line(g, a + drift, v - a) + line(g, v + drift, d - v)):
                        ok = False
                        break
                if not ok:
                    continue
                checks += 1
                gamma = float(np.dot((v - a) / l1, (d - v) / l2))
                if gamma < -0.17:
                    continue
                cost = (
                    l1
                    + l2
                    - before
                    + 0.2 * np.linalg.norm(v - c)
                    - min(cut, 0.03) * 3.0
                    - 0.20 * min(metric[r, k], 0.18)
                    - 0.03 * gamma
                )
                opts.append((float(cost), i, v.tolist(), cut, focus))
        cases.append(dict(index=i, attempts=checks, issue=focus))
    if not opts:
        return dict(route, bridge=dict(changed=False, possible=cases))
    cost, i, mid, m, f = min(opts, key=lambda q: q[0])
    w = np.concatenate([pts[:i], np.array(mid)[None], pts[i + 2 :]])
    return dict(
        route,
        waypoints=w.tolist(),
        length_m=float(np.linalg.norm(w[1:] - w[:-1], axis=1).sum()),
        bridge=dict(
            changed=True, old=pts[i : i + 2].tolist(), new=mid, min_proximity_or_angle_score=m, possible=cases, source=f
        ),
    )
