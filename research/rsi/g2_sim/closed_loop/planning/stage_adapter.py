"""Four height-band candidate selection for the exact G2 basket seed.
No actor IDs, benchmark position, parking markers or task class inputs.
"""

import math

import numpy as np
import planner
import refine_exit
from perception import rotation
from scipy import ndimage as ndi
from v1_case_graph import route, setup
from v1_release import sha
from v1_robustslide import valid
from v1_s10_graph import component

P = 0.03


def rot(deg):
    return rotation(deg)[:2, :2]


def head(x):
    return (float(x) + 180.0) % 360.0 - 180.0


def point(origin, xy):
    return tuple(np.rint((np.asarray(xy)[:2] - origin) / P).astype(int)[::-1])


def line(origin, xy, shift):
    n = max(4, int(math.ceil(np.linalg.norm(shift) / 0.004)))
    return [point(origin, p) for p in np.linspace(xy, np.asarray(xy) + shift, n + 1)]


def collision_mask(asset, angle, posture):
    """Include the exit guard for the basket and the stowed profile."""
    return refine_exit.kernel_union(asset, float(angle), posture)


def stamp(f, k, g, centroid):
    return f & ~planner.stamp(f.shape, k, point(g, centroid))


def simple(origin, grid, here, dest):
    if point(origin, here) == point(origin, dest):
        return dict(length_m=math.dist(here, dest), waypoints=[list(here), list(dest)], path=[list(here), list(dest)])
    return route(origin, grid, here, dest)


def approach_bay(origin, endpoints, wide, gate, dock):
    # The robot may expand or fold only in a common component whose
    # measured swept envelope fits. No place in this set means a hold.
    both = endpoints & wide & gate
    pos = np.argwhere(both)
    if not len(pos):
        return None
    dt = ndi.distance_transform_edt(both) * P
    xy = origin + P * pos[:, ::-1]
    dist = np.linalg.norm(xy - dock, axis=1) - 0.45 * np.minimum(dt[both], 0.16)
    return xy[int(dist.argmin())]


def after(room, origin, seeds, landing, drop, back, start, goal, params, build=False):
    rest, opened, fold = room
    st, op, sw = seeds
    depart = stamp(rest, st, origin, landing)
    open_map = stamp(opened, op, origin, landing)
    fold_map = stamp(fold, sw, origin, landing)
    a = point(origin, start)
    g = point(origin, goal)
    u = point(origin, back)
    if not (depart[a] and depart[g] and open_map[u]):
        return None
    linked = component(depart, g)
    if not linked[a]:
        return None
    # Target-vs-base near the last 18 cm is sampled in the separate
    # triangle test and monitored at runtime. All other obstacles present.
    if not valid(opened, line(origin, drop, np.subtract(back, drop))):
        return None
    area = component(open_map, u)
    site = approach_bay(origin, linked, area, fold_map, back)
    if site is None:
        return None
    if not build:
        return float(np.linalg.norm(site - back))
    return dict(
        retreat=np.asarray(back).tolist(),
        fold_xy=site.tolist(),
        to_fold=simple(origin, open_map, back, site),
        exit=simple(origin, depart, site, goal),
    )


def masks(theta, seeds, pad=1, radius=3.0):
    shapes = []
    for posture in seeds:
        k = np.zeros((151, 151), bool)
        for delta in [0.0] if radius == 0.0 else [-radius, 0.0, radius]:
            k |= collision_mask("basket_woven", head(theta + delta), posture)
        if pad:
            k = ndi.binary_dilation(k, np.ones((3, 3), bool), iterations=pad)
        shapes.append(k)
    return shapes


def replan(plan, where, observe, base, clearance=1):
    assert sha(where) == plan["grid"] and observe["accepted"]
    setup()
    with np.load(where) as f:
        room = [f[k] for k in ("stowed", "opened", "fold")]
        seeds = [f[k] for k in ("rest", "arms", "expand")]
        origin = f["origin"]
    q = observe["estimate"]
    assert q["asset"] == plan["asset"] == "basket_woven"
    shift = np.subtract(q["xy"], plan["landing"])
    d = rot(plan["base_yaw_deg"])[:, 0]
    if np.linalg.norm(shift) > 0.070 or np.dot(shift, d) < -0.013:
        return dict(found=False, reason="estimated basket too close or off planned placement", shift_m=shift.tolist())
    k = masks(q["yaw"], seeds, clearance, 0.0)
    r = after(room, origin, k, q["xy"], base[:2], plan["retreat"], plan["start"], plan["goal"], None, True)
    return dict(found=True, **r) if r else dict(found=False, reason="no guarded post-release replan")
