"""Inspect the approach before a stale object can enter the base sweep.
The range origin is the same as live_depth.scan. Only azimuth, pitch and FOV change.
"""

import math

import numpy as np

from ..planning.stage_adapter import simple
from .nearby import proposals
from .pair_gate import axis, estimate


def station(plan, layer):
    path = np.asarray(plan["ingress"]["path"])
    d = np.linalg.norm(path - np.asarray(plan["expected_xy"]), axis=1)
    ix = int(np.argmin(abs(d - 1.55)))
    with np.load(layer) as g:
        a = path[ix].copy()
        if ix < 2:
            a = np.asarray(plan["turn"])
        pre = simple(g["origin"], g["ingress"], np.asarray(plan["turn"]), a)
        post = simple(g["origin"], g["ingress"], a, np.asarray(plan["unfold_xy"]))
    return a, pre, post


def camera(pos, R, look, extra, width, height):
    center = pos + R @ np.array([0.40, 0.0, 1.33])
    delta = np.subtract(look, center[:2])
    bearing = math.atan2(delta[1], delta[0])
    tilt = math.atan2(float(center[2]) - 0.24, float(np.linalg.norm(delta))) + np.deg2rad(extra)
    x, y = math.cos(bearing), math.sin(bearing)
    fwd = np.array([x * math.cos(tilt), y * math.cos(tilt), -math.sin(tilt)])
    right = np.array([y, -x, 0.0])
    axes = np.column_stack([right, np.cross(fwd, right), fwd])
    focal = width * 0.61
    cx = width * 0.5
    cy = height * 0.5
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]])
    v, u = np.mgrid[:height, :width]
    ray = np.stack([(u + 0.5 - cx) / focal, (v + 0.5 - cy) / focal, np.ones_like(u)], axis=-1).reshape(-1, 3) @ axes.T
    return K, axes, center, ray


def aimed(query, folder, i, bp, br, xy, extra, width=488, height=326):
    folder.mkdir(parents=True, exist_ok=True)
    K, axes, center, rays = camera(bp, br, xy, extra, width, height)
    if hasattr(query, "synthetic_depth"):
        z = query.synthetic_depth(center, rays)
    else:
        norm = np.linalg.norm(rays, axis=1)
        z = np.full(len(rays), np.inf, "f")
        for j, dir in enumerate(rays / norm[:, None]):
            q = query.raycast_closest(tuple(map(float, center)), tuple(map(float, dir)), 3.25)
            if (
                not q.get("hit")
                or str(q.get("rigidBody", "")).startswith("/robot")
                or str(q.get("collision", "")).startswith("/robot")
            ):
                continue
            z[j] = float(q["distance"]) / norm[j]
    path = folder / ("v%02d.npz" % i)
    np.savez_compressed(path, K=K, depth_m=np.asarray(z, "f").reshape(height, width), camera_to_world=axes, eye=center)
    print("RANGE_SCAN early", i, int(np.isfinite(z).sum()), flush=True)
    return path


def approach_scan(query, folder, bp, br, prior, asset, yaw, *, retry=False):
    offsets, size = ((-4.0, 10.0), (576, 384)) if retry else ((-6.0, 6.0), (488, 326))
    files = [aimed(query, folder, i, bp, br, prior, delta, *size) for i, delta in enumerate(offsets)]
    return localize(files, prior, asset, yaw)


def localize(files, prior, asset, yaw):
    """Find a unique pair of handles in two measured depth views."""
    picks = proposals(files, prior)
    candidates = []
    found = []
    for v in picks[:6]:
        if axis(v["yaw"] - yaw) > 18.0:
            continue
        a = estimate(files, np.array(v["xy"]), asset, yaw, "released")
        candidates.append(a)
        if a.get("accepted") and a.get("pair_audit", {}).get("ok"):
            found.append(a)
    if len(found) == 1:
        return dict(**found[0], candidates=picks)
    return dict(
        status="ambiguous" if len(found) > 1 else "unconfirmed", accepted=False, candidates=picks, results=candidates
    )
