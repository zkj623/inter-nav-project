"""Check the axis using the visible raised handles, independently of a whole-basket PCA.
Only a broad-axis disagreement can trigger recovery. No class, fit, pose continuity or
visibility failure is waived. Fail closed for partial, one-sided or mutually inconsistent views.
"""

import math

import numpy as np
from perception import single_frame

from .axis_seed import axis
from .axis_seed import estimate as whole


def shape(points, xy):
    q = points[:, :2] - np.asarray(xy)
    x = q[(points[:, 2] > 0.382) & (points[:, 2] < 0.446) & (np.linalg.norm(q, axis=1) < 0.247)]
    if len(x) < 100:
        return dict(ok=False, why="too few")
    vals, v = np.linalg.eigh(np.cov(x.T))
    u = v[:, 1]
    if vals[1] < 8.0 * max(1.0e-8, vals[0]):
        return dict(ok=False, why="axis weak")
    ends = []
    sizes = []
    spans = []
    for sign in (1.0, -1.0):
        h = x[sign * (x @ u) > 0.130]
        if len(h) < 42:
            return dict(ok=False, why="partial")
        hi, lo = np.quantile(h, [0.925, 0.075], axis=0)
        ends.append((hi + lo) / 2.0)
        sizes.append(len(h))
        angle = h @ np.column_stack((u, [-u[1], u[0]]))
        spans.append(np.quantile(angle, 0.95, axis=0) - np.quantile(angle, 0.05, axis=0))
    spans = np.asarray(spans)
    delta = np.subtract(*ends)
    width = np.linalg.norm(delta)
    yaw = math.degrees(math.atan2(delta[1], delta[0]))
    err = np.linalg.norm(np.mean(ends, axis=0))
    ok = bool(
        0.353 <= width <= 0.415
        and err <= 0.019
        and min(sizes) / max(sizes) >= 0.48
        and min(sizes) >= 42
        and sum(sizes) >= 0.85 * len(x)
        and np.all((spans[:, 1] > 0.065) & (spans[:, 1] < 0.154))
        and spans[:, 0].max() < 0.058
    )
    return dict(ok=ok, yaw=yaw, pair_m=float(width), centering_m=float(err), point_counts=sizes, spans_m=spans.tolist())


def confirm(packets, estimate):
    obs = [shape(p, estimate["xy"]) for p in packets]
    if len(obs) != 2 or not all(x["ok"] for x in obs):
        return dict(ok=False, per_view=obs, reason="paired handle dimensions")
    error = max(axis(a["yaw"] - estimate["yaw"]) for a in obs)
    spread = axis(obs[0]["yaw"] - obs[1]["yaw"])
    return dict(ok=bool(error <= 4.0 and spread <= 3.0), axis_error_deg=error, spread_deg=spread, per_view=obs)


def estimate(files, xy, asset, yaw, profile="verify"):
    return refine(whole(files, xy, asset, yaw, profile), files)


def refine(record, files):
    if not record.get("estimate") or "checks" not in record:
        return record
    audit = confirm([single_frame(p, i)[0] for i, p in enumerate(files)], record["estimate"])
    record.update(pair_audit=audit, original_accept=record["accepted"])
    miss = {k for k, v in record["checks"].items() if not v}
    if miss == {"axis_correspondence"} and audit["ok"]:
        record.update(accepted=True, status="paired_handles_confirmed")
    return record
