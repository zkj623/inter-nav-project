"""Recover rim motion and evaluate the frozen forest from measurements in millimetres."""

import numpy as np

LAYOUTS = ("open", "narrow", "sill")


def nominal(o):
    if set(o) != {"size", "layout", "travel"}:
        raise ValueError("Expected only size, layout and travel")
    layout = LAYOUTS.index(o["layout"])
    g = np.eye(3)[layout]
    return np.r_[g, o["size"], o["travel"]].astype("f")


def relative(distance, eye="both"):
    if distance.shape[1:] != (50, 6) or not np.isfinite(distance).all():
        raise ValueError("Expected 10 reference and 40 current measurements")
    z = distance[:, :, :2]
    r = distance[:, :, 2:].reshape(len(z), 50, 2, 2)
    if not np.all((r > 5.0) & (r < 520.0)):
        raise ValueError("Range missing or outside sensor band")
    # A positive distance change with no matching rise means that the pad slipped up the side.
    dpad = z - z[:, :10].mean(1, keepdims=True)
    offset = (r - r[:, :10].mean(1, keepdims=True)).mean(-1)
    surface = dpad - offset
    if eye != "both":
        j = {"left": 0, "right": 1}[eye]
        for a in (surface, offset):
            a[:, :, 1 - j] = a[:, :, j]
    q = surface[:, 10:]
    sl = offset[:, 10:]
    end = q[:, -7:].mean(1)
    geometry = np.c_[
        end,
        end.min(1),
        end.max(1),
        np.abs(end[:, 0] - end[:, 1]),
        q.max(1),
        q.std(1),
        q[:, 12:24].mean(1),
        sl.max(1),
        sl.mean(1),
        sl[:, -7:].mean(1),
        sl[:, -7:].std(1),
        np.diff(q, axis=1).std(1),
    ]
    return geometry.astype("f"), end, sl[:, -7:].mean(1)


def vector(g, x, r, depth, eye="both"):
    if x.shape != (len(g), 40, 12) or not np.isfinite(x).all():
        raise ValueError("Expected a finite 40 by 12 motor history per trial")
    f = np.c_[g, x.mean(1), x.std(1), x.max(1), x.min(1), x[:, -7:].mean(1), x[:, -7:].std(1)]
    if depth:
        f = np.column_stack((f, relative(r, eye)[0]))
    return f.astype("f")


def walk(forest, key, x):
    nodes = forest[key + "_data"]
    root = forest[key + "_offset"]
    j = np.repeat(root[None], len(x), axis=0)
    k = np.broadcast_to(np.arange(len(x))[:, None], j.shape)
    for _ in range(16):
        live = nodes[j, 0] >= 0
        if not live.any():
            break
        sel = j[live]
        ft = nodes[sel, 2].astype(int)
        right = x[k[live], ft] > nodes[sel, 3]
        j[live] = nodes[sel, right.astype(int)].astype(int)
    if not np.all(nodes[j, 0] < 0):
        raise ValueError("Forest traversal exceeded the trained maximum depth")
    return nodes[j, 5:].mean(1)
