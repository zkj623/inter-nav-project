"""Reduce the tangential component of the commanded slide when pulling one side of the rim.
Use only a public plan and geometry. Keep the original buffers for both stances.
"""

import numpy as np
from v1_robustslide import valid

from .stage_adapter import after, line, masks, point, rot, setup


def prefer(p, layer):
    setup()
    center = np.array(p["expected_xy"])
    d = np.subtract(p["landing"], center)
    H = rot(p["base_yaw_deg"])
    u = H[:, 0]
    v = H[:, 1] * (1.0 if d @ H[:, 1] > 0 else -1.0)
    norm = float(np.linalg.norm(d))
    bias = abs(d @ u) / norm
    base = dict(initial_ratio=float(bias), initial_length=norm, changed=False)
    if d @ v < 0.20 or bias < 0.415:
        return p, base
    with np.load(layer) as z:
        o = z["origin"]
        room = [z[k] for k in ("stowed", "opened", "fold")]
        fp = [z[k] for k in ("rest", "arms", "expand")]
        act = z["arc"]
        travel = z["carry"]
    prior = p["object_yaw_deg"]
    margin = masks(prior, fp, int(p["additional_cells"]), 7.0)
    move = np.subtract(p["retreat"], p["drop"])
    start = np.array(p["pick"])
    # Moving the center sideways from pickup is preferable to dragging obliquely.
    # Choose a shorter transfer when its incidence is equally good.
    candidates = []
    checked = []
    tried = 0
    for da in np.arange(-0.27, 0.271, 0.03):
        for db in np.arange(-0.27, 0.271, 0.03):
            h = d + [da, db]
            distance = float(np.linalg.norm(h))
            if not (0.34 <= distance <= norm + 0.082) or h @ v <= 0.25:
                continue
            ratio = float(abs(h @ u) / distance)
            if ratio > bias - 0.055:
                continue
            drop = start + h
            if not act[point(o, drop)] or not valid(travel, line(o, start, h)):
                continue
            objective = distance + 0.78 * ratio + 0.08 * np.linalg.norm(h - d)
            candidates.append((float(objective), distance, ratio, h))
    for cost, length, ratio, h in sorted(candidates, key=lambda t: t[0]):
        drop = start + h
        landing = center + h
        backup = drop + move
        tried += 1
        result = after(room, o, margin, landing, drop, backup, p["start"], p["goal"], None, True)
        if not result:
            continue
        full = dict(
            p,
            original_drop=p["drop"],
            drop=drop.tolist(),
            landing=landing.tolist(),
            retreat=backup.tolist(),
            distance_m=length,
            planned=result,
            egress=result["exit"],
        )
        checked.append((cost, full, ratio))
        if len(checked) >= 4:
            break
    base.update(
        examined=tried,
        options=len(checked),
        number=len(candidates),
        feasible=[[v[1]["landing"], v[1]["distance_m"], v[2]] for v in checked],
    )
    if not checked:
        return p, base
    cost, full, ratio = checked[0]
    base.update(changed=True, ratio=ratio)
    return full, base
