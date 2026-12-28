"""Re-use the pre-survey static mask only to reject known background clutter.
Keep both original frames and the unfiltered decision. No actor handles, truth or task labels.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from perception import single_frame
from scipy.ndimage import distance_transform_edt

from .pair_gate import estimate


def exclusion(grid):
    with np.load(grid) as u:
        g = u["origin"]
        res = float(u["resolution"])
        dist = distance_transform_edt(~u["blocked"]) * res
    assert abs(res - 0.03) < 1.0e-5
    return g, res, dist


def retry(files, old, xy, name, yaw, grid, folder):
    if old["accepted"]:
        return old
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / "original.json"
    f.write_text(json.dumps(old, indent=2, allow_nan=False))
    new = []
    used = []
    g, res, dist = exclusion(grid)
    for i, p in enumerate(files):
        pts, pix = single_frame(p, i)
        x, y = np.rint((pts[:, :2] - g) / res).astype(int).T
        ok = (x >= 0) & (y >= 0) & (x < dist.shape[1]) & (y < dist.shape[0])
        ok[ok] = dist[y[ok], x[ok]] > 0.05
        with np.load(p) as z:
            pack = dict(z)
        remove = pix[~ok, :2].astype(int)
        pack["depth_m"][remove[:, 1], remove[:, 0]] = np.inf
        used.append(dict(raw=len(pts), excluded=int(np.sum(~ok)), kept=int(ok.sum())))
        path = folder / p.name
        np.savez_compressed(path, **pack)
        new.append(path)
    q = estimate(new, xy, name, yaw, "released")
    q.update(
        background_review=dict(
            original_status=old["status"],
            mask_sha=hashlib.sha256(grid.read_bytes()).hexdigest(),
            counts=used,
            clearance_m=0.05,
        )
    )
    if q["accepted"] and not q.get("pair_audit", {}).get("ok"):
        q.update(accepted=False, status="foreground_missing_handle_pair")
    (folder / "review.json").write_text(json.dumps(q, indent=2, allow_nan=False))
    return q


def public(scene):
    assert scene in ("S01", "S03", "S04", "S05")
    return Path(os.environ["F"]) / "perception" / "raw03" / ("raw_" + scene) / "geometry" / (scene + ".npz")
