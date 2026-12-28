"""Local reacquisition when a mapped obstacle moved. The same center proposal and bimanual
axis test are independent of the requested landing. No simulator identity, no release label.
"""

import math

import numpy as np
from bk_local2 import axis
from bk_local2 import estimate as coarse_fit
from perception import single_frame
from scipy.ndimage import binary_dilation, label

from .pair_gate import refine


def proposals(files, anchor):
    pts = np.vstack([single_frame(f, i)[0] for i, f in enumerate(files)])
    delta = pts[:, :2] - anchor
    roi = (pts[:, 2] > 0.382) & (pts[:, 2] < 0.445) & (np.linalg.norm(delta, axis=1) < 1.32)
    P = delta[roi]
    if len(P) < 160:
        return []
    grid = np.zeros((300, 300), bool)
    u, v = np.rint(P.T / 0.01).astype(int) + 150
    grid[v, u] = True
    mask, count = label(binary_dilation(grid, iterations=2))
    centers = []
    for j in range(1, count + 1):
        cloud = P[mask[v, u] == j]
        if len(cloud) < 65:
            continue
        centered = cloud - cloud.mean(0)
        w = np.linalg.eigh(np.cov(centered.T))[1]
        ext = np.ptp(np.quantile(centered @ w, [0.04, 0.96], axis=0), axis=0)
        if not (0.056 < ext[1] < 0.162 and ext[0] < 0.050):
            continue
        centers.append(np.quantile(cloud, [0.08, 0.92], axis=0).mean(0))
    boxes = []
    for i, a in enumerate(centers):
        for b in centers[i + 1 :]:
            diff = a - b
            size = np.linalg.norm(diff)
            if 0.351 < size < 0.416:
                point = np.mean([a, b], axis=0)
                boxes.append(
                    dict(
                        xy=(point + anchor).tolist(),
                        yaw=math.degrees(math.atan2(diff[1], diff[0])),
                        d=float(np.linalg.norm(point)),
                        w=float(size),
                    )
                )
    return sorted(boxes, key=lambda u: u["d"])


def recover(query, folder, bp, br, anchor, asset, yaw):
    # Use two wider-FOV depth views from the same range head. No unobserved map center is accepted.
    from .wide_sensor import scan as wide

    files = [wide(query, folder, i, bp, br, pitch, width=456, height=312) for i, pitch in enumerate([64.0, 80.0])]
    boxes = proposals(files, np.asarray(anchor))
    scores = []
    for b in boxes[:5]:
        if axis(b["yaw"] - yaw) > 20.0:
            continue
        rec = coarse_pair(files, np.asarray(b["xy"]), asset, yaw, "released")
        scores.append(rec)
        if rec.get("accepted") and rec.get("pair_audit", {}).get("ok"):
            return dict(**rec, wide_candidates=boxes)
    return dict(accepted=False, status="no unique nearby pair confirmed", wide_candidates=boxes, checks=scores)


def coarse_pair(files, xy, asset, yaw, profile="verify"):
    return refine(coarse_fit(files, xy, asset, yaw, profile), files)
