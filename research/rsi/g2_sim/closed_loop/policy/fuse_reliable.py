"""A small offline candidate for the last lateral update. All positions and confidence scales in mm.
It combines a fixed surveyed calibration, two-pitch disagreement, and per-wrist agreement.
The variance terms are heuristic scales, not calibrated probabilities.
"""

import math

import numpy as np


def propose(anchor_y_mm, raw, spread_mm, bias_mm=1.7):
    anchor_y_mm = float(anchor_y_mm)
    prior = anchor_y_mm - float(bias_mm)
    depth_error = max(0.15, float(spread_mm) / 2.0)
    coarse_bin = 2.5
    records = []
    margin = []
    for v in raw:
        if v["status"] != "accepted":
            continue
        z = v["observation"]
        left, right = float(z["left"]["y"]), float(z["right"]["y"])
        candidate = float(z["estimate"][1])
        delta = abs(left - right)
        # A stable median alone cannot reject a stable but one-sided false edge.
        if delta > coarse_bin or abs(candidate - 0.5 * (left + right)) > coarse_bin * 0.5:
            continue
        records.append(candidate)
        margin.append(delta)
    detail = dict(
        accepted=len(records),
        depth_scale_mm=depth_error,
        calibrated=prior,
        confidence_weight=0.0,
        estimate_y=prior,
        use=False,
        reason="less than three consistent binocular matches",
    )
    if len(records) >= 3:
        m = float(np.median(records[-5:]))
        mad = 1.4826 * float(np.median(abs(np.array(records[-5:]) - m)))
        wvar = mad * mad + coarse_bin**2 / 12.0 + float(np.median(margin[-5:])) ** 2 * 0.25
        zscore = abs(m - prior) / math.sqrt(wvar + depth_error**2)
        detail.update(wrist_midpoint_mm=m, wrist_spread_mm=mad, normalized_gap=zscore)
        if zscore > 2.5:
            detail["reason"] = "unresolved disagreement between calibrated depth and wrists"
        else:
            gain = depth_error**2 / (depth_error**2 + wvar)
            detail.update(
                confidence_weight=gain, use=True, estimate_y=prior + gain * (m - prior), reason="agreement checked"
            )
    detail["delta_y"] = float(np.clip(detail["estimate_y"] - anchor_y_mm, -4.0, 4.0))
    detail["estimate_y"] = detail["delta_y"] + anchor_y_mm
    return detail
