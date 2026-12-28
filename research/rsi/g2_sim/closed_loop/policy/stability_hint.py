"""Diagnostic for a measured planar contact probe. It never authorizes motion.
Uses only paired distance strips, the intended direction, base travel, and contact share.
Each deletion removes the matched signed scan line on all four sides.
"""

from ..sensing.slope_scan import Compare
from .follow_plane import compare


def check(before, after, center, heading_rad, base_motion, intended, fraction):
    sensor = Compare(None, center, heading_rad)
    if len(before) != len(after) or len(before) == 0:
        raise ValueError("incomplete scan")

    def keys(z):
        return (z["axis"], z["side"], z["line"])

    if any(keys(a) != keys(b) for a, b in zip(before, after)):
        raise ValueError("scan line mismatch")
    lines = sorted(set(v["line"] for v in before))

    def verdict(drop):
        keep = [i for i, x in enumerate(before) if x["line"] != drop]
        a = [before[i] for i in keep]
        b = [after[i] for i in keep]
        check = sensor.assess(a, b, intended, fraction)
        obs = compare(check, base_motion, intended)
        valid = check.get("forward_m") is not None and obs["lag_m"] is not None
        return dict(
            omitted_line_mm=None if drop is None else 1000.0 * drop,
            kept=len(keep),
            valid=valid,
            acceptable=check["success"],
            follow=obs["proceed"] if valid else None,
            lag_mm=obs["lag_m"] * 1000.0 if valid else None,
            shift_mm=check.get("forward_m") * 1000.0 if valid else None,
        )

    first = verdict(None)
    votes = [verdict(line) for line in lines]
    usable = [v for v in votes if v["valid"]]
    lags = [v["lag_mm"] for v in usable]
    switches = sum(v["follow"] != first["follow"] for v in usable)
    reason = (
        "incomplete scan"
        if len(usable) != len(votes) or not first["valid"]
        else "changed decision"
        if switches
        else "unchanged"
    )
    return dict(
        all_lines=first,
        total=len(votes),
        valid=len(usable),
        positive=sum(bool(v["follow"]) for v in usable),
        reversals=switches,
        low_mm=min(lags, default=None),
        high_mm=max(lags, default=None),
        request_review=reason != "unchanged",
        reason=reason,
        recomputed=votes,
    )
