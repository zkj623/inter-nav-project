"""Compare odometry with anonymous depth-strip progress before a long transfer."""

import math
from collections.abc import Mapping, Sequence


def compare(check: Mapping, observed_base: Sequence[float], intent: Sequence[float], budget_m: float = 0.0015) -> dict:
    """A longitudinal lag can veto a positive edge test. It cannot override a failed test."""
    if len(observed_base) != 2 or len(intent) != 2:
        raise ValueError("Expected planar displacement and direction")
    if not all(map(math.isfinite, (*observed_base, *intent, budget_m))) or budget_m < 0:
        raise ValueError("Invalid planar measurement")
    length = math.hypot(*intent)
    if length < 1e-6:
        raise ValueError("Empty travel direction")
    progress = float(sum(x * (axis / length) for x, axis in zip(observed_base, intent)))
    measured = check.get("forward_m")
    valid = measured is not None and math.isfinite(measured) and progress > 0.004
    lag = float(progress - measured) if valid else None
    follows = lag is not None and lag <= budget_m
    accepted = bool(check["success"])
    return dict(
        base_along_m=progress,
        object_along_m=measured,
        budget_m=budget_m,
        lag_m=lag,
        tracks=follows,
        original_pass=accepted,
        proceed=accepted and follows,
    )
