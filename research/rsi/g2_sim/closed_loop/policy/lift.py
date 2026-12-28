"""Geometry and support checks for lifting. Heights are in millimetres."""

from collections.abc import Sequence
from math import isfinite


def classify(
    rim: Sequence[float],
    hand: Sequence[float],
    score: float,
    *,
    can_exit: bool,
    mode: str = "auto",
) -> tuple[str, bool]:
    """A tree score alone is insufficient to start a lift."""
    if len(rim) != 2 or len(hand) != 2 or not all(map(isfinite, (*rim, *hand, score))):
        raise ValueError("Expected two finite rim heights, two hand heights and a score")
    if not 0 <= score <= 1:
        raise ValueError("Invalid model score")
    confirmed = bool(min(rim) >= 5.0 and max(rim) - min(rim) <= 6.0 and min(hand) > 6.0)
    if not can_exit:
        return "defer", confirmed
    if mode == "slide":
        return "push_test", confirmed
    if mode == "weigh":
        return ("carry" if confirmed else "defer"), confirmed
    allowed = confirmed and (mode == "rule" or score >= 0.5)
    return ("carry" if allowed else "push_test"), confirmed


def guarded(action: str, support: float, limited: bool) -> tuple[str, str | None]:
    """Apply contact and early slip vetoes after the small vertical probe."""
    if not 0.0 <= support <= 1.0:
        raise ValueError("Bilateral contact fraction must be between zero and one")
    if support < 0.65:
        return "defer", "insufficient bilateral support"
    if limited and action == "carry":
        return "defer", "limited lift cannot certify carrying"
    return action, None
