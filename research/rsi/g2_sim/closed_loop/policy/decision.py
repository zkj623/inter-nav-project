"""High-level interaction policy, shared by the simulator and sensor-log replay.

A trial callback performs exactly one physical probe. A failed lift is followed by
at most one lateral test. That test may include a separately guarded confirmation.
"""

from collections.abc import Callable, Mapping
from typing import Any, Literal, NamedTuple

Probe = Callable[[], Mapping[str, Any]]
First = Literal["lateral", "lift"]


class Decision(NamedTuple):
    evidence: dict[str, Any]
    sequence: str
    at_surface: bool

    @property
    def action(self) -> str:
        return self.evidence["action"]


def allow_confirmation(
    tracking: Mapping[str, Any],
    *,
    lifted_first: bool,
    limited: bool,
    reached: bool,
    contact: float,
) -> bool:
    """Request one more 12 mm test only after a constrained lift and marginal slip."""
    lag = tracking.get("lag_m")
    progress = tracking.get("object_along_m")
    return bool(
        lifted_first
        and limited
        and reached
        and tracking.get("original_pass")
        and not tracking.get("proceed")
        and lag is not None
        and 0.0015 < lag <= 0.004
        and progress is not None
        and progress >= 0.008
        and 0.80 <= contact <= 1.0
    )


def _lift(lift: Probe) -> dict[str, Any]:
    outcome = dict(lift())
    if outcome.get("action") not in ("carry", "push_test", "defer"):
        raise ValueError("Invalid lift verdict")
    return outcome


def decide(
    first: First,
    *,
    slide: Probe,
    lift: Probe,
    prepare_slide: Callable[[], None],
) -> Decision:
    """Choose a transfer, retaining the last arm pose for release on failure.

    Geometry only orders the tests. A failed, incomplete or weakly held slide
    never grants permission to move the object over the full route.
    """
    if first == "lateral":
        attempt = slide()
        reached = attempt.get("actually_reached", True)
        if reached and attempt["success"]:
            return Decision(
                dict(
                    measured=True,
                    action="push",
                    reason="coherent planar response at floor",
                    progress_m=attempt["forward_m"],
                ),
                "planar",
                True,
            )
        if reached and 0.8 <= attempt["contact_fraction"] <= 1.0:
            outcome = _lift(lift)
            if outcome["action"] != "carry":
                outcome.update(action="defer", reason="both trials failed")
            return Decision(outcome, "planar_then_lift", False)
        return Decision(dict(measured=True, action="defer", reason="lost grip while testing slide"), "planar", True)

    if first != "lift":
        raise ValueError(f"Unknown first probe {first!r}")

    outcome = _lift(lift)
    if outcome["action"] != "push_test":
        return Decision(outcome, outcome["action"], False)

    prepare_slide()
    attempt = slide()
    if attempt.get("actually_reached", True) and attempt["success"]:
        outcome.update(action="push", reason="ground displacement confirmed", progress_m=attempt["forward_m"])
    else:
        outcome.update(action="defer", reason="no verified planar response")
    return Decision(outcome, "lift_then_planar", True)
