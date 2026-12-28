"""Order two physical probes using estimated geometry, never a fixture label."""

import math
from collections.abc import Sequence


def choose(
    destination: Sequence[float],
    center: Sequence[float],
    angle_deg: float,
    friction: float = 0.9,
    uncertainty_deg: float = 4.0,
) -> dict:
    """Prefer a slide along the handles if it is short and directionally plausible."""
    if len(destination) != 2 or len(center) != 2:
        raise ValueError("A transfer requires two planar coordinates")
    dx, dy = destination[0] - center[0], destination[1] - center[1]
    distance = math.hypot(dx, dy)
    if not all(map(math.isfinite, (distance, angle_deg, friction, uncertainty_deg))) or distance < 0.1:
        raise ValueError("Invalid transfer geometry")
    if friction < 0 or uncertainty_deg < 0:
        raise ValueError("Negative friction or uncertainty")
    heading = math.degrees(math.atan2(dy, dx))
    deviation = abs((heading - angle_deg + 90.0) % 180.0 - 90.0)
    limit = math.degrees(math.atan(friction))
    slide_seconds = distance / 0.034
    carry_seconds = 2 * 16.2 + 3.1 + distance / 0.045
    slide_first = deviation + uncertainty_deg <= limit and slide_seconds < carry_seconds
    return dict(
        first="lateral" if slide_first else "lift",
        incoming_basket_deg=float(angle_deg),
        angle_to_handle_axis_deg=deviation,
        uncertainty_deg=uncertainty_deg,
        limit_deg=limit,
        nominal_mu=friction,
        travel_m=distance,
        time_proxy_s=dict(ground=slide_seconds, raised=carry_seconds),
    )
