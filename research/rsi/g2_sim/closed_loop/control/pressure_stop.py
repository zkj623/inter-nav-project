"""Monitor opposing pad loads using a 100 ms window of contact impulses."""

import math
from collections import deque
from collections.abc import Mapping

PADS = ("gripper_l_inner", "gripper_l_outer", "gripper_r_inner", "gripper_r_outer")
WINDOW_STEPS = 12
PHYSICS_HZ = 120
LOW_N = 2.0
HIGH_N = 16.0


class Squeeze:
    def __init__(self) -> None:
        self.window: deque[list[float]] = deque(maxlen=WINDOW_STEPS)

    def add(self, signals: Mapping[str, float]) -> dict | None:
        """Return the braking evidence for sustained asymmetry, or None."""
        forces = [PHYSICS_HZ * float(signals.get(key, 0.0)) for key in PADS]
        if not all(math.isfinite(v) and v >= 0 for v in forces):
            raise ValueError("Invalid pad impulse magnitude")
        self.window.append(forces)
        if len(self.window) < WINDOW_STEPS:
            return None
        averages = [sum(col) / WINDOW_STEPS for col in zip(*self.window)]
        if min(averages) < LOW_N and max(averages) > HIGH_N:
            return dict(window=WINDOW_STEPS, minimum_N=LOW_N, maximum_N=HIGH_N, mean_N=averages, labels=list(PADS))
        return None
