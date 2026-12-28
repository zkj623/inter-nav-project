"""One late correction at the ACT to inverse kinematics handoff."""

from typing import Literal

import numpy as np

from ..control.terminal import fuse
from .fuse_reliable import propose

LateralMode = Literal["wrist", "depth", "constant", "agreement"]
MODES = ("wrist", "depth", "constant", "agreement")
BIAS_MM = 1.7


def handoff(lateral, anchor, rays, detection, mode: LateralMode = "wrist"):
    """Return an offset in metres. Record all lateral diagnostics in millimetres."""
    if mode not in MODES:
        raise ValueError(f"Unknown alignment mode {mode!r}")
    if np.shape(anchor) != (2,) or not np.isfinite(anchor).all():
        raise ValueError("A finite, two-dimensional depth anchor is required")
    delta, note = fuse(lateral, anchor)
    if mode == "wrist":
        return delta, note

    note["candidate_mm"] = note["shift_mm"]
    if mode == "agreement":
        confidence = propose(note["anchor_mm"][1], rays, detection["spread_mm"], BIAS_MM)
        note["confidence"] = confidence
        shift = confidence["delta_y"]
    else:
        shift = -BIAS_MM if mode == "constant" else 0.0
    delta[1] = anchor[1] + shift * 0.001
    note.update(method=mode, shift_mm=[0.0, shift])
    return delta, note
