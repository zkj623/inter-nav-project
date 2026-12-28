"""Replay geometric and decision gates from reduced traces without loading Isaac Sim.

The recorded controller score is an input. This module does not re-render RGB,
infer object mass or read the recorded decision to choose an action.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..control.follow_test import Following
from ..policy.alignment import handoff
from ..policy.decision import allow_confirmation, decide
from ..policy.follow_plane import compare
from ..policy.frozen_observer import relative
from ..policy.lift import classify, guarded
from ..policy.probe_order import choose
from ..sensing.slope_scan import Compare
from .catalog import RECORDS


@dataclass(frozen=True)
class Replay:
    run: str
    action: str
    probes: tuple[str, ...]
    lag_mm: tuple[float, ...] = ()
    rise_mm: tuple[float, ...] = ()


def _vertical(sample: dict) -> tuple[dict, bool, tuple[float, ...]]:
    data = np.asarray(sample["ranges_mm"], dtype=float)
    counts = np.asarray(sample["coverage"])
    if data.shape != (50, 6) or counts.shape != (50, 4):
        raise ValueError("Expected fifty frames with two heights and four range strips")
    if counts.min() < 3:
        return {"action": "defer"}, True, ()
    frames = [
        dict(t=i / 20, tcp_m=[[0, 0, h * 0.001] for h in row[:2]], points=c.tolist(), range_mm=row[2:].tolist())
        for i, (row, c) in enumerate(zip(data, counts))
    ]
    detector = Following(frames[:10])
    limited = any(detector.step(frame) for frame in frames[10:])
    _, rise, _ = relative(data[None].astype("f"))
    hands = data[-7:, :2].mean(0) - data[:10, :2].mean(0)
    action, _ = classify(rise[0], hands, sample["score"], can_exit=sample["can_exit"])
    final, _ = guarded(action, sample["support"], limited)
    return {"action": final}, limited, tuple(map(float, rise[0]))


def replay(sample: dict) -> Replay:
    """Recompute an approach decision and the actual sequence of contact tests."""
    tag = sample["run"]
    if sample["clear"]:
        return Replay(tag, "detour", ())

    first = choose(sample["relative_goal_m"], [0.0, 0.0], sample["axis_deg"])["first"]
    trace: list[str] = []
    lags: list[float] = []
    rise: tuple[float, ...] = ()
    limited = False

    def lift() -> dict:
        nonlocal rise, limited
        trace.append("active_weigh")
        result, limited, rise = _vertical(sample["vertical"])
        return result

    def stroke(index: int) -> dict:
        record = sample["strokes"][index]
        sensor = Compare(None, (0.0, 0.0), sample["yaw_rad"])
        check = sensor.assess(record["before"], record["after"], record["command_m"], record["contact"])
        check["actually_reached"] = bool(record["arrived"])
        check["success"] = bool(check["success"] and check["actually_reached"])
        check["following"] = compare(check, record["base_m"], record["command_m"])
        check["success"] = check["following"]["proceed"]
        lag = check["following"]["lag_m"]
        if lag is not None:
            lags.append(lag * 1000.0)
        return check

    def slide() -> dict:
        trace.append("test_slide")
        result = stroke(0)
        if allow_confirmation(
            result["following"],
            lifted_first=first == "lift",
            limited=limited,
            reached=result["actually_reached"],
            contact=result["contact_fraction"],
        ):
            trace.append("confirm_slide")
            second = stroke(1)
            result["success"] = second["success"] and second["contact_fraction"] >= 0.80
        return result

    decision = decide(first, slide=slide, lift=lift, prepare_slide=lambda: None)
    return Replay(tag, decision.action, tuple(trace), tuple(lags), rise)


def replay_all(root: Path = RECORDS) -> list[Replay]:
    rows = (root / "probes.jsonl").read_text(encoding="utf-8").splitlines()
    return [replay(json.loads(line)) for line in rows]


def check_alignment(root: Path = RECORDS) -> int:
    samples = json.loads((root / "wrist.json").read_text(encoding="utf-8"))
    checks = 0
    for s in samples:
        points = [v["estimate"] for v in s["votes"]]
        rays = [dict(status="accepted", observation=v) for v in s["votes"]]
        anchor = np.asarray(s["anchor_mm"]) * 0.001
        for mode, expected in s["expected_shift_mm"].items():
            delta, note = handoff(points, anchor, rays, s, mode)
            if not math.isclose(note["shift_mm"][1], expected, abs_tol=1e-7):
                raise ValueError(f"Correction mismatch for {s['source']} / {mode}")
            if not np.allclose(1000 * delta, np.array(s["anchor_mm"]) + [0, expected], atol=1e-7, rtol=0):
                raise ValueError("Inconsistent correction units")
            checks += 1
    return checks
