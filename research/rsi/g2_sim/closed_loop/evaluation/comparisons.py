"""Cross-check published comparisons against the measurements from individual runs."""

from __future__ import annotations

import math
from pathlib import Path

from .catalog import CONDITIONS, PRIMARY, TASKS, index, passed, records, require


def verify_stages(root: Path, audit: dict, motion: dict) -> None:
    """Keep the primary online runs separate from the S04 fixture controls."""
    stages = index(records(root / "stages.csv"), "run")
    require(len(stages) == 55, "Missing stage table entries")
    for name in PRIMARY + CONDITIONS:
        stage, result, history = stages[name], audit[name], motion[name]
        require(stage["archive"] == result["version"] == "v109", f"Unexpected online version: {name}")
        require(stage["task"] == result["task"] and stage["layout"] == result["layout"], f"Setup mismatch: {name}")
        require(stage["trial_sequence"] == result["probe"], f"Probe order mismatch: {name}")
        require(stage["action"] == result["decision"] and stage["decision_verified"] == "True", f"Decision: {name}")
        require(stage["valid_camera_calls"] == history["valid_camera_calls"], f"Frame count: {name}")
        require(stage["static_task_ok"] == result["calibrated_pass"], f"Task mismatch: {name}")
        require(stage["contact_extra"] == result["calibrated_contact"], f"Contact mismatch: {name}")
        require(
            math.isclose(float(stage["moved_cm"]), 100 * float(history["displacement_m"]), abs_tol=1e-6),
            f"Displacement mismatch: {name}",
        )
        if name in PRIMARY:
            require(stage["visual"] == "target_visible" and int(stage["valid_camera_calls"]) > 0, f"Visibility: {name}")
            require(stage["release_checked"] == stage["connected_after"] == "True", f"Missing post-check: {name}")


def verify_controls(root: Path, audit: dict, motion: dict) -> None:
    """Reject mismatched timing and load pairs even if their aggregate means agree."""
    directory = root / "comparisons"
    timing = index(records(directory / "timing.csv"), "task")
    require(set(timing) == set(TASKS), "Missing timing pair")
    for task, pair in timing.items():
        for key, policy, seconds in [("first", "direct", "seconds_a"), ("second", "auto", "seconds_b")]:
            name = pair[key]
            result = audit[name]
            require(result["task"] == task and result["layout"] == "original", f"Wrong timing setup: {name}")
            require(result["method"] == policy and result["version"] == "v107", f"Wrong timing method: {name}")
            require(passed(result) and pair["both_pass"] == "True", f"Unfinished timing run: {name}")
            require(
                math.isclose(float(pair[seconds]), float(motion[name]["physics_s"]), abs_tol=1e-7),
                f"Wrong duration: {name}",
            )
        saved = float(pair["seconds_a"]) - float(pair["seconds_b"])
        require(math.isclose(saved, float(pair["time_saved_s"]), abs_tol=1e-7), f"Timing difference: {task}")

    load = index(records(directory / "load.csv"), "record")
    expected = {(task, method) for task in ("S01-T08", "S04-T07") for method in ("auto", "direct")}
    require(len(load) == 4 and {(r["room"], r["policy"]) for r in load.values()} == expected, "Incomplete load pairs")
    for name, row in load.items():
        result, history = audit[name], motion[name]
        require(result["task"] == row["room"] and result["method"] == row["policy"], f"Load pairing: {name}")
        require(float(history["mass_kg"]) == 4.0 and not passed(result), f"Load control: {name}")
        require(
            math.isclose(float(row["end_shift_mm"]), 1000 * float(history["displacement_m"]), abs_tol=1e-6),
            f"Load displacement mismatch: {name}",
        )
