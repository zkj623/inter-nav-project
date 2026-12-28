"""Offline, read-only re-evaluation of the authorized measurements and motion banks."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from ..simulation.config import Settings
from ..simulation.session import check_environment
from .catalog import CONDITIONS, PRIMARY, TASKS, require, summarize


def _read(path):
    return json.loads(path.read_bytes())


def _images(folder):
    paths = sorted(folder.glob("v*.npz"))
    require(len(paths) == 2, f"Missing depth pair in {folder.name}")
    return paths


def _compare_pose(estimate, saved, tag):
    require(estimate["accepted"] == saved["accepted"], f"{tag}: pose acceptance changed")
    if not estimate["accepted"]:
        return
    a, b = estimate["estimate"], saved["estimate"]
    require(a["asset"] == b["asset"], f"{tag}: wrong asset")
    require(math.dist(a["xy"], b["xy"]) <= 5e-5, f"{tag}: centre changed")
    require(abs((a["yaw"] - b["yaw"] + 90) % 180 - 90) <= 0.05, f"{tag}: heading changed")


def _verify_act(folder: Path, deploy: Path) -> tuple[int, float]:
    """Reconstruct the recurrent state strictly in capture order for one episode."""
    import numpy as np

    from ..sensing.actor import load_actor

    calibration = _read(folder / "calibration.json")
    require(calibration["mode"] == "guard", f"Unexpected ACT mode in {folder.parent.name}")
    actor = load_actor(deploy, calibration["mode"])
    frames = sorted(folder.glob("[0-9][0-9][0-9].npz"))
    peak_error = 0.0
    for i, path in enumerate(frames):
        require(path.stem == f"{i:03d}", f"Missing ACT input before {path.name}")
        with np.load(path, allow_pickle=False) as packet:
            requested, _ = actor.predict(packet["rgb"], packet["qpos"])
            saved = packet["requested"]
        require(saved.shape == requested.shape == (50, 16), "ACT output shape changed")
        error = float(np.abs(saved - requested).max())
        require(error <= 1e-6, f"{folder.parent.name}/{path.name}: ACT discrepancy {error}")
        peak_error = max(peak_error, error)
    return len(frames), peak_error


def replay_lab(workspace: Path, *, verify_act: bool = False) -> dict:
    """Recompute depth registration, grid reachability and strength from saved ranges."""
    check_environment(Settings(workspace, TASKS[0]))
    import numpy as np

    from ..planning.nav_world import initial_path
    from ..policy.probe_live import Weigh
    from ..sensing.near_view import localize
    from ..sensing.pair_gate import estimate
    from ..simulation import workflow
    from ..simulation.robot import Robot

    assets = {t: Settings(workspace, t).verify() for t in TASKS}
    counts = {"approaches": 0, "close_poses": 0, "post_poses": 0, "routes": 0, "lift_scores": 0}
    for tag in PRIMARY + CONDITIONS:
        d = workspace / "runs" / tag
        p = _read(d / "plan.json")
        early = "early_again" if (d / "early_again.json").exists() else "early"
        prior = np.asarray(p["expected_xy"])
        scan = localize(_images(d / early), prior, p["asset"], p["object_yaw_deg"])
        _compare_pose(scan, _read(d / (early + ".json")), tag)
        counts["approaches"] += 1
        saved = _read(d / "detour_fresh.json")
        pose = scan["estimate"]
        route = initial_path(p, d / "layers.npz", pose["xy"], pose["yaw"], saved["location"])
        require(route["free"] == saved["free"], f"{tag}: route changed")
        counts["routes"] += 1
        if route["free"]:
            continue
        before = estimate(_images(d / "pre_scan"), prior, p["asset"], p["object_yaw_deg"], "verify")
        _compare_pose(before, _read(d / "pre_scan.json"), tag)
        counts["close_poses"] += 1
        actual = _read(d / "execution_plan.json")
        if (d / "accepted_pose.json").is_file():
            after = estimate(
                _images(d / "post_scan"), np.asarray(actual["landing"]), p["asset"], p["object_yaw_deg"], "released"
            )
            _compare_pose(after, _read(d / "accepted_pose.json"), tag)
            counts["post_poses"] += 1
        if (d / "inference.json").is_file():
            saved_lift = _read(d / "inference.json")
            original = _read(d / "before_alternative.json") if (d / "before_alternative.json").is_file() else actual
            probe = Weigh(
                None, None, before["estimate"]["xy"], math.radians(p["base_yaw_deg"]), original["distance_m"], d
            )
            probe.frames = _read(d / "weigh_trace.json")
            predicted = probe.decide(saved_lift["usable_transfer"], "auto")
            require(
                predicted["action"] == saved_lift["action"]
                and math.isclose(predicted["carry_score"], saved_lift["carry_score"], abs_tol=1e-6),
                f"{tag}: changed lift prediction",
            )
            counts["lift_scores"] += 1
    require(callable(workflow.execute) and callable(Robot.tick), "Simulator integration is missing")
    result = dict(assets=assets, recomputed=counts, simulation_started=False)
    if verify_act:
        deploy = Path(os.environ["W"]) / "deploy"
        predictions = {tag: _verify_act(workspace / "runs" / tag / "vision", deploy) for tag in PRIMARY}
        expected = {row["run"]: row["camera_calls"] for row in summarize()["online"]}
        actual = {tag: count for tag, (count, _) in predictions.items()}
        require(expected == actual, "ACT replay coverage mismatch")
        result["act_calls"] = actual
        result["max_abs_error"] = max(error for _, error in predictions.values())
    return result
