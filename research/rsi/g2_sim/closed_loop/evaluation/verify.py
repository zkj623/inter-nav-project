"""Cross-check frozen evidence and, optionally, its original data-volume inputs."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from .catalog import (
    ARMS,
    CONDITIONS,
    PRIMARY,
    RECORDS,
    TASKS,
    contact,
    digest,
    index,
    passed,
    records,
    require,
    stream_json,
    summarize,
)
from .comparisons import verify_controls, verify_stages


def verify_files(root: Path) -> int:
    manifest = root / "SHA256SUMS"
    files = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        value, rel = line.split("  ", 1)
        path = root / rel
        require(not path.is_symlink() and path.resolve().is_relative_to(root.resolve()), f"Outside records: {rel}")
        require(rel not in files and re.fullmatch("[0-9a-f]{64}", value), f"Malformed checksum entry {rel}")
        require(digest(path) == value, f"Checksum mismatch: {rel}")
        files[rel] = value
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p != manifest}
    require(files.keys() == actual, "Unlisted or missing files in records")
    return len(files)


def verify_pairs(root: Path, audit: dict, motion: dict) -> None:
    attempts = index(records(root / "cross/attempts.csv"), "tag")
    pairs = records(root / "cross/matched.csv")
    require(len(attempts) == len(pairs) == 32, "Incomplete crossed comparison")
    expected = {(task, offset) for task in TASKS for offset in (-8, 8)}
    for arm in ARMS:
        group = [q for q in attempts.values() if q["arm"] == arm]
        require(
            len(group) == 8 and {(r["room"], int(r["offset_mm"])) for r in group} == expected, f"Invalid cells in {arm}"
        )
    for name, row in attempts.items():
        r = audit[name]
        require(r["task"] == row["room"] and r["version"] == row["version"], f"Program mismatch {name}")
        require(r["layout"] == ("drift" if int(row["offset_mm"]) > 0 else "drift_neg"), f"Bad displacement {name}")
        require(row["task"] == r["calibrated_pass"] and (row["strict"] == "True") == contact(r), f"Wrong score {name}")
        require(
            motion[name]["valid_camera_calls"] == "0" and row["replayed_commands_match"] == "True", f"Bad prefix {name}"
        )
        require(abs(float(row["anchor_drift_mm"])) <= 0.5, f"Depth anchor moved in {name}")
    schemes = {
        "wrist_old": ("oldd", "oldw", "align"),
        "wrist_new": ("newd", "neww", "align"),
        "controller_wrist": ("oldw", "neww", "grasp"),
        "controller_depth": ("oldd", "newd", "grasp"),
    }
    unique = set()
    for pair in pairs:
        a, b = attempts[pair["a"]], attempts[pair["b"]]
        scheme = pair["comparison"]
        require((a["arm"], b["arm"], pair["matched_at"]) == schemes[scheme], f"Swapped arms in {scheme}")
        require(a["source"] == b["source"] == pair["source"], f"Unmatched source {pair['a']}")
        require(all(a[k] == b[k] for k in ("room", "offset_mm")), f"Different conditions in {scheme}")
        require(pair["matched"] == pair["configuration"] == pair["same_near"] == "True", f"Not comparable: {pair['a']}")
        require(
            math.isclose(float(pair["a_s"]), float(pair["b_s"]), abs_tol=1e-6)
            and float(pair["prefix_s"]) >= float(pair["a_s"]) - 0.051,
            f"Short prefix {scheme}",
        )
        require(
            int(pair["delta_pass"]) == int(b["task"] == "True") - int(a["task"] == "True"),
            f"Wrong pass change {scheme}",
        )
        require(
            int(pair["delta_contact"]) == int(b["strict"] == "True") - int(a["strict"] == "True"),
            f"Wrong contact change {scheme}",
        )
        unique.add((scheme, a["room"], a["offset_mm"]))
    require(len(unique) == 32, "Repeated pair")
    refs = records(root / "cross/fidelity.csv")
    require(len(refs) == 8 and all(v["identical_samples"] == "True" for v in refs), "Invalid reference replays")


def verify_decisions(path: Path, runs: dict, frozen: bool) -> tuple[set[str], int]:
    episodes = index(records(path / "episodes.csv"), "episode")
    observations = index(list(stream_json(path / "observations.jsonl")), "row")
    choices = index(records(path / "choices.csv"), "row")
    names = {v["record"] for v in episodes.values()}
    require(choices.keys() == observations.keys(), "Labels and observations are not one-to-one")
    require(len(episodes) == len(names) == 32 and len(choices) == (100 if frozen else 84), "Decision coverage mismatch")
    visited = set()
    for token, ep in episodes.items():
        name = ep["record"]
        raw = runs[name]
        require(raw["result_sha"] == ep["physical_run_sha"] and raw["task"] == ep["task"], f"Unknown record {name}")
        require(ep["split_unit"] == raw["task"][:3], f"Invalid split unit {name}")
        require((ep["recorded"] == "True") == frozen and bool(ep["source_prefix"]) == frozen, f"Mixed sources {name}")
        if frozen:
            require(
                ep["live_calls"] == "0" and runs[ep["source_prefix"]]["task"] == ep["task"], f"Bad live label {name}"
            )
        seq = sorted((v for v in choices.values() if v["episode"] == token), key=lambda v: int(v["sequence"]))
        require(
            len(seq) == int(ep["stages"]) and ">".join(v["selected"] for v in seq) == ep["history"],
            f"Bad history {name}",
        )
        seen = set()
        for i, v in enumerate(seq):
            row = observations[v["row"]]
            require(set(row) == {"row", "step", "observed"} and row["step"] == v["event"], f"Malformed step in {name}")
            require(
                int(v["sequence"]) == i and (i == 0 or float(seq[i - 1]["when_s"]) <= float(v["when_s"])),
                f"Out of order {name}",
            )
            expected = seq[i + 1]["row"] if i + 1 < len(seq) else ""
            require(v["next_row"] == expected, f"Broken reference in {name}")
            state = row["observed"]
            require(
                set(state).issubset(
                    {
                        "early",
                        "observed_route",
                        "near",
                        "proposed_path",
                        "handoff",
                        "lift_test",
                        "slide_test",
                        "repeated_slide",
                    }
                ),
                f"Unexpected feature in {name}",
            )
            for key, action in [
                ("slide_test", "test_slide"),
                ("lift_test", "test_lift"),
                ("repeated_slide", "confirm_slide"),
            ]:
                require((key in state) == (action in seen), f"Future information in {name}")
            seen.add(v["selected"])
            visited.add(v["row"])
    require(visited == choices.keys(), "Unreferenced labels")
    folds = records(path / "room_folds.csv")
    require(len(folds) == len(episodes) * 4, "Wrong number of room splits")
    for room in {t[:3] for t in TASKS}:
        subset = index([r for r in folds if r["held_room"] == room], "episode")
        require(subset.keys() == episodes.keys(), f"Missing episode in {room}")
        for k, r in subset.items():
            require(r["role"] == ("test" if episodes[k]["split_unit"] == room else "train"), f"Room leakage {room}/{k}")
    return names, len(choices)


def verify_versions(archive: Path, versions: dict) -> int:
    """Check each execution manifest and every file it covers, including shared modules."""
    checked = 0
    for version, record in versions.items():
        require(re.fullmatch("v[0-9]+", version), f"Invalid version: {version}")
        directory = archive / version
        manifest = directory / "seal.json"
        require(digest(manifest) == record["seal"], f"Changed manifest: {version}")
        data = json.loads(manifest.read_bytes())
        require(
            data["version"] == version and (data.get("parent") or "") == record["base"], f"Wrong lineage: {version}"
        )
        require(data["files"][data["main"]] == record["program_sha"], f"Wrong entry point: {version}")
        for name, expected in data["files"].items():
            path = directory / name
            require(path.parent == directory and not path.is_symlink(), f"Invalid file: {version}/{name}")
            require(digest(path) == expected, f"Changed code: {version}/{name}")
            checked += 1
    return checked


def verify_workspace(root: Path, runs: dict, versions: dict) -> int:
    """Verify small source records without opening USD or requesting a GPU."""
    for tag, run in runs.items():
        require(re.fullmatch(r"[-_a-z0-9]+", tag), f"Bad run name {tag!r}")
        d = root / "runs" / tag
        for file, key in [("submitted.json", "metadata_sha"), ("exit.json", "exit_sha"), ("result.json", "result_sha")]:
            if run[key]:
                require(digest(d / file) == run[key], f"Changed source {tag}/{file}")
    return verify_versions(root / "archive", versions)


def verify(root: Path = RECORDS, workspace: Path | None = None) -> dict:
    count = verify_files(root)
    runs = index(records(root / "runs.csv"), "name")
    audit = index(records(root / "audit.csv"), "run")
    motion = index(records(root / "motion.csv"), "run")
    missing = index(records(root / "not_run.csv"), "name")
    versions = index(records(root / "versions.csv"), "version")
    require(len(runs) == 331 and len(missing) == 29 and runs.keys().isdisjoint(missing), "Attempt count or overlap")
    require(len(audit) == 175 and audit.keys() == motion.keys() <= runs.keys(), "Invalid audit roster")
    require(Counter(r["runner_exit"] for r in runs.values()) == {"0": 321, "137": 7, "139": 3}, "Runner exits")
    require(sum(bool(r["roster"]) for r in runs.values()) + len(missing) == 285, "Registry coverage")
    for name, run in runs.items():
        require(versions[run["version"]]["seal"] == run["seal"], f"Seal mismatch {name}")
        require(run["runner_exit"] == "0" or run["qualified_pass"] != "True", f"Unclean exit counted {name}")
    for name, case in audit.items():
        raw = runs[name]
        m = motion[name]
        for key, key2 in [
            ("task", "task"),
            ("decision", "selected_action"),
            ("calibrated_pass", "qualified_pass"),
            ("calibrated_contact", "qualified_extra"),
            ("alarms", "alarm_count"),
            ("goal_mm", "position_mm"),
        ]:
            require(case[key] == raw[key2], f"Audit disagrees for {name}/{key}")
        if passed(case):
            require(
                all(case[k] == "True" for k in ["reached", "calibrated", "reset_checked", "signed_setup", "task_pass"])
                and case["alarms"] == "0"
                and float(case["goal_mm"]) <= 55.0,
                f"Invalid acceptance {name}",
            )
            require(
                float(m["stop_speed_m_s"]) < 0.012 and m["guard_ok"] == m["program_ok"] == "True",
                f"Motion check {name}",
            )
        if contact(case):
            require(
                passed(case) and m["mesh_pass"] == "True" and float(m["peak_mesh_mm"]) <= 2.5, f"Contact gate {name}"
            )
        if case["decision"] == "detour":
            require(not contact(case) and m["valid_camera_calls"] == "0", f"Detour claims grasp {name}")
    verify_stages(root, audit, motion)
    verify_controls(root, audit, motion)
    verify_pairs(root, audit, motion)
    real, n = verify_decisions(root / "decisions/observed", runs, False)
    fixed, m = verify_decisions(root / "decisions/replayed", runs, True)
    require(real.isdisjoint(fixed), "Duplicate decisions")
    report = summarize(root)
    require(all(contact(audit[x]) for x in PRIMARY), "Primary score changed")
    require(sum(v["camera_calls"] for v in report["online"]) == 85, "Camera call count")
    require([audit[x]["decision"] for x in CONDITIONS] == ["carry", "push", "defer", "detour"], "Fixture decisions")
    require(audit["syspin04"]["refusal"] == "True" and not passed(audit["syspin04"]), "Fixed control")
    require([report["fixed_approach"][k]["contact"] for k in ARMS] == [5, 6, 7, 8], "Crossed results")
    require(round(report["matched_depth"]["saved_pct"], 2) == 9.07, "Timing check")
    checked_sources = verify_workspace(workspace, runs, versions) if workspace else 0
    return dict(
        checksummed_files=count,
        starts=len(runs),
        audited=len(audit),
        not_run=len(missing),
        versions=len(versions),
        decisions=n + m,
        private_records_checked=bool(workspace),
        archived_files_checked=checked_sources,
    )
