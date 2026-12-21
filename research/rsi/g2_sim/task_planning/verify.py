#!/usr/bin/env python3
"""Verify the published tables with Python 3.10+ and no third-party dependencies."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

from evaluation.decisions import check_decisions
from evaluation.evidence import verify as verify_evidence
from records_io import CASES, RECORDS, ROOMS, collect, digest, read_json, read_rows

TASKS = {f"{room}-T{i:02d}" for room in ROOMS for i in range(1, 11)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    return read_rows(RECORDS / (name + ".csv"))


def count(table, column):
    return sum(int(item[column]) for item in table)


def unique(table, key, ids):
    index = {row[key]: row for row in table}
    require(len(index) == len(table) and index.keys() == set(ids), f"Missing/duplicate {key}")
    return index


def check_manifest(archive):
    manifest = {}
    for line in (RECORDS / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        sha, name = line.split("  ")
        require(re.fullmatch(r"[a-z0-9_]+\.csv", name) and name not in manifest, line)
        require(digest(RECORDS / name) == sha, f"Changed table: {name}")
        manifest[name] = sha
    require(set(manifest) == {p.name for p in RECORDS.glob("*.csv")}, "CSV manifest mismatch")
    if archive is not None:
        rebuilt = collect(archive)
        require(rebuilt.keys() == manifest.keys(), "Archive table names differ")
        for name, raw in rebuilt.items():
            require(raw == (RECORDS / name).read_bytes(), f"Archive mismatch: {name}")
        print(f"Archive matches all {len(rebuilt)} tables.")


def check_perception():
    coverage = rows("coverage")
    require([x["room"] for x in coverage if x["in_primary_statistics"] == "True"]
            == list(ROOMS), "Primary scenes changed")
    prefixes = rows("prefixes")
    for policy, expected in (("b", (5, 180, 15)), ("d", (7, 120, 16))):
        accepted = {}
        for room in ROOMS:
            group = [x for x in prefixes if x["scene"] == room and x["policy"] == policy]
            require([int(x["frames"]) for x in group] == [6, 12, 24, 36], f"Prefixes: {room}")
            first = next((x for x in group if int(x["complete"])), None)
            require([x for x in group if int(x["selected"])] == ([first] if first else []),
                    f"Not first complete prefix: {policy}/{room}")
            if first:
                accepted[room] = int(first["frames"])
        cost = sum(accepted.get(room, 36) for room in ROOMS)
        tracks = [x for x in rows("instances") if x["policy"] == policy]
        require(Counter(x["scene"] for x in tracks) == {r: 3 for r in accepted},
                "Expected 3 local tracks per accepted room")
        require((len(accepted), cost, count(tracks, "rgb")) == expected, "Observation totals")
        print(f"Policy {policy}: {len(accepted)}/7 rooms, {cost} charged views, "
              f"{len(tracks)} tracks, {count(tracks, 'rgb')} RGB-backed.")


def check_plans():
    table = rows("plans")
    require(len(table) == 4 * len(TASKS), "Expected both policies and both modes")
    for policy, mode, expected in (
        ("b", "nominal", (39, 0, 10)), ("b", "robust", (39, 39, 49)),
        ("d", "nominal", (51, 0, 13)), ("d", "robust", (50, 50, 63)),
    ):
        group = [x for x in table if (x["policy"], x["mode"]) == (policy, mode)]
        by_id = unique(group, "task", TASKS)
        interaction = [x for x in group if int(x["reference_n"]) > 0]
        result = (count(interaction, "issued"), count(interaction, "band_ok"),
                  count(group, "band_ok"))
        require(len(interaction) == 56 and result == expected, f"Plan totals: {policy}/{mode}")
        print(f"{policy}/{mode}: {result[0]} proposed, {result[1]}/56 interactions "
              f"pass the landing envelope, {result[2]}/70 total.")
        if (policy, mode) == ("d", "robust"):
            require(count(group, "optimistic_exact") == 70, "Optimistic set mismatch")
            require(count(interaction, "same_set") == 47, "Realized set mismatch")
            reference = by_id
    posture = unique(rows("postures"), "task", TASKS)
    summary = tuple(count(posture.values(), k) for k in ("try_one", "direct_found", "bays_found"))
    require(summary == (42, 0, 22), "Unexpected posture totals")
    print("Posture screen: 0/42 at dock, 22/42 using a separate unfolding location.")
    cpu = unique(rows("cpu"), "task", TASKS)
    for tid, row in cpu.items():
        plan, arm = reference[tid], posture[tid]
        require((row["views"], row["order"], row["projected"]) ==
                (plan["frames"], plan["local"], plan["issued"]), f"CPU route: {tid}")
        require((row["posture_checked"], row["candidate"]) ==
                (arm["try_one"], arm["bays_found"]), f"CPU posture: {tid}")
        require(row["physical_execution_authorized"] == "0", f"Execution flag: {tid}")
    return cpu


def check_execution():
    cases = rows("pose_cases")
    for version, expected in (("01", 17), ("02", 18)):
        subset = [x for x in cases if x["version"] == version]
        require(len(subset) == 18 and count(subset, "correct") == expected, "Pose case totals")
        require(all(int(x["correct"]) == int(x["accepted"] == x["desired"]) for x in subset),
                "Inconsistent pose case flag")
    for pose in rows("local_pose"):
        if pose["scan"] == "post_scan":
            print(f"Post-release {pose['method']}: {float(pose['error_mm']):.3f} mm, "
                  f"axis error {float(pose['axis_error_deg']):.3f} deg.")
    upstream = unique(rows("phase2"), "task", ("S01-T10", "S01-T08"))
    require(all(x["status"] == "success" and x["exit_code"] == "0" for x in upstream.values()),
            "Upstream stop results")
    t8 = upstream["S01-T08"]
    points = sum(int(t8[k]) for k in ("base_basket", "arm_environment", "other"))
    require(points == int(t8["nonpad_points"]) == 688, "Contact count")
    print(f"Upstream: two successful stops. T08 has {points} non-pad, non-support points.")
    trial_ids = {"bkexp_" + tag for tag in CASES}
    trials = unique(rows("basket_physics"), "run", trial_ids)
    detail = defaultdict(dict)
    for item in rows("physical_checks"):
        key, test = item["run"], item["check"]
        require(key in trials and test not in detail[key], "Unexpected trial check")
        detail[key][test] = int(item["passed"])
    for key, row in trials.items():
        flags = detail[key]
        require(len(flags) == int(row["n_total"]) == 38 and sum(flags.values()) == int(row["n_ok"]),
                f"Trial counts: {key}")
        failed = {k for k, ok in flags.items() if not ok}
        require(failed == set(filter(None, row["failed"].split("|"))), f"Failure detail: {key}")
        require((not failed) == (row["passed"] == "True"), f"Trial outcome: {key}")
    require([k for k, v in trials.items() if v["passed"] == "True"] == ["bkexp_s01t8i3"],
            "Unexpected trial outcomes")
    require(all(x["urdf_success"] == "False" for x in trials.values()), "URDF status mismatch")
    print("Custom dynamics: 1/5 full passes (relaxed torso), 0 URDF-compliant passes.")


def check_replay(folder, cpu):
    """Compare a fresh --body replay without treating an incomplete run as a full batch."""
    actual = read_rows(folder / "tasks.csv")
    if len(actual) == 1:
        ids = {actual[0]["task"]}
    elif len(actual) == 10:
        ids = {k for k in TASKS if k.startswith(actual[0]["task"][:3])}
    else:
        ids = TASKS
    require(ids <= TASKS and ids, "Unrecognized scope")
    results = unique(actual, "task", ids)
    summary = read_json(folder / "summary.json")
    require(summary["tasks"] == len(actual) and summary["physical_execution_authorized"] is False,
            "Replay scope or execution guard mismatch")
    for tid, row in results.items():
        if row != cpu[tid]:
            keys = sorted(k for k in cpu[tid] if row.get(k) != cpu[tid][k])
            raise ValueError(f"{tid} differs in {keys}. Use --body and the frozen d observations.")
        name = "tasks/" + tid + ".json"
        decision = read_json(folder / name)
        require(summary["files"][name] == digest(folder / name), f"Decision checksum: {tid}")
        require(decision["task"] == tid and decision["physical_execution_authorized"] is False
                and decision["decision"] == row["state"], f"Decision mismatch: {tid}")
    print(f"CPU replay matches {len(results)} reference task rows. No actuation authorized.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Read the original data-disk workspace")
    parser.add_argument("--replay", type=Path, help="Compare a fresh CPU --body output directory")
    parser.add_argument("--strict", action="store_true",
                        help="Also compare full decisions for the original CPU bundle, no --tracks")
    args = parser.parse_args()
    if args.strict and args.replay is None:
        parser.error("--strict requires --replay")
    verify_evidence(args.archive)
    check_manifest(args.archive)
    check_perception()
    cpu = check_plans()
    check_execution()
    if args.archive is not None:
        check_decisions(args.archive / "results/bcpt07/all/tasks", TASKS)
    if args.replay is not None:
        check_replay(args.replay, cpu)
        if args.strict:
            check_decisions(args.replay / "tasks", {x["task"] for x in read_rows(args.replay / "tasks.csv")})


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        sys.exit(f"Verification failed: {error}")
