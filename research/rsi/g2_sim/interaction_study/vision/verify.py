"""Audit archived ACT results using only the standard library, without physics or models."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import fmean


ROOT = Path(__file__).resolve().parent
ROOMS = {"S01-T08", "S03-T06", "S04-T07", "S05-T03"}
CHECKPOINT = "642a32b9a33655580570c0e4d7c3b0cb92452db32b8aab6c29eb28f712a12e04"
RUNNER = "e01f93d0c7412e6f9ad7b86b57741ab5e717182131450956126f5961562c863a"
DESIGNS = {
    "spatial/tests/design.json": "spatial/scripts/run_reach.py",
    "adjust/tests/flex_batched.json": "adjust/scripts/flex_batched_queue.py",
    "adjust/tests/track_batched.json": "adjust/scripts/track_batched_queue.py",
    "adjust/tests/mirror.json": "adjust/scripts/mirror_queue.py",
}


def records(name):
    with (ROOT / "records" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def protocols(modes):
    services = runpy.run_path(str(ROOT / "services.py"))["generated"]()
    used, external, offsets = {}, set(), {}
    for config, queue in DESIGNS.items():
        plan = json.loads((ROOT / config).read_bytes())
        assert plan["simulation_only"] and digest(queue) == plan["queue"], queue
        for mode, task in plan["modes"].items():
            assert digest(f"protocol/{mode}.json") == task["hash"], mode
            assert set(task["offsets_mm"]) == ROOMS
            offsets[mode] = task["offsets_mm"]

    assert {p.stem for p in (ROOT / "protocol").glob("*.json")} == set(modes)
    for mode in modes:
        config = json.loads((ROOT / "protocol" / f"{mode}.json").read_bytes())
        assert config["name"] == mode and config["checkpoint"] == CHECKPOINT, mode
        assert config["server"] in config["files"] and config["runner"] == RUNNER
        if mode not in offsets:
            dy = config["params"].get("dy_m", dict.fromkeys(ROOMS, 0))
            offsets[mode] = {task: [0, 1000 * v] for task, v in dy.items()}
        for path, expected in config["files"].items():
            assert re.fullmatch(r"[a-f0-9]{64}", expected)
            assert used.setdefault(path, expected) == expected, path
            if path in services:
                assert sha256(services[path]).hexdigest() == expected
            elif path in ("env/upstream.py", "spatial/policies/arms.json",
                          "spatial/policies/grid.npz") or path.endswith(".pt"):
                external.add(path)
            else:
                assert digest(path) == expected, path
    print(f"{len(modes)} protocols, {len(used)-len(external)} pinned code/config files "
          f"including {len(services)} regenerated services, {len(external)} external files omitted.")
    return offsets


def audit_trials(trials, offsets):
    assert len(trials) == 105
    assert Counter(r["study"] for r in trials) == {
        "main": 65, "spatial": 16, "adaptive": 8, "tracking": 8, "reverse": 8
    }
    for field in ("job", "score_sha", "result_sha"):
        assert len({r[field] for r in trials}) == len(trials), field
    scenes, plans, paired = {}, {}, {}
    for row in trials:
        mode, task = row["mode"], row["task"]
        assert task in ROOMS and re.fullmatch(r"[a-z0-9_]+", row["job"])
        for field in ("scene", "plan", "score_sha", "result_sha"):
            assert re.fullmatch(r"[a-f0-9]{64}", row[field])
        assert scenes.setdefault(task, row["scene"]) == row["scene"]
        key = task, row["layout"]
        assert plans.setdefault(key, row["plan"]) == row["plan"], key
        assert (mode, task) not in paired
        paired[mode, task] = row
        assert [float(row[f"asked_{c}_mm"]) for c in "xy"] == offsets[mode][task]
        if row["error_mm"]:
            xy = lambda key: [float(row[f"{key}_{axis}_mm"]) for axis in "xy"]
            for field, name in (("error_mm", "estimate"), ("residual_mm", "offset")):
                assert math.isclose(math.dist(xy("measured"), xy(name)), float(row[field]),
                                    abs_tol=1e-6), row["job"]
        assert int(row["calls"]) == math.ceil(int(row["steps"]) / 10)
        if mode != "raw":
            assert row["frames_verified"] == row["calls"]
        assert row["extra_points"] == row["nonhand"] == "0"
        assert row["passed"] == row["complete"]
        assert int(row["strict"]) <= int(row["passed"]) <= 1 - int(row["truncated"])
        assert int(row["terminal"]) == int(not row["failure"])
    assert len(set(scenes.values())) == 4 and len(set(plans.values())) == 16
    assert Counter(r["failure"] for r in trials if r["passed"] == "0") == {
        "LIFT_HOLD_CRITERIA_NOT_MET": 41,
        "CONTACT_POINT_OFF_VISIBLE_SURFACE": 13, "JOINT_TRACKING_ERROR": 3
    }
    assert sum(r["passed"] == "1" and r["strict"] == "0" for r in trials) == 5
    assert sum(int(r["steps"]) for r in trials) == 152352
    assert sum(int(r["calls"]) for r in trials) == 15243
    return paired


def audit_tables(paired, summary, verbose):
    groups = defaultdict(list)
    for (mode, task), row in paired.items():
        groups[mode].append(row)
    assert len(summary) == len(groups) == 27
    assert {r["mode"] for r in summary} == set(groups)
    for r in summary:
        rows = groups[r["mode"]]
        expected = {"S03-T06"} if r["mode"] == "filter_first" else ROOMS
        assert len(rows) == int(r["trials"]) and {x["task"] for x in rows} == expected
        assert all(x["label"] == r["label"] and x["layout"] == r["layout"] for x in rows)
        for field in ("passed", "strict", "terminal", "calls", "truncated", "nonhand", "extra_points"):
            assert sum(int(x[field]) for x in rows) == int(r[field]), (r["mode"], field)
        peak = 100 * fmean(float(x["peak_m"]) for x in rows)
        assert abs(peak - float(r["mean_peak_cm"])) < 0.000051
        if verbose:
            print(f"{r['mode']:22} passed {r['passed']}/{len(rows)}  "
                  f"strict {r['strict']}/{len(rows)}  terminal {r['terminal']}/{len(rows)}")

    contacts, controls = records("contacts"), records("controls")
    assert len(contacts) == 65 and len(controls) == 21
    assert {r["job"] for r in contacts} == {r["job"] for r in paired.values() if r["study"] == "main"}
    for r in contacts:
        ref = paired[r["mode"], r["task"]]
        assert r["job"] == ref["job"] and r["n"] == ref["calls"] and r["peak_m"] == ref["peak_m"]
    for r in controls:
        base, control = paired[r["parent"], r["task"]], paired[r["mode"], r["task"]]
        assert base["passed"] == r["base_ok"] and control["passed"] == r["control_ok"]
        assert int(control["passed"]) - int(base["passed"]) == int(r["change"])

    exclusions = records("exclusions")
    assert Counter(r["category"] for r in exclusions) == {
        "training_render": 2, "before_control": 43, "first_request": 1, "render_clock": 1
    }
    assert all(r["counted_in_105"] == "0" for r in exclusions)
    assert {r["attempt"] for r in exclusions}.isdisjoint(r["job"] for r in paired.values())


def audit_segmentation():
    data = records("seg_validation_all")
    for condition in ("clean", "shift", "blank"):
        rows = [r for r in data if r["input"] == condition]
        summary, = [r for r in rows if r["trajectory"] == r["camera"] == "all"]
        clips = [r for r in rows if r["trajectory"] != "all"]
        cameras = [r for r in rows if r["camera"] != "all"]
        assert len(clips) == len(cameras) == 3
        assert sum(int(r["frames"]) for r in clips) == int(summary["frames"]) == 678
        for group in (clips, cameras):
            for field in ("pixels", "correct_pixels"):
                assert sum(int(r[field]) for r in group) == int(summary[field])


def audit_cache(folder, trials):
    """Optionally compare the lightweight, per-episode evaluator outputs."""
    for trial in trials:
        path = folder / (trial["job"] + ".json")
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {path.name}")
        record = json.loads(path.read_bytes())
        assert set(record) == set(list(trial)[3:list(trial).index("video")]), path.name
        for k, value in record.items():
            assert trial[k] == ("" if value is None else str(value)), (path.name, k)
    print(f"Matched all fields in {len(trials)} cached per-trial evaluations.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O: assertions must be enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="print all method totals")
    parser.add_argument("--eval-dir", type=Path, help="optional private eval/ directory")
    args = parser.parse_args()
    for path in ROOT.rglob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    trials, summary = records("all_trials"), records("by_method")
    offsets = protocols({r["mode"] for r in trials})
    paired = audit_trials(trials, offsets)
    audit_tables(paired, summary, args.verbose)
    audit_segmentation()
    if args.eval_dir:
        audit_cache(args.eval_dir, trials)
    for group in ("main", "spatial", "adaptive", "tracking", "reverse"):
        subset = [r for r in trials if r["study"] == group]
        scores = [sum(int(r[k]) for r in subset) for k in ("passed", "strict", "terminal")]
        print(f"{group:10} n={len(subset)} passed={scores[0]} strict={scores[1]} terminal={scores[2]}")
    print("105 scored trials, 47 exclusions, 15,243 calls. No models loaded or rollouts started.")


if __name__ == "__main__":
    main()
