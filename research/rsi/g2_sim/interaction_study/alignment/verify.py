"""Read-only standard-library checks of the fixed-base evidence. No model or simulator."""
import ast
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SPEC = "66d62dc25a5a11631c5cc44fe3d226299355a36950712aa38041b2d7f419f046"
STATIONS = "92ba8c5371c9a109434299fd9ad481839d57f9bf313ee1d103c9f11c8ab7afbc"


def read(path):
    return json.loads((ROOT / path).read_bytes())


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(path, *keys):
    records = rows(path)
    result = {tuple(r[k] for k in keys): r for r in records}
    assert len(result) == len(records), f"Duplicate key in {path}"
    return result


def protocol():
    assert digest("results/protocol/protocol.json") == SPEC
    spec = read("results/protocol/protocol.json")
    external = {"results/protocol/template.json", "results/data01/camera.json",
                "results/fit01/weights.json"}
    for path, expected in spec["hashes"].items():
        if path not in external:
            assert digest(path) == expected, path
    assert digest("results/stations/protocol.json") == STATIONS
    stations = read("results/stations/protocol.json")
    assert stations["script"] == digest("scripts/handoff_spec.py")
    assert stations["reference"] == digest("results/stations/reference.csv")
    assert stations["sha256"] == spec["policy_sha"]
    assert read("results/fit01/fit.json")["model"] == spec["hashes"]["results/fit01/weights.json"]
    assert len(spec["cases"]) == spec["n"] == 24
    assert len({(p["block"], p["stratum"]) for p in spec["cases"]}) == 24
    assert min(p["nearest_previous_cm"] for p in spec["cases"]) >= 0.2
    return spec


def history(spec):
    matrix = read("results/data01/matrix.json")
    poses, skills = matrix["ids"], matrix["skills"]
    assert len(set(poses)) == len(poses) == 36 and len(skills) == len(set(skills)) == 6
    assert set(poses).isdisjoint(p["id"] for p in spec["cases"])
    assert len(index("results/data01/calibration.csv", "demo")) == 97
    records = index("results/data01/outcomes.csv", "pose", "skill")
    assert len(records) == 252 and matrix["weight_sha"]["wb19c"] == spec["policy_sha"]
    for i, pose in enumerate(poses):
        for j, skill in enumerate(skills + ["wb19c_repeat"]):
            rec = records[pose, skill]
            assert rec["weight_sha256"] == matrix["weight_sha"][skill]
            main = matrix["success"][i][j] if j < 6 else matrix["C_repeat"][i]
            strict = matrix["strict"][i][j] if j < 6 else matrix["strict_C_repeat"][i]
            assert int(rec["complete"]) == main and int(rec["strict_and_complete"]) == strict
    cadence = index("results/history01/cadence.csv", "pose", "skill")
    assert len(cadence) == 72
    assert [sum(int(cadence[p, k]["complete"]) for p in poses)
            for k in ("wb22n", "wb22nr1")] == [28, 28]
    choices = index("results/fit01/heldout_choices.csv", "split", "pose")
    assert len(choices) == 72
    for item in rows("results/fit01/oof.csv"):
        picked = [records[p, choices[item["split"], p][item["method"]]] for p in poses]
        assert sum(int(x["complete"]) for x in picked) == int(item["success"])
        assert sum(int(x["strict_and_complete"]) for x in picked) == int(item["strict_and_complete"])
    studies = index("results/ablate01/choices.csv", "split", "method", "pose")
    for item in rows("results/ablate01/ablation.csv"):
        selected = [studies[item["split"], item["method"], p] for p in poses]
        assert sum(int(records[r["pose"], r["skill"]]["complete"]) for r in selected) == int(item["correct"])
    print("History: 36 x 6 experts + 36 C repeats + 72 cadence controls. OOF tables matched.")


def paired(spec, ledger):
    pairs = index("results/final/pairs.csv", "id")
    trials = index("results/final/physics.csv", "id", "condition")
    audit = index("results/analysis/contact_audit.csv", "pose", "condition")
    assert len(pairs) == 24 and len(trials) == len(audit) == 48
    assert {r["job"] for r in trials.values()} == {k for (k,), r in ledger.items() if r["group"] == "paired"}
    for case in spec["cases"]:
        uid = case["id"]
        p = pairs[uid,]
        assert (p["stratum"], int(p["block"])) == (case["stratum"], case["block"])
        estimate = [float(p[k]) for k in ("est_x_cm", "est_y_cm")]
        length = math.hypot(*estimate)
        shift = [a * min(1, 10 / max(length, 1e-6)) for a in estimate]
        assert math.dist(shift, [float(p["ask_x"]), float(p["ask_y"])]) < 1e-9
        assert math.isclose(float(p["cost"]), 0.10 + 0.01 * math.hypot(*shift))
        assert int(p["grpo_move"]) == (float(p["p_grpo"]) > 0.5 and length >= 1)
        for kind, field in [("direct", "baseline"), ("center", "recenter")]:
            r = trials[uid, kind]
            xy = case["start_cm"]
            if kind == "center":
                xy = [x - s + e for x, s, e in zip(xy, shift, case["error_cm"])]
            assert math.dist(xy, [float(r["x_cm"]), float(r["y_cm"])]) < 1e-9
            row = ledger[r["job"],]
            assert row["completed"] == p[field] == r["success"] == audit[uid, kind]["success"]
            assert row["strict_complete"] == r["strict"] and row["terminal"] == r["end_hold"]
            assert row["raw_sha"] == r["sha_result"] and row["summary_sha"] == r["sha_summary"]
            assert row["failure"] == r["failure"] == audit[uid, kind]["failure"]
    methods = index("results/final/methods.csv", "name")
    strata = index("results/final/strata.csv", "name", "stratum")
    assert len(methods) == 14 and len(strata) == 42
    for (name,), item in methods.items():
        selected, utilities = [], []
        n_moves = gain = loss = 0
        for (uid,), p in pairs.items():
            move = int(p[name + "_move"])
            assert move in (0, 1)
            r = trials[uid, ("direct", "center")[move]]
            assert r["success"] == p[name + "_success"]
            selected.append(r)
            utilities.append(int(r["success"]) - move * float(p["cost"]))
            n_moves += move
            gain += r["success"] > p["baseline"]
            loss += r["success"] < p["baseline"]
        assert [int(item[k]) for k in ("moves", "gain", "loss")] == [n_moves, gain, loss]
        assert math.isclose(mean(utilities), float(item["utility"]))
        n = gain + loss
        exact = min(1, 2 * sum(math.comb(n, i) for i in range(min(gain, loss) + 1)) / 2**n)
        assert math.isclose(float(item["p"]), exact)
        for key, column in [("success", "completed"), ("strict", "both"), ("end_hold", "final_hold")]:
            assert sum(int(r[key]) for r in selected) == int(item[column])
        for group in ("near", "middle", "far"):
            part = [r for r in selected if pairs[r["id"],]["stratum"] == group]
            assert len(part) == 8 and sum(int(r["success"]) for r in part) == int(strata[name, group]["hits"])
        if not name.startswith("po_") and name != "oracle":
            print(f"{name:10} {item['completed']}/24 complete, {item['both']}/24 strict, {n_moves} moves")
    assert trials["u10", "direct"]["success"] == "1" and trials["u10", "direct"]["strict"] == "0"
    assert [r["id"] for r in trials.values() if r["condition"] == "center" and r["success"] == "0"] == ["u24"]


def camera(spec):
    samples = index("results/photo_test/sensor_individual.csv", "id", "test", "method")
    summary = index("results/photo_test/sensitivity.csv", "test", "method")
    assert len(samples) == 288 and len(summary) == 12
    for (test, method), r in summary.items():
        errors = [float(samples[case["id"], test, method]["error_mm"]) for case in spec["cases"]]
        assert len(errors) == int(r["valid"]) == int(r["n"])
        assert sum(e <= 5 for e in errors) == int(r["within_5mm"])
        assert math.isclose(mean(errors), float(r["valid_mae_mm"]))
    images = index("reports/sensor_shift.csv", "job")
    assert len(images) == 4
    assert read("reports/photometric_design.json")["script"] == digest("scripts/photo_adapt.py")


def transfer(ledger):
    stations = index("results/stations/stations.csv", "label", "yaw")
    assert len(stations) == 6
    for r in stations.values():
        assert (r["complete_success"] == "True") == bool(int(ledger[r["job"],]["completed"]))
    gate = index("results/gate/gate.csv", "task")
    sweep = index("results/sweep/review.csv", "task")
    summary = read("results/sweep/summary.json")
    assert len(gate) == 70 and len(sweep) == 22 and digest("scripts/sweep.py") == summary["code"]
    assert all(r["physical_execution_authorized"] == "0" for r in gate.values())
    for key, total in summary["counts"].items():
        assert total == sum(int(r[key]) for r in sweep.values())
    admitted = {key for (key,), r in sweep.items() if r["review"] == "1"}
    assert admitted == {key for (key,), r in gate.items() if r["status"] == "review_nominal_in_simulation"}
    assert admitted == {"S01-T08", "S03-T06", "S04-T07", "S05-T03"}
    cfg = read("results/transfer/config.json")
    assert cfg["input"] == digest("results/gate/gate.csv") and cfg["code"] == digest("scripts/transfer.py")
    rooms = index("reports/rooms.csv", "task", "condition")
    assert len(rooms) == 8
    for task in admitted:
        live, replay = rooms[task, "live"], rooms[task, "open"]
        assert live["scene"] == replay["scene"] and live["plan_sha"] == replay["plan_sha"]
        assert live["calls"] == "160" and live["passed"] == "0"
        assert replay["calls"] == "0" and replay["passed"] == replay["strict"] == "1"
        assert float(replay["target_delta"]) == 0
        if task != "S01-T08":
            assert live["code"] == cfg["frozen_controller"] and replay["code"] == cfg["open_controller"]
    diagnostics = index("reports/room_s01.csv", "experiment")
    assert len(diagnostics) == 3
    for (job,), r in diagnostics.items():
        assert ledger[job,]["completed"] == r["passed"] == "0"
        assert ledger[job,]["code"] == r["controller"]
    shared = rooms["S01-T08", "live"]
    assert shared["job"] == "scene0803" and shared["source_sha"] == ledger["scene0803",]["raw_sha"]
    jobs = {r["job"] for r in rooms.values()}
    assert {key for (key,) in ledger} & jobs == {"scene0803"}
    assert len({r["raw_sha"] for r in ledger.values()} | {r["source_sha"] for r in rooms.values()}) == 65
    print("65 distinct local simulation records. Four room pairs: ACT 0/4, replay 4/4.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    for path in ROOT.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    spec = protocol()
    ledger = index("reports/episode_ledger.csv", "job")
    assert Counter(r["group"] for r in ledger.values()) == dict(reference=1, paired=48, station=6, room=3)
    assert all(r["policy"] == spec["policy_sha"] for r in ledger.values())
    history(spec)
    paired(spec, ledger)
    camera(spec)
    transfer(ledger)


if __name__ == "__main__":
    main()
