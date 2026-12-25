"""Offline checks for the Genie02 task-planning and fixed-base studies."""
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def rows(file):
    with (ROOT / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_join():
    planner = {r["task"]: r for r in rows("../task_planning/records/cpu.csv")}
    gate = {r["task"]: r for r in rows("alignment/results/gate/gate.csv")}
    assert planner.keys() == gate.keys() and len(gate) == 70
    for k, row in gate.items():
        assert planner[k]["state"] == row["decision"]
        assert row["physical_execution_authorized"] == planner[k]["physical_execution_authorized"] == "0"
    admitted = {k for k, r in gate.items() if r["status"] == "review_nominal_in_simulation"}
    rooms = rows("alignment/reports/rooms.csv")
    scenes = {r["task"]: r["scene"] for r in rooms}
    assert len(scenes) == 4 and scenes.keys() == admitted
    assert all(r["object_local"] == gate[r["task"]]["track"] for r in rooms)

    ledger = rows("alignment/reports/episode_ledger.csv")
    early = {r["job"]: r["raw_sha"] for r in ledger}
    for r in rooms:
        assert early.setdefault(r["job"], r["source_sha"]) == r["source_sha"]
    assert len(early) == 65
    vision = rows("vision/records/all_trials.csv")
    wrist = rows("wrist/records/trials.csv")
    assert len(vision) == 105
    assert all(r["scene"] == scenes[r["task"]] for r in vision + wrist)
    hashes = list(early.values()) + [r["result_sha"] for r in vision + wrist]
    assert len(hashes) == len(set(hashes))
    transfer = json.loads((ROOT / "alignment/results/transfer/config.json").read_bytes())
    layout = json.loads((ROOT / "wrist/protocol/layouts.json").read_bytes())
    assert layout["runner"] == transfer["frozen_controller"] and layout["base"] == transfer["policy"]
    print(f"Matched {len(planner)} tasks and {len(scenes)} room stages. Distinct local rollouts "
          f"by study: {len(early)}, {len(vision)}, {len(wrist)}. Shared placements are not independent.")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    for folder, args in (("../task_planning", ["verify.py"]),
                         ("../task_planning", ["execution/reproduce.py", "verify"]),
                         ("alignment", ["verify.py"]), ("vision", ["verify.py"]),
                         ("vision", ["stage.py"]), ("wrist", ["verify.py"])):
        print(f"Checking {folder} / {' '.join(args)}", flush=True)
        subprocess.run([sys.executable, "-B", "-S", *args], cwd=ROOT / folder, check=True)
    check_join()


if __name__ == "__main__":
    main()
