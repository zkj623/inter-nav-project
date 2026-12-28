"""Verify the basket release and print rates without starting Isaac Sim."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE.parents[1] / "basket_test" / "tasks.csv"
POLICIES = {"interaction_required": "r02", "no_interaction_optimal": "nav10"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_task = {r["task"]: r for r in rows}
    if len(by_task) != len(rows) or len(rows) != 100:
        raise ValueError(f"{path}: expected 100 distinct tasks")
    return by_task


def verify_evidence(root, task, row):
    if row["policy"] == "nav10":
        run = read(root / "general/r02_nav10/scores" / (task + ".json"))
        if run["reuse"] or run["policy"] != "nav10" or run["mode"] != "navigate":
            raise ValueError(f"{task}: unexpected navigation source")
        evidence = root / "results" / ("bkexp_" + run["tag"]) / "navigation-audit.json"
    else:
        run = read(root / "general/run-r02" / (task + ".json"))
        if run["version"] != sha(root / "general/r02/SHA256SUMS"):
            raise ValueError(f"{task}: wrong interaction version")
        vision = root / "agents/vision"
        if run["status"] == "no_plan":
            evidence = vision / "multi/r02" / task / "decision.json"
            if (evidence.parent / "summary.json").exists():
                raise ValueError(f"{task}: conflicting plan")
        else:
            evidence = vision / "runs" / ("bkgrade_" + run["tag"]) / "summary.json"
    if (run["task"], run["status"]) != (task, row["status"]):
        raise ValueError(f"{task}: inconsistent run")
    if sha(evidence) != row["evidence_sha256"]:
        raise ValueError(f"{task}: wrong evidence digest")
    if row["status"] != "no_plan":
        audit = read(evidence)
        if audit["passed"] != (row["status"] == "pass"):
            raise ValueError(f"{task}: inconsistent audit")


def verify(workspace=None):
    sources = read(HERE / "sources.json")
    for name, entry in sources.items():
        if sha(HERE / name) != entry["sha256"]:
            raise ValueError(f"Changed source: {name}")
        if workspace and sha(workspace / entry["runtime"]) != entry["sha256"]:
            raise ValueError(f"Runtime differs: {name}")

    tasks, rows = records(TASKS), records(HERE / "basket_v1_test_results.csv")
    if rows.keys() != tasks.keys():
        raise ValueError("Task IDs differ from the original benchmark")
    groups = defaultdict(Counter)
    for task, row in rows.items():
        reference = tasks[task]
        for field in ("class", "min_relocations"):
            if row[field] != reference[field]:
                raise ValueError(f"{task}: incorrect {field}")
        if POLICIES[row["class"]] != row["policy"]:
            raise ValueError(f"{task}: wrong policy")
        if row["status"] not in ("pass", "fail", "no_plan"):
            raise ValueError(f"{task}: missing score")
        if not re.fullmatch("[0-9a-f]{64}", row["evidence_sha256"]):
            raise ValueError(f"{task}: missing evidence digest")
        if workspace:
            verify_evidence(workspace, task, row)
        for key in (row["class"], "min_moves=" + row["min_relocations"],
                    "length=" + row["length_band"], "total"):
            groups[key][row["status"]] += 1
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, help="also check original server files")
    for key, count in sorted(verify(parser.parse_args().workspace).items()):
        n = sum(count.values())
        ok = count["pass"]
        print(f"{key:24} {ok:2}/{n:<3}  {ok/n:6.2%}   no_plan={count['no_plan']}")
