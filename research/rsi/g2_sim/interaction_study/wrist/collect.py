"""Export only scalar evidence from an owned, finished wrist workspace to stdout.

From the study archive, run 'python3 -B -S collect.py /path/to/wrist-20261225'.
The simulator, policy server and GPU libraries are never imported.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

if not __debug__:
    raise RuntimeError("Assertions are required")


def owned(p):
    for item in (p, *p.parents):
        assert not item.is_symlink() and item.lstat().st_uid == os.getuid(), item
    return p


def load(path):
    return json.loads(owned(path).read_bytes())


def digest(path):
    return hashlib.sha256(owned(path).read_bytes()).hexdigest()


def extract(job, score):
    audit = load(job / "audit.json")
    s = load(job / "summary.json")
    ep = s["episode"]
    f = job / "trials" / s["trial"]
    assert not f.is_absolute() and ".." not in f.parts and f.is_relative_to(job / "trials")
    for name in ("result.json", "samples.json", "nonhand_contacts.json"):
        owned(f / name)
    d = load(f / "result.json")
    method, sign = s["vision_mode"].split("_")
    assert ep["pose_group"] == audit["task"] == d["room_condition"]["task"]
    assert s["job"] == job.name and s["sim_rc"] == 0 and audit["verified"]
    assert audit["mode"] == s["vision_mode"] and audit["spec"] == s["vision_config_sha"]
    assert ep["plan_sha256"] == digest(job / "init/basket_woven.json")
    assert d["robot_fixed_to_world"] and not d["object_attachment"]
    assert d["policy_evaluation"]["execute_steps"] == 10 and d["policy_evaluation"]["chunk"] == 50
    assert d["max_contact_point_surface_error_m"] == .0025
    assert d["source_sha256"] == s["runner"] and digest(f / "result.json") == audit["code"]
    assert digest(Path("scripts/score_pinned.py")) == s["scorer"]
    recomputed = score(f, ep, s["sha256"])
    assert all(s[key] == val for key, val in recomputed.items())
    assert audit["passed"] == (s["complete_success"] and not d["room_extra"])
    assert audit["strict"] == (audit["passed"] and s["strict_3s_hold"])
    tracefile = job / "vision_trace.jsonl"
    trace = [json.loads(line) for line in owned(tracefile).read_bytes().splitlines()]
    assert len(trace) == s["policy_calls"]
    reg = [t.get("registration") or {} for t in trace]
    wrist = [r["wrist"] for r in reg if "wrist" in r]
    span = [r["span"] for r in reg if "span" in r]
    frozen, prev = False, 0.
    for w in wrist:
        assert not frozen or w["frozen"]
        frozen = w["frozen"]
        assert not frozen or (not w["used"] and w["adjustment_mm"] == prev)
        assert abs(w["adjustment_mm"] - prev) <= 2.4001
        prev = w["adjustment_mm"]
    assert all(v["goal_mm"] == 395. and v["max_extra_mm"] <= 6.001
               and v["rate_max_mm"] <= .4001 for v in span)
    events = d.get("surface_error_events") or []
    row = dict(job=job.name, task=audit["task"], sign=sign, method=method,
               passed=int(audit["passed"]), strict=int(audit["strict"]),
               terminal=int(s["harness_success"]), four_hold=int(s["strict_3s_hold"]),
               kinematic=int(s["kinematic_3s_hold"]), stable=int(s["stable_no_floor_drop"]),
               truncated=int(s["truncated"]), nonhand=int(s["nonhand_collision"]),
               extra=d["room_extra"], failure=s["failure"] or "", calls=s["policy_calls"],
               peak_mm=round(1000*s["max_lift_m"], 6),
               contact_mm=round(1000*d["max_contact_surface_error_m"], 6),
               event_link=events[0]["link"] if events else "",
               left_outer=int(any(e["link"].startswith("gripper_l_outer_") for e in events)),
               event_s=events[0]["t"] if events else "",
               wrist_queries=sum(w["observation"] is not None for w in wrist),
               trim_mm=round(prev, 6), span_calls=sum(v["max_extra_mm"] > .00001 for v in span),
               span_max_mm=max((v["max_extra_mm"] for v in span), default=""),
               span_max_rate=max((v["rate_max_mm"] for v in span), default=""),
               verified_frames="", bilateral_y_mm="", moved_after_contact="", cpu_max_rad="",
               gate_changes="", plan=ep["plan_sha256"], scene=d["room_condition"]["stage"],
               config=audit["spec"], result_sha=audit["code"], score_sha=digest(job / "summary.json"),
               trace_sha=digest(tracefile))
    rfile = Path("records") / (job.name + ".json")
    if rfile.exists():
        r = load(rfile)
        assert r["camera_log_sha"] == row["trace_sha"] and r["score_sha"] == row["score_sha"]
        assert r["result_sha"] == row["result_sha"] and r["frames_verified"] == row["calls"]
        row.update(verified_frames=r["frames_verified"],
                   bilateral_y_mm=r["first_bilateral_midpoint_dy_mm"],
                   moved_after_contact=r["moved_after_contact"])
    cpu = Path("eval/cpu") / (job.name + ".json")
    if cpu.exists():
        c = load(cpu)
        assert c.get("score_sha", c.get("source")) == row["score_sha"] and c["calls"] == row["calls"]
        row.update(cpu_max_rad=c["max_rad"], gate_changes=len(c["differing_gate_calls"]))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--exclusions", action="store_true")
    p.add_argument("--allow-running", action="store_true", help="Skip unfinished attempts for an interim check")
    args = p.parse_args()
    assert not args.root.is_symlink() and args.root.stat().st_uid == os.getuid()
    os.chdir(args.root)
    source = Path("scripts/score_pinned.py")
    assert digest(source) == "8f4cbec221cc433dfda836df2194d159a182847c574b64039a4b9b47c1d9eeb9"
    # Only the fixed, independently published standard-library scorer. No project imports.
    ns = {}
    exec(compile(source.read_bytes(), str(source), "exec"), ns)
    writer = None
    for job in sorted(owned(Path("runs")).iterdir()):
        assert re.fullmatch(r"[a-z0-9_]+", job.name)
        owned(job)
        if (job / "audit.json").exists():
            if args.exclusions:
                continue
            row = extract(job, ns["score"])
        elif (job / "infrastructure.json").exists():
            if not args.exclusions:
                continue
            info = load(job / "infrastructure.json")
            assert not info["partial"] and not (job / "summary.json").exists()
            row = dict(job=job.name, rc=info["rc"], partial=int(info["partial"]),
                       evidence=digest(job / "infrastructure.json"))
        else:
            if args.allow_running:
                print("In progress:", job.name, file=sys.stderr)
                continue
            raise RuntimeError("Unresolved attempt: " + job.name)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
