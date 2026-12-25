"""Check source identity, case matching, exclusions, verdicts and paired contrasts offline."""
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import runpy
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parent
ORDER = ("prior", "base", "once", "servo", "bound", "guard", "once2", "servo2")


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read(name):
    return json.loads((ROOT / name).read_bytes())


def digest(name):
    return sha256((ROOT / name).read_bytes()).hexdigest()


def design():
    study = read("protocol/study.json")
    span = read("protocol/span_study.json")
    repeat = read("protocol/repeat_study.json")
    layout = read("protocol/layouts.json")
    assert layout["simulation_only"] and layout["cadence"] == 10
    assert study["layout"] == digest("protocol/layouts.json")
    assert span["supplements"] == repeat["parent"] == digest("protocol/study.json")
    assert layout["queue"] == repeat["upstream"] == digest("scripts/wrist_queue.py")
    assert layout["scoring"] == repeat["scoring"] == digest("../vision/scripts/score_pinned.py")
    assert layout["episode"] == digest("scripts/wrist_episode.py")
    assert repeat["queue"] == digest("scripts/repeat_lane.py")
    assert span["parameters"] == digest("assets/spacing.json")
    assert span["source_scan"] == digest("records/source_spacing.csv")
    widths = rows("records/source_spacing.csv")
    assert len({r["demo"] for r in widths}) == len(widths) == 22
    mid = median(float(r["balanced_mm"]) for r in widths)
    assert mid == read("assets/spacing.json")["median_mm"] and round(mid) == 395
    cases = {}
    for fname, ref in [("cases", study["cases"]), ("span_cases", span["additional_cases"]),
                       ("repeat_cases", repeat["cases"])]:
        path = "protocol/" + fname + ".csv"
        assert digest(path) == ref
        for r in rows(path):
            m, sign, task = r["variant"], r["sign"], r["task"]
            assert (m, sign, task) not in cases and m in ORDER
            assert list(map(int, (r["x_mm"], r["y_mm"]))) == layout["offsets_mm"][sign][task]
            assert layout["plan"][sign][task] == r["plan"]
            spec = m + "_" + sign
            frozen = read(f"protocol/sets/{m}.json")
            assert study["layout"] == frozen["layout"]
            assert r["config"] == frozen["protocols"][spec] == digest(f"protocol/{spec}.json")
            current = read(f"protocol/{spec}.json")
            assert current["runner"] == layout["runner"]
            if "parent" in r:
                parent = read(f"protocol/{r['parent']}_{sign}.json")
                assert current == dict(parent, name=spec)
            cases[m, sign, task] = r
    assert len(cases) == 64
    return cases


def diagnostics():
    observations = rows("records/ablation_frames.csv")
    assert len({(r["job"], r["k"]) for r in observations}) == len(observations) == 109
    for r in rows("records/ablation_summary.csv"):
        sensor = r["sensor"]
        groups = rows("records/ablation_cases.csv")
        errors = []
        for g in groups:
            if g["sensor"] != sensor:
                continue
            samples = [abs(float(x[sensor])) for x in observations
                       if (x["task"], x["direction"]) == (g["task"], g["direction"])]
            assert len(samples) == int(g["n"]) and math.isclose(mean(samples), float(g["mae_mm"]))
            errors.append(mean(samples))
        assert len(errors) == 8 and math.isclose(mean(errors), float(r["mean_of_pose_mae_mm"]))
    sensitivity = rows("records/hand_alignment.csv")
    for d in rows("records/hand_sensitivity.csv"):
        selected = [r for r in sensitivity if all(r[k] == d[k] for k in ("du_left_px", "du_right_px"))]
        assert len(selected) == int(d["poses"]) == 8
        for status in ("warn", "pass", "indeterminate"):
            assert sum(r["response"] == status for r in selected) == int(d[status])
    monitor = rows("records/monitor_check.csv")
    assert len(monitor) == 24 and len({r["job"] for r in monitor}) == 8
    for r in monitor:
        assert r["status"] == ("pass" if float(r["test_px"]) == 0 else "warn")


def check_primary(by_key, plan):
    """Cross-check the independent 32-run server tables against recomputed outcomes."""
    paired = rows("records/primary_paired.csv")
    assert len(paired) == 8
    for row in paired:
        for method in ORDER[:4]:
            rec = by_key[method, row["direction"], row["task"]]
            assert (rec["scene"], rec["plan"]) == (row["scene"], row["plan"])
            for field in ("job", "passed", "strict", "terminal"):
                assert rec[field] == row[f"{method}_{field}"]
    for g in rows("records/primary_methods.csv"):
        subset = []
        for (method, sign, task), rec in by_key.items():
            if method != g["method"]:
                continue
            side = "left" if int(plan[method, sign, task]["y_mm"]) > 0 else "right"
            if g["layout"] in ("all", sign, side):
                subset.append(rec)
        assert len(subset) == int(g["n"])
        for field in ("passed", "strict", "terminal", "calls", "truncated", "nonhand"):
            assert sum(int(x[field]) for x in subset) == int(g[field])
        err = mean(abs(float(x["bilateral_y_mm"])) for x in subset)
        assert math.isclose(err, float(g["first_bilateral_y_mae"]))
    for row in rows("records/primary_contrasts.csv"):
        field = row["metric"]
        factor = 1
        if field == "affected_left_outer":
            field, factor = "left_outer", -1
        delta = [factor * (int(by_key[row["after"], s, t][field]) - int(x[field]))
                 for (m, s, t), x in by_key.items() if m == row["before"]]
        assert len(delta) == 8
        for name, sign in (("better", 1), ("worse", -1), ("matched", 0)):
            assert delta.count(sign) == int(row[name])


def summarize():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    runpy.run_path(str(ROOT / "stage.py"))["assemble"]()
    diagnostics()
    plan = design()
    older = {r["job"]: r for r in rows("../vision/records/all_trials.csv")}
    history = rows("protocol/history.csv")
    assert len(history) == 16
    for src in history:
        prev = older[src["job"]]
        assert all(src[k] == prev[k] for k in ("task", "plan", "scene", "passed", "strict", "terminal"))
        assert prev["result_sha"] == src["result"]
    previous = {r["result_sha"] for r in older.values()}
    by_key = {}
    trials = rows("records/trials.csv")
    assert len({r["job"] for r in trials}) == len(trials)
    assert len({r["result_sha"] for r in trials} - previous) == len(trials)
    for r in trials:
        m, sign, task = r["method"], r["sign"], r["task"]
        key = m, sign, task
        assert key not in by_key and key in plan
        assert r["job"].rsplit("_", 1)[0] == f"{m}_{sign}_{task.replace('-', '').lower()}"
        assert all(r[k] == plan[key][k] for k in ("config", "plan"))
        passed = int(r["stable"]) and not int(r["truncated"]) and not int(r["extra"])
        assert int(r["passed"]) == passed and int(r["strict"]) == (passed and int(r["four_hold"]))
        assert not passed or (int(r["kinematic"]) and int(r["calls"]) == 160 and not int(r["nonhand"]))
        if r["event_link"]:
            assert float(r["contact_mm"]) > 2.5 and not passed and int(r["truncated"])
        if r["verified_frames"]:
            assert r["verified_frames"] == r["calls"] and r["moved_after_contact"] == "0"
        if m in ("bound", "guard"):
            assert float(r["span_max_mm"]) <= 6.001 and float(r["span_max_rate"]) <= .4001
        if r["cpu_max_rad"]:
            assert math.isfinite(float(r["cpu_max_rad"])) and int(r["gate_changes"]) >= 0
        by_key[key] = r
    for ex in rows("records/exclusions.csv"):
        assert ex["partial"] == "0" and ex["job"] not in {r["job"] for r in trials}
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["method", "planned", "scored", "passed", "strict", "terminal", "surface",
                     "left_outer", "calls", "cpu_trials", "cpu_calls", "bilateral_n", "bilateral_y_mae_mm"])
    for m in ORDER:
        group = [r for r in trials if r["method"] == m]
        checked = [r for r in group if r["cpu_max_rad"]]
        err = [abs(float(r["bilateral_y_mm"])) for r in group if r["bilateral_y_mm"]]
        writer.writerow([m, sum(k[0] == m for k in plan), len(group),
                         *(sum(int(r[k]) for r in group) for k in ("passed", "strict", "terminal")),
                         sum(bool(r["event_link"]) for r in group),
                         *(sum(int(r[k]) for r in group) for k in ("left_outer", "calls")),
                         len(checked), sum(int(r["calls"]) for r in checked),
                         len(err), round(mean(err), 4) if err else ""])
    for sign, task in {(k[1], k[2]) for k in plan}:
        paired = [r for (m, s, t), r in by_key.items() if (s, t) == (sign, task)]
        assert len({(r["scene"], r["plan"]) for r in paired}) == 1
    coverage = rows("records/coverage.csv")
    assert len(coverage) == len(plan) == len({(r["method"], r["sign"], r["task"]) for r in coverage})
    for r in coverage:
        key = r["method"], r["sign"], r["task"]
        assert all(r[field] == plan[key][field] for field in ("x_mm", "y_mm"))
        rec = by_key.get(key, {})
        assert r["status"] == ("scored" if rec else "not_run")
        assert all(r[k] == rec.get(k, "") for k in ("job", "strict"))
    assert [sum(r["study"] == name and r["status"] == "scored" for r in coverage)
            for name in ("primary", "span", "repeat")] == [32, 11, 0]
    check_primary(by_key, plan)
    return out.getvalue(), by_key


def main():
    summary, scores = summarize()
    if sys.argv[1:] == ["--csv"]:
        sys.stdout.write(summary)
        return
    assert not sys.argv[1:]
    assert summary == (ROOT / "records/methods.csv").read_text(encoding="utf8")
    print(summary, end="")
    for a, b in [("base", "servo"), ("base", "once"), ("once", "servo"), ("base", "bound"),
                 ("servo", "guard"), ("bound", "guard"), ("once2", "servo2")]:
        diff = [int(scores[b, s, t]["strict"]) - int(r["strict"])
                for (m, s, t), r in scores.items() if m == a and (b, s, t) in scores]
        if diff:
            print(f"{a} -> {b}: {len(diff)} pairs, +{diff.count(1)}/-{diff.count(-1)} strict")


if __name__ == "__main__":
    main()
