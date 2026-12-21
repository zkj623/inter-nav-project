"""Extract only completed, named protocols. Never write into experiment directories."""
import csv
import json
import os
from pathlib import Path

BASE = Path(os.environ.get("G2_RESULTS", "/data20t/embodied/zkj"))
O = BASE / "inter-nav-results/g2-policy-overnight-20261124"
X = O.parent / "g2-act-threecam-20261124/woven_xy90_20261217_v1/xyact_20261217_2230"
T = BASE / "x_pi05"
OUT = Path(__file__).resolve().parent / "records"


def report_woven():
    groups = {k: [k] for k in ["solo", "joint", "j180", "rect90", "order90", "s90", "slot64",
                               "wb19a", "wb19b", "wb19c", "wb19d", "wb19e",
                               "wb20f", "wb20g", "wb20h", "wb20i", "wb20j", "wb21k"]}
    groups.update(wb19c_repeat=["wb21c0", "wb21c1"], wb20i_repeat=["wb21i0", "wb21i1"])
    fields = ["id", "asset", "regime", "origin", "xy_yaw", "plan_sha256", "sha256",
              "stable_no_floor_drop", "complete_success", "truncated", "strict_3s_hold",
              "max_lift_m", "policy_calls", "failure", "nonhand_collision", "trial"]
    table, counts = [], {}
    for group, runs in groups.items():
        rows = []
        for name in runs:
            path = X / "evaluation" / name / "attempts.jsonl"
            for line in path.read_text().splitlines():
                item = json.loads(line)
                if item.get("infrastructure_error") or "complete_success" not in item:
                    raise ValueError((name, item["id"]))
                rows.append(dict(group=group, run=name, **{k: item.get(k) for k in fields}))
        if len(set(r["id"] for r in rows)) != len(rows) or len(set(r["sha256"] for r in rows)) != 1:
            raise ValueError(group)
        counts[group] = {}
        for asset in sorted(set(r["asset"] for r in rows)):
            sub = [r for r in rows if r["asset"] == asset]
            counts[group][asset] = dict(n=len(sub), stable=sum(bool(r["stable_no_floor_drop"]) for r in sub),
                                        complete=sum(bool(r["complete_success"]) for r in sub))
        table.extend(rows)
    c, repeat = [{r["id"]: (r["plan_sha256"], r["sha256"]) for r in table if r["group"] == g}
                 for g in ("wb19c", "wb19c_repeat")]
    if len(c) != 36 or c != repeat:
        raise ValueError("Check the C repeat plans and weights")
    with (OUT / "basket_trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["group", "run", *fields], lineterminator=chr(10))
        writer.writeheader()
        writer.writerows(table)
    return counts


def report_policies():
    results = {}
    for path in sorted(O.glob("evaluations/*/summary.json")):
        name = path.parent.name
        if name.startswith("diagnostic_"):
            continue
        raw = json.loads(path.read_text())
        fields = ["checkpoint", "protocol", "sampling_seed", "seed_reset_per_asset",
                  "dataset_split", "split", "successes", "total"]
        report = {k: raw.get(k) for k in fields}
        report["results"] = []
        for item in raw["results"]:
            keys = ["asset", "success", "failure", "rejections", "min_hold_lift_m", "max_hold_tilt_deg"]
            row = {k: item[k] for k in keys if k in item}
            row["sha256"] = (item.get("policy") or {}).get("sha256")
            report["results"].append(row)
        if report["total"] != len(report["results"]) or report["successes"] != sum(
                bool(r["success"]) for r in report["results"]):
            raise ValueError(name)
        results[name] = report
    return results


def report_x():
    return {str(p.relative_to(T)): {k: v for k, v in json.loads(p.read_text()).items()
                                   if k in ("assets", "checkpoint", "seed", "execute", "verified_successes",
                                            "harness_successes", "lifted_10cm_count", "total")}
            for p in sorted(T.glob("runs/*/sim_results/*/summary.json"))}


if __name__ == "__main__":
    for name, data in [("basket_summary", report_woven()), ("policies", report_policies()), ("x_pi05", report_x())]:
        (OUT / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False, indent=2) + chr(10))
        print(name, len(data))
