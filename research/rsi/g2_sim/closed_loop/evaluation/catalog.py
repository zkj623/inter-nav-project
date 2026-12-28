"""Read the published tables. No simulator or scientific packages are required."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from statistics import mean

RECORDS = Path(__file__).resolve().parents[1] / "records"
TASKS = ("S01-T08", "S03-T06", "S04-T07", "S05-T03")
ARMS = ("oldd", "oldw", "newd", "neww")
PRIMARY = tuple("system" + tid[1:3] for tid in TASKS)
CONDITIONS = ("syslevel04", "sysrail04", "syspin04", "sysopen04")


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def records(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def stream_json(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def index(rows: list[dict], key: str) -> dict[str, dict]:
    result = {r[key]: r for r in rows}
    require(len(result) == len(rows) and "" not in result, f"Duplicate or empty key {key}")
    return result


def passed(row: dict) -> bool:
    return row["calibrated_pass"] == "True"


def contact(row: dict) -> bool:
    return row["calibrated_contact"] == "True"


def summarize(root: Path = RECORDS) -> dict:
    runs = records(root / "runs.csv")
    audit = index(records(root / "audit.csv"), "run")
    motion = index(records(root / "motion.csv"), "run")
    primary = [audit[n] for n in PRIMARY]
    choices = [audit[n] for n in CONDITIONS]
    direct = records(root / "comparisons/timing.csv")
    paired = [v for v in direct if passed(audit[v["first"]]) and passed(audit[v["second"]])]
    require(paired, "No matched timing pairs")
    a, b = (mean(float(motion[v[key]]["physics_s"]) for v in paired) for key in ("first", "second"))
    cross = records(root / "cross/attempts.csv")
    per_arm = {}
    for arm in ARMS:
        rows = [audit[v["tag"]] for v in cross if v["arm"] == arm]
        per_arm[arm] = dict(
            attempts=len(rows),
            navigation=sum(map(passed, rows)),
            contact=sum(map(contact, rows)),
            alarm_runs=sum(int(r["alarms"]) > 0 for r in rows),
        )

    def case(r):
        return dict(
            run=r["run"],
            task=r["task"],
            choice=r["decision"],
            probe=r["probe"].split(">") if r["probe"] else [],
            navigation=passed(r),
            contact=contact(r) if r["calibrated_contact"] else None,
            refused=r["refusal"] == "True",
            camera_calls=int(motion[r["run"]]["valid_camera_calls"]),
            goal_mm=float(r["goal_mm"]) if passed(r) else None,
        )

    return dict(
        starts=len(runs),
        exits=dict(Counter(r["runner_exit"] for r in runs)),
        not_run=len(records(root / "not_run.csv")),
        audited=len(audit),
        online=[case(v) for v in primary],
        mean_goal_mm=mean(float(r["goal_mm"]) for r in primary if passed(r)),
        conditions=[case(v) for v in choices],
        matched_depth=dict(pairs=len(paired), direct_s=a, auto_s=b, saved_pct=100.0 * (a - b) / a),
        fixed_approach=per_arm,
    )


def describe(report: dict) -> str:
    labels = {"push": "贴地移开", "carry": "提起搬运", "detour": "绕行", "defer": "撤手"}
    methods = {
        "oldd": "早期控制 + 深度锚点",
        "oldw": "早期控制 + 腕部修正",
        "newd": "整合控制 + 深度锚点",
        "neww": "整合控制 + 腕部修正",
    }
    lines = [
        f"本阶段登记 {report['starts']} 次启动，{report['audited']} 条详查，另有 {report['not_run']} 个未启动条件。",
        "在线三相机 · 四个原始摆位",
    ]
    for item in report["online"]:
        end = f"停车误差 {item['goal_mm']:.2f} mm" if item["navigation"] else "未通过"
        lines.append(f"  {item['task']}  {labels[item['choice']]}  {end}  ACT 查询 {item['camera_calls']} 次")
    t = report["matched_depth"]
    lines.extend(
        [
            f"同版深度控制配对平均用时 {t['direct_s']:.2f} → {t['auto_s']:.2f} 秒，节省 {t['saved_pct']:.2f}%。",
            "固定接近动作 · 重新执行物理和后续决策，未重新渲染",
        ]
    )
    for k, v in report["fixed_approach"].items():
        lines.append(
            f"  {methods[k]}  通过 {v['navigation']}/{v['attempts']}  附加接触通过 {v['contact']}/{v['attempts']}"
        )
    return "\n".join(lines)
