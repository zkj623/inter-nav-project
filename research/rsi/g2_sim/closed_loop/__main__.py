"""Command line for audit, observation replay and an opt-in simulator run."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from .evaluation.catalog import (
    RECORDS,
    TASKS,
    describe,
    index,
    records,
    require,
    summarize,
)
from .evaluation.verify import verify
from .simulation.config import LATERAL, LAYOUTS, STRATEGIES, Settings


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="closed_loop", description="Genie02 室内交互导航")
    commands = root.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("summary", "按组重算通过数和时间"),
        ("verify", "检查证据、配对与数据划分"),
        ("replay", "用距离和腕部测量重放高层选择，需要 NumPy"),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--json", action="store_true")
        if name == "verify":
            cmd.add_argument("--workspace", type=Path, help="可选的完整实验目录，用于核对原始文件")
    for name, help_text in [
        ("inspect", "核验指定场景的输入，不启动仿真"),
        ("lab-check", "读取已存深度和模型，复核四个房间，需要实验室环境"),
        ("simulate", "启动一个新的仿真回合，需要受信任的实验室环境"),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--workspace", type=Path, default=os.environ.get("F"))
        if name == "lab-check":
            cmd.add_argument("--verify-act", action="store_true", help="用已存的三路图像和关节量复算 ACT 请求")
        else:
            cmd.add_argument("--task", choices=TASKS, required=True)
        if name == "simulate":
            cmd.add_argument("--layout", choices=LAYOUTS, default="original")
            cmd.add_argument("--strategy", choices=STRATEGIES, default="auto")
            cmd.add_argument("--lateral", choices=LATERAL, default="wrist")
            cmd.add_argument("--gpu", type=int, required=True)
            cmd.add_argument("--new", required=True, help="未使用的运行名")
    return root


def replay_records():
    from .evaluation.replay import check_alignment, replay_all

    audit = index(records(RECORDS / "audit.csv"), "run")
    cases = replay_all()
    for case in cases:
        expected = audit[case.run]
        require(
            case.action == expected["decision"] and ">".join(case.probes) == expected["probe"],
            f"{case.run}: recorded action differs from replay",
        )
    return {"cases": [asdict(row) for row in cases], "wrist_checks": check_alignment()}


def execute(args: argparse.Namespace) -> int:
    if args.command == "summary":
        result = summarize()
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else describe(result))
        return 0
    if args.command == "verify":
        result = verify(workspace=args.workspace)
        print(
            json.dumps(result, indent=2)
            if args.json
            else "核验通过  " + "  ".join(f"{k}={v}" for k, v in result.items())
        )
        return 0
    if args.command == "replay":
        result = replay_records()
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            for row in result["cases"]:
                print(row["run"], " → ".join([*row["probes"], row["action"]]))
            print(f"动作与顺序一致 {len(result['cases'])} 条，腕部校正一致 {result['wrist_checks']} 项。未启动仿真。")
        return 0
    require(args.workspace, "Supply --workspace or use the authorized lab wrapper")
    if args.command == "lab-check":
        from .evaluation.lab import replay_lab

        print(json.dumps(replay_lab(args.workspace, verify_act=args.verify_act), indent=2))
        return 0
    if args.command == "inspect":
        settings = Settings(args.workspace, args.task)
        print(f"{args.task}  bank={settings.bank}  inputs={settings.verify()}  simulation_started=false")
        return 0
    if args.command == "simulate":
        from .simulation.session import run

        settings = Settings(args.workspace, args.task, args.layout, args.strategy, args.lateral, args.gpu, args.new)
        settings.verify()
        return run(settings)
    raise ValueError(args.command)


def main(argv: list[str] | None = None) -> int:
    try:
        return execute(parser().parse_args(argv))
    except (KeyError, ValueError, OSError, ImportError) as exc:
        print(f"closed_loop: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
