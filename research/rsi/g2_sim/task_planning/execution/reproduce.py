"""Verify the published basket execution source or rerun a sealed Isaac trial.

This module imports only the standard library. The run subcommand invokes the
matched workspace launcher, which owns the data volume and simulator setup.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_files(root, expected, parse_python=False):
    """Check exact bytes. Never import or execute a controller to verify it."""
    for name, digest in expected.items():
        path = root / name
        # The registered URDF is linked from the shared robot assets on the data volume.
        shared_urdf = (name == "results/grasp_white01/generated/g2_crs_omnipicker.urdf"
                       and path.stat().st_dev == root.stat().st_dev)
        require(shared_urdf or path.resolve().is_relative_to(root),
                f"Outside allowed directory: {name}")
        require(file_hash(path) == digest, f"SHA-256 mismatch: {name}")
        if parse_python and path.suffix == ".py":
            ast.parse(path.read_bytes(), filename=name)


def verify_source(spec):
    require(spec["format"] == 1, "Unexpected execution manifest version")
    folder = HERE / "snapshot"
    verify_files(folder, spec["snapshot"], parse_python=True)
    print(f'Published source verified: {len(spec["snapshot"])} files')


def verify_workspace(root, spec):
    require(root.is_dir() and root.stat().st_dev != Path("/").stat().st_dev,
            "Expected an existing workspace on a separate data volume")
    verify_files(root / "scripts", spec["snapshot"])
    verify_files(root, spec["support"])
    verify_files(root, spec["inputs"])
    print(f'Workspace verified: {len(spec["support"])} additional source/config files, '
          f'{len(spec["inputs"])} input and audit files')


def verify_evidence(root, spec):
    """Compare the archived samples, source, and audit metadata to their hashes."""
    for task, trial in spec["trials"].items():
        tag = trial["tag"]
        results = root / "results"
        archive = results / f"bkexp_{tag}"
        grade = read_json(results / f"bkgrade_{tag}" / "summary.json")
        require(grade["source"] == archive.name and grade["task"] == task
                and grade["commit"] == spec["benchmark"]
                and grade["track"] == trial["local_id"]
                and grade["profile"] == trial["profile"]
                and not grade["physical_execution_authorized"],
                f"{task}: inconsistent run identifiers")
        require(grade["code"] == spec["snapshot"]["bk_dock2_grade.py"]
                and grade["hashes"]["controller.py"] == spec["snapshot"]["bk_dock2.py"],
                f"{task}: controller or audit mismatch")
        verify_files(archive, grade["hashes"])
        passed, total = sum(grade["checks"].values()), len(grade["checks"])
        require(passed == trial["checks_passed"] and total == trial["checks_total"]
                and grade["passed"] == trial["passed"] == (passed == total),
                f"{task}: audit check counts changed")
        print(f'{task} archive verified. Historical checks {passed}/{total}, '
              f'passed={grade["passed"]}, urdf_success={grade["urdf_success"]}')


def rerun(args, root, spec):
    """Call the exact data-volume launcher. Never reuse a trial or grade directory."""
    if not re.fullmatch(r"[a-z0-9]{2,16}", args.tag):
        raise ValueError("Use 2 to 16 lowercase ASCII letters or digits for --tag")
    trial = spec["trials"][args.task]
    results = root / "results"
    require(results.resolve() == results and results.stat().st_dev == root.stat().st_dev,
            "The results directory must be on the workspace volume")
    for prefix in ("bkexp_", "bkgrade_"):
        if os.path.lexists(results / (prefix + args.tag)):
            raise ValueError(f"Tag already in use: {args.tag}")
    command = [
        "bash", "scripts/disk.sh", "bash", "scripts/bk_dock2.sh",
        str(args.gpu), args.task, args.tag, trial["plan"], args.drive, trial["runtime"],
    ]
    env = dict(os.environ, ROOT=str(root), PYTHONDONTWRITEBYTECODE="1")
    for key in ("PYTHONOPTIMIZE", "BASH_ENV", "ENV"):
        env.pop(key, None)
    print(f"Starting simulation for {args.task} on GPU {args.gpu}, {args.drive}", flush=True)
    subprocess.run(command, cwd=root, env=env, check=True)
    output = results / f"bkgrade_{args.tag}" / "summary.json"
    grade = read_json(output)
    require(grade["task"] == args.task and grade["profile"] == args.drive
            and grade["source"] == f"bkexp_{args.tag}"
            and grade["code"] == spec["snapshot"]["bk_dock2_grade.py"]
            and not grade["physical_execution_authorized"],
            "The new audit does not match the request")
    print(f'Audit: {output}\nSimulation checks passed={grade["passed"]}, '
          f'URDF success={grade["urdf_success"]}')
    return 0 if grade["passed"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("verify", help="Verify files without running any simulator")
    check.add_argument("--workspace", type=Path, help="Also check the existing data workspace")
    run = sub.add_parser("run", help="Launch one new Isaac simulation in the existing workspace")
    run.add_argument("--workspace", type=Path, required=True)
    run.add_argument("--task", required=True, choices=["S01-T06", "S01-T08"])
    run.add_argument("--gpu", required=True, type=int, choices=range(8))
    run.add_argument("--drive", required=True, choices=["urdf", "ideal_torso"])
    run.add_argument("--tag", required=True, help="New lowercase alphanumeric trial identifier")
    args = parser.parse_args()
    spec = read_json(HERE / "manifest.json")
    verify_source(spec)
    if args.workspace is not None:
        root = args.workspace.resolve(strict=True)
        verify_workspace(root, spec)
        if args.action == "run":
            return rerun(args, root, spec)
        verify_evidence(root, spec)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, SyntaxError, subprocess.CalledProcessError) as error:
        sys.exit(f"Execution check failed: {error}")
