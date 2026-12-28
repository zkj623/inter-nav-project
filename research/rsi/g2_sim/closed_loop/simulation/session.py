"""Manual single-run entry point. The offline tools never import Isaac Sim."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from ..evaluation.catalog import RECORDS, digest, require
from .config import Settings


def check_environment(settings: Settings) -> None:
    """Check for the external asset distribution, deployment files and Python adapters."""
    settings.require_sandbox()
    external = json.loads((RECORDS / "requirements.json").read_bytes())
    for anchor, files in external.items():
        folder = Path(os.environ[anchor])
        require(folder.is_absolute(), f"Invalid environment root {anchor}")
        for suffix, expected in files.items():
            require(digest(folder / suffix) == expected, f"Changed input {anchor}/{suffix}")

    for module in (
        "isaacsim",
        "fast_gravity_compensation",
        "g2_kinematics",
        "live_depth",
        "perception",
        "chair_track",
        "bk_local2",
        "v1_case_graph",
        "v1_s10_graph",
        "v1_release",
        "v1_robustslide",
        "staging",
        "planner",
        "refine_exit",
    ):
        require(importlib.util.find_spec(module) is not None, f"Missing lab Python module {module}")


def write_manifest(settings: Settings) -> str:
    """Identify the modular source and selected inputs, independent of local paths."""
    root = RECORDS.parent
    files = [root / "lab.sh", RECORDS / "inputs.json", RECORDS / "requirements.json"]
    files.extend(root.glob("*.py"))
    for module in ("control", "evaluation", "planning", "policy", "sensing", "simulation"):
        files.extend((root / module).glob("*.py"))
    hashes = {file.relative_to(root).as_posix(): digest(file) for file in sorted(files)}
    program_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    run = dict(
        program_hash=program_hash,
        files=hashes,
        task=settings.task,
        layout=settings.layout,
        strategy=settings.strategy,
        lateral=settings.lateral,
        bank=settings.bank,
        gpu=settings.gpu,
    )
    with (settings.output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(run, stream, indent=2)
        stream.write("\n")
    return program_hash


def _stable(index: int) -> int:
    raw = subprocess.check_output(
        ["nvidia-smi", f"--id={index}", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    )
    memory, busy = map(int, raw.strip().split(","))
    available = next(s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:"))
    require(memory > 22200 and busy <= 28 and int(available.split()[1]) > 100 * 1024**2, "Insufficient free capacity")
    return memory


@contextmanager
def reservation(settings: Settings):
    """Take the same advisory lock as the archived renderer. Never preempt other jobs."""
    import fcntl

    settings.require_sandbox()
    gpu = settings.gpu
    if gpu is None or not settings.name:
        raise ValueError("Run ID and GPU required")
    with (Path(os.environ["O"]) / f"gpu{gpu}_simulation.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        first = _stable(gpu)
        for _ in range(9):
            time.sleep(20)
            require(abs(_stable(gpu) - first) <= 500, "GPU headroom changed")
            require(not (settings.workspace / "PAUSE").exists(), "Dispatch paused")
        settings.output.mkdir(parents=True, exist_ok=False)
        yield


def run(settings: Settings) -> int:
    """Execute one isolated episode in a fresh process and preserve a nonzero failure exit."""
    check_environment(settings)
    with reservation(settings):
        program_hash = write_manifest(settings)
        # Kit parses the process command line itself. This entry point owns its worker process.
        sys.argv[:] = [
            sys.argv[0],
            "--/plugins/carb.tasking.plugin/threadCount=12",
            "--/plugins/omni.tbb.globalcontrol/maxThreadCount=12",
            "--/persistent/physics/numThreads=12",
        ]
        from isaacsim import SimulationApp

        from .motion import Stop
        from .robot import Robot
        from .scene import prepare

        start = time.monotonic()
        code = 1
        app = None
        try:
            app = SimulationApp(
                dict(
                    headless=True,
                    active_gpu=settings.gpu,
                    physics_gpu=settings.gpu,
                    multi_gpu=False,
                    width=640,
                    height=400,
                )
            )
            robot = Robot(settings, app)
            robot.result["program_hash"] = program_hash
            try:
                with gzip.open(settings.output / "contact_points.jsonl.gz", "xt", compresslevel=1) as stream:
                    robot.stream = stream
                    prepare(robot)
                    from .workflow import execute

                    execute(robot)
                code = 0 if robot.result["complete"] and not robot.violations else 2
            except Stop as exc:
                robot.result["stop_reason"] = str(exc)
                code = 2
            except Exception:
                robot.result["error"] = traceback.format_exc()
                raise
            finally:
                robot.write_results()
        finally:
            try:
                if app is not None:
                    app.close()
            except Exception:
                code = 1
                raise
            finally:
                receipt = dict(runtime_seconds=time.monotonic() - start, exit_code=code)
                (settings.output / "worker.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return code
