"""Launch a single Genie02 RSI-Nav pure-navigation trial on GRScenes v1-test (baskets)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = Path("/data20t/embodied/zkj")
RUNTIME = BASE / "grscenes-benchmark-v1-test-basket-woven-20261221/runtime"
MODEL = BASE / "inter-nav-results/g2-migration-20261111"
RSI = BASE / "rsi-nav-private-migration-20261113"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs(scene, model, rsi):
    from pxr import Usd, Sdf

    provenance = read(HERE / "voronoi-source-provenance.json")
    modules = rsi / "grutopia_extension/interactive_navigation"
    for name, expected in provenance["original_rsi_modules_sha256"].items():
        if digest(modules / name) != expected:
            raise ValueError(f"Unexpected RSI module {modules / name}. Check rsi-nav-v1 and line endings.")
    for name in ("generated/g2_crs_omnipicker.urdf", "robot_assets/g2_contact_inertia_fixed.usdc"):
        if not (model / name).is_file():
            raise FileNotFoundError(model / name)
    asset = scene.parent / "physics_assets" / "basket_woven.usdc"
    layout = read(HERE.parent / "basket_test" / "layout.json")
    if digest(asset) != layout["assets"]["physics_assets/basket_woven.usdc"]:
        raise ValueError(f"Unexpected basket collision asset: {asset}")
    hashes = read(HERE / "v1-test-inputs.json")
    for name in ("episodes.json", "physics_only.usdc"):
        if digest(scene / name) != hashes[scene.name][name]:
            raise ValueError(f"Input differs from the v1-test basket release: {scene / name}")
    layer = Sdf.Layer.FindOrOpen(str(scene / "physics_only.usdc"))
    for ref in layer.GetExternalReferences():
        path = Path(Sdf.ComputeAssetPathRelativeToLayer(layer, ref))
        if not path.is_file():
            raise FileNotFoundError(path)


def run(args, scene, task):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for name in ("G2_CALIBRATE", "G2_STANDBY_CHECK", "G2_FOOTPRINT_PATH"):
        env.pop(name, None)
    env.update(G2_GPU=str(args.gpu), G2_OUT=str(out), G2_TASK_ID=task["id"],
               G2_SCENE_RUNTIME=str(scene), G2_MODEL_ROOT=str(args.model),
               G2_ACCEPT_ROOT=str(args.rsi), G2_RECORD="0",
               G2_STANDBY_CONFIG=str(HERE / "standby_preparation_config.json"),
               G2_MAX_SIM_SECONDS=str(args.seconds),
               CUDA_VISIBLE_DEVICES=",".join(map(str, range(args.gpu + 1))),
               PYTHONPATH=os.pathsep.join((str(HERE), str(args.rsi))))
    config = {k: v for k, v in env.items() if k in (
        "G2_GPU", "G2_OUT", "G2_TASK_ID", "G2_SCENE_RUNTIME", "G2_MODEL_ROOT",
        "G2_ACCEPT_ROOT", "G2_RECORD", "G2_STANDBY_CONFIG", "G2_MAX_SIM_SECONDS",
        "CUDA_VISIBLE_DEVICES", "PYTHONPATH")}
    config["python"] = sys.executable
    config["inputs"] = read(HERE / "v1-test-inputs.json")[scene.name]
    (out / "launch.json").write_text(json.dumps(config, indent=2))

    def stage(script, log):
        print(f"{script} -> {out / log}", flush=True)
        with (out / log).open("w") as stream:
            subprocess.run([sys.executable, "-u", str(HERE / script)], cwd=out,
                           env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    stage("prepare_g2_runtime.py", "prepare.log")
    spec = read(out / "task.json")
    fields = ("id", "start_position_m", "start_yaw_rad", "goal_position_m", "goal_tolerance_m")
    if any(spec[k] != task[k] for k in fields) or set(spec) != set(fields) | {"scene", "map_limits"}:
        raise ValueError("Unexpected task input in task.json")
    for name in ("robot.usdc", "pose.json", "scene.usda", "g2_collision_footprint.json",
                 "recovery-footprint.wkb"):
        if (out / name).stat().st_size == 0:
            raise ValueError(f"Empty {name}. Check prepare.log")
    stage("run_g2_holonomic.py", "run.log")
    result = read(out / "result.json")
    if result.get("error"):
        raise RuntimeError(result["error"])
    for name in ("source-hashes.json", "self-contacts.json", "voronoi-guidance.json"):
        read(out / name)
    from audit_g2_navigation import audit
    report = audit(out)
    print(json.dumps(dict(task=task["id"], success=result["success"], reason=result["reason"],
                          distance_m=result["final_distance_m"], audit_passed=report["passed"])))
    return 0 if report["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?")
    parser.add_argument("--list", action="store_true", help="List pure navigation tasks")
    parser.add_argument("--check", action="store_true", help="Check inputs without starting Isaac")
    parser.add_argument("--out", type=Path, help="New output directory")
    parser.add_argument("--gpu", type=int, choices=range(5), default=1)
    parser.add_argument("--seconds", type=int, default=180, help="Simulation time limit")
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--rsi", type=Path, default=RSI)
    args = parser.parse_args()
    args.model, args.rsi = args.model.resolve(), args.rsi.resolve()
    tasks = {}
    for sid in read(HERE / "v1-test-inputs.json"):
        scene = args.runtime.resolve() / sid
        for task in read(scene / "episodes.json")["tasks"]:
            if task["class"] == "no_interaction_optimal":
                tasks[task["id"]] = scene, task
    if args.list:
        print(*tasks, sep="\n")
        return 0
    if args.task not in tasks:
        parser.error("Select one no_interaction_optimal task from --list")
    if args.seconds < 1 or (not args.check and not args.out):
        parser.error("Use a positive --seconds and a new --out directory for a run")
    scene, task = tasks[args.task]
    check_inputs(scene, args.model, args.rsi)
    print(f"Verified {args.task} in {scene}", flush=True)
    return 0 if args.check else run(args, scene, task)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Run incomplete: {exc}")
