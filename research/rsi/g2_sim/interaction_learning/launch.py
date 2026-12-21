"""Stage a fresh Genie02 experiment from a pinned recipe on the training server."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sys

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
O = Path("/data20t/embodied/zkj/inter-nav-results/g2-policy-overnight-20261124")
X = O.parent / "g2-act-threecam-20261124/woven_xy90_20261217_v1/xyact_20261217_2230"
ACT_PY = Path("/data20t/embodied/share/inter-nav/envs/isaaclab/bin/python")
PI_PY = O / "vendor/openpi/.venv/bin/python"
WOVEN = {"wb19c": "train42.py", "j180": "train42.py",
         **{r: "wb_n21fttrain.py" for r in ("wb21ftl0", "wb21ftl", "wb21ftm")}}
PILOT = {"act_pilot4": "train_g2_act.py", "act_progress_v1": "train_progress_act.py",
         "act_force_v1": "train_force_act.py"}
PI = {"regular240_relative_v1": "train_pi05_regular240.py",
      **{r: f"trainer_{r}.py" for r in ("pilot3_expanded_correction_v1",
                                       "pilot3_phasebalanced_v1", "pilot3_relabel_phase_v1")}}
RECIPES = {**WOVEN, **PILOT, **PI}
CAMERAS = ["head_front", "wrist_left", "wrist_right"]


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def file(path):
    require(path.is_file() and path.stat().st_size > 0 and os.access(path, os.R_OK), path)


def env_for(devices):
    return dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=devices,
                OPENPI_DATA_HOME=str(O / "openpi_cache"), XLA_PYTHON_CLIENT_PREALLOCATE="false",
                PYTHONDONTWRITEBYTECODE="1", WANDB_MODE="disabled", OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")


def check_devices(run, devices):
    ids = devices.split(",")
    count = 4 if run == "regular240_relative_v1" else 1
    require(len(ids) == len(set(ids)) == count and set(ids) <= set("01234"),
            f"Specify {count} distinct physical GPU(s) from 0,1,2,3,4")


def check_data(dataset, deep):
    folder = RECORDS / "datasets" / dataset
    rows, stats = read(folder / "manifest.json"), read(folder / "stats.json")
    require(stats["camera_names"] == CAMERAS, "Unexpected camera order")
    require(len({r["cache"] for r in rows}) == len(rows), "Repeated cache path")
    n = sum(r["split"] == "train" for r in rows)
    require(n and all(r["split"] in ("train", "validation") for r in rows), "Invalid split")
    for r in rows:
        path = Path(r["cache"])
        file(path)
        if not deep:
            continue
        import h5py
        import numpy as np
        with h5py.File(path, "r") as f:
            length = len(f["action"])
            shapes = {"action": (16,), "qpos": (16,), **{c: (224, 224, 3) for c in CAMERAS}}
            if dataset == "pilot4_force_causal":
                shapes["finger_forces"] = (4,)
            for key, shape in shapes.items():
                require(length and f[key].shape == (length, *shape), (path, key, f[key].shape))
                require(np.isfinite(f[key][0]).all(), (path, key))
            require(len(f["phase"]) == length, path)
            if dataset in ("wb19c", "pair", "wb21k"):
                phases = f["phase"].asstr()[:]
                require(length > 100 and all(phases[:100] == "common_approach")
                        and any(phases != "common_approach"), path)
                require(stats["assets"][r["task_id"]] == r["asset"] and
                        r["asset"] in stats["norm_by_asset"], r["asset"])
    print(f"{dataset} train={n} validation={len(rows)-n} deep={deep}")
    return folder


def recipe(run, init):
    pi = run in PI
    py = PI_PY if pi else ACT_PY
    file(py)
    src = HERE / ("pi05" if pi else "act/woven" if run in WOVEN else "act/pilot")
    file(src / RECIPES[run])
    args = [str(py), RECIPES[run], "--run", run]
    if pi:
        scope = read(RECORDS / "configs" / f"pi05_{run}_scope.json")
        cfg = scope["training"]
        dataset = Path(scope["dataset"]).name
        for path in ["weights/pi05_base/DOWNLOAD_COMPLETE", "vendor/openpi/scripts/train.py",
                     "openpi_cache/big_vision/paligemma_tokenizer.model"]:
            file(O / path)
        warm = init or cfg["init_checkpoint"]
        params = Path(warm).resolve() if warm else O / "weights/pi05_base/params"
        for name in ["_METADATA", "manifest.ocdbt"]:
            file(params / name)
        if warm:
            args += ["--init-checkpoint", str(params)]
        if "decay_steps" in cfg:
            args += ["--decay-steps", str(cfg["decay_steps"])]
        if cfg["sampling"].startswith("phase-balanced"):
            args.append("--phase-balanced")
        chunk = scope["action_horizon"]
    else:
        require(not init, "--init-params is for pi05 only")
        cfg = read(RECORDS / "configs" / f"{run}.json")
        dataset, chunk = cfg["dataset"], cfg["chunk"]
        hashes = read(RECORDS / "configs/wb19c.provenance.json")["source_sha256"]
        for name in ["detr_vae.py", "backbone.py", "transformer.py"]:
            path = O / "vendor/act/detr/models" / name
            require(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name], path)
        for key in ("cosine", "phase_balanced", "deterministic_latent", "time_conditioned"):
            if cfg.get(key):
                args.append("--" + key.replace("_", "-"))
        if cfg.get("resume"):
            file(X / cfg["resume"])
            args += ["--resume", cfg["resume"]]
    for key in ["steps", "lr", "batch"]:
        args += ["--" + key, str(cfg[key])]
    return src, dataset, args + ["--dataset", dataset, "--chunk", str(chunk)]


def stage(out, run, src, folder, args):
    out.mkdir(parents=True, exist_ok=False)
    for path in src.glob("*.py"):
        shutil.copy2(path, out / path.name)
    (out / "vendor").symlink_to(O / "vendor", target_is_directory=True)
    shutil.copytree(folder, out / "datasets" / folder.name)
    if run in PI:
        (out / "weights").symlink_to(O / "weights", target_is_directory=True)
        (out / "pi05_regular240_20261126").mkdir()
        (out / "pi05_focus_20261125").mkdir()
        args += ["--checkpoint-root", str(out / "checkpoints")]
    if run.startswith("wb21ft"):
        shutil.copy2(RECORDS / "wb_n21ftplan.json", out)
        base = out / "runs/wb19c"
        base.mkdir(parents=True)
        shutil.copy2(RECORDS / "datasets/wb19c/stats.json", base)
        (base / "step_065000.pt").symlink_to(X / "runs/wb19c/step_065000.pt")
    (out / "argv.json").write_text(json.dumps(args, indent=2) + chr(10))
    print(out, shlex.join(args), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RECIPES)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", type=Path, metavar="NEW_DIR")
    modes.add_argument("--train", type=Path, metavar="NEW_DIR")
    parser.add_argument("--gpus", help="Mandatory with --train, e.g. 0 or 0,1,2,3")
    parser.add_argument("--deep", action="store_true", help="Check HDF5 layout and read first frames")
    parser.add_argument("--init-params", type=Path, help="Override pi05 starting params directory")
    a = parser.parse_args()
    if a.train:
        check_devices(a.run, a.gpus or "")
    elif a.gpus is not None:
        parser.error("--gpus requires --train")
    src, dataset, args = recipe(a.run, a.init_params)
    folder = check_data(dataset, a.deep)
    if a.train or a.prepare:
        out = (a.train or a.prepare).resolve()
        stage(out, a.run, src, folder, args)
        if a.train:
            os.chdir(out)
            os.execve(args[0], args, {**os.environ, **env_for(a.gpus)})


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Preflight failed: {exc}")
