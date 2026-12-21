"""Check server dependencies, dataset integrity and real training CLI imports without using GPUs."""
import os
from pathlib import Path
import subprocess
import tempfile

from launch import PI, PI_PY, RECIPES, check_data, check_devices, env_for, recipe, require, stage


def pi_cli():
    # Reuse the OpenPI imports across four parsers on the shared filesystem.
    import runpy
    import sys
    for path in sys.argv[2:]:
        sys.argv = [path, "--help"]
        try:
            runpy.run_path(path, run_name="__main__")
        except SystemExit as exc:
            if exc.code != 0:
                raise
        else:
            raise RuntimeError(path)


def main():
    for devices in ("", "5", "6", "7", "00", "0,1,2,5", "0,1,1,3"):
        try:
            check_devices("regular240_relative_v1" if "," in devices else "wb19c", devices)
        except ValueError:
            continue
        raise AssertionError(devices)
    checked = set()
    env = {**os.environ, **env_for(""), "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "2"}
    with tempfile.TemporaryDirectory() as temp:
        for name in RECIPES:
            src, data, args = recipe(name, None)
            folder = check_data(data, False)
            out = Path(temp) / name
            stage(out, name, src, folder, args)
            if name in PI:
                checked.add(args[1])
            elif args[1] not in checked:
                result = subprocess.run(args[:2] + ["--help"], cwd=out, env=env,
                                        capture_output=True, text=True, timeout=180)
                require(result.returncode == 0, result.stderr)
                for option in args[2:]:
                    if option.startswith("--"):
                        require(option in result.stdout, (name, option))
                checked.add(args[1])
        paths = [str(Path(temp) / run / file) for run, file in PI.items()]
        subprocess.run([str(PI_PY), str(Path(__file__).resolve()), "--pi-cli", *paths],
                       env=env, check=True, timeout=900, stdout=subprocess.DEVNULL)
    print(f"PASS {len(RECIPES)} recipes, {len(checked)} training CLI imports, device exclusions")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == []:
        main()
    elif sys.argv[1] == "--pi-cli":
        pi_cli()
