"""Prepare a fresh code-only ACT runtime, never a new rollout or a model download."""
import argparse
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent
SLOTS = ("assets", "cache", "runs", "state", "eval", "deploy",
         "spatial/policies", "spatial/results", "adjust/results")


def disk_wrapper():
    """Use the alignment wrapper's isolation and redirect all writes into this study."""
    path = ROOT.parent / "alignment" / "scripts" / "disk.sh"
    text = path.read_text(encoding="utf-8")
    edits = {
        'ROOT="$(cd "$(dirname "$0")/.." && pwd)"': 'ROOT="$LAB"',
        'S="$ROOT/state"': (
            '[[ "$V" = "$ROOT/vision-20261224" && "${VSLOT}" =~ ^[a-z0-9]+$ ]] || exit 92\n'
            'S="$V/state/$VSLOT"'
        ),
        '--bind "$ROOT" "$ROOT"': '--bind "$V" "$V"',
        '$ROOT/results/$G2_JOB': '$V/runs/$G2_JOB',
        '$ROOT/env/act_safe_load.py': '$VISION_SERVER',
        'source scripts/setup.sh': (
            'source scripts/setup.sh\n'
            'export TORCHINDUCTOR_CACHE_DIR="$S/torchinductor" PYTHONPYCACHEPREFIX="$S/pycache"\n'
            'mkdir -p "$TORCH_HOME/hub/checkpoints"\n'
            'if ! test -s "$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth"; then\n'
            '  cp "$LAB/state/torch/hub/checkpoints/resnet18-f37072fd.pth" "$TORCH_HOME/hub/checkpoints/"\n'
            'fi'
        ),
    }
    for needle, replacement in edits.items():
        if needle not in text:
            raise ValueError(f"Alignment wrapper changed: {needle!r}")
        text = text.replace(needle, replacement)
    return text.encode("utf-8")


def assemble():
    source = runpy.run_path(str(ROOT / "services.py"))["generated"]()
    source["env/disk.sh"] = disk_wrapper()
    for folder in ("scripts", "models", "protocol", "adjust", "spatial"):
        for p in sorted((ROOT / folder).rglob("*")):
            if p.suffix in (".json", ".cpp", ".py") and p.is_file() and not p.is_symlink():
                source[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory only, outside Git")
    args = parser.parse_args()
    files = assemble()
    if args.out:
        target = args.out.resolve()
        if any((p / ".git").exists() for p in [target, *target.parents]):
            parser.error("Keep private runtime outputs outside Git.")
        target.mkdir(mode=0o700, exist_ok=False)
        for name in SLOTS:
            (target / name).mkdir(parents=True, exist_ok=True)
        for name, data in sorted(files.items()):
            path = target / name
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(data)
    print(f"{len(files)} source and config paths. External weights and runtime data are omitted.")


if __name__ == "__main__":
    main()
