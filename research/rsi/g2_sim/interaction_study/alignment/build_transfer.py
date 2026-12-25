"""Check or generate the pinned room runners as text. No imports of simulation code."""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from room_builder2 import room_runner
from transfer_text import as_open_loop, fixed_height, per_room


def rebuild(source, scenes):
    """Use the original scene root spelling. The historical runner embeds it."""
    with (ROOT / "reports/episode_ledger.csv").open(newline="") as stream:
        base = next(row for row in csv.DictReader(stream) if row["job"] == "repro01")
    if hashlib.sha256(source).hexdigest() != base["code"]:
        raise ValueError("Expected the upstream runner used in repro01")
    # The intermediate S01 digest is replaced with OVERLAY_SHA in both final files.
    marker = "S01_METADATA_PLACEHOLDER"
    intermediate = fixed_height(room_runner(source.decode("utf-8"), marker, scenes))
    static = per_room(intermediate, marker)
    replay = per_room(as_open_loop(intermediate), marker)
    config = json.loads((ROOT / "results/transfer/config.json").read_text())
    result = {}
    for name, text, key in [("transfer_live.py", static, "frozen_controller"),
                            ("transfer_open.py", replay, "open_controller")]:
        ast.parse(text)
        content = text.encode("utf-8")
        digest = hashlib.sha256(content).hexdigest()
        if marker in text or digest != config[key]:
            raise ValueError(f"{name} differs from recorded bytes. Check G2_SCENES and source.")
        print(name, digest)
        result[name] = content
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original lite/policy_basket_woven_trial.py")
    parser.add_argument("--out", type=Path, help="optional new private directory outside checkout")
    args = parser.parse_args()
    scenes = os.environ.get("G2_SCENES", "")
    if not scenes.startswith("/"):
        parser.error("Set G2_SCENES to the original absolute Linux scene root")
    if not __debug__:
        parser.error("Run without -O")
    files = rebuild(args.source.read_bytes(), scenes)
    if args.out:
        out = args.out.resolve()
        if any((parent / ".git").exists() for parent in (out, *out.parents)):
            parser.error("Generated site-specific code must remain outside Git")
        out.mkdir(mode=0o700, exist_ok=False)
        for name, content in files.items():
            with (out / name).open("xb") as stream:
                stream.write(content)


if __name__ == "__main__":
    main()
