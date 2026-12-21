"""python -B -m perception {export,refine,local,rgb} --help"""
import argparse
import os
from pathlib import Path

from . import archive
from .storage import check, output_path, save


def main():
    parser = argparse.ArgumentParser(description="Inspect anonymous basket tracks and depth geometry")
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("export", "refine"):
        cli = sub.add_parser(action)
        cli.add_argument("--archive",
                         type=Path,
                         required=True,
                         help="Frozen data root containing results/")
        cli.add_argument("--scene", required=True, help="e.g. S01")
        cli.add_argument("--frames",
                         type=int,
                         choices=archive.PREFIXES,
                         help="Default: first complete prefix")
        cli.add_argument("--policy",
                         choices=("b", "d"),
                         default="d",
                         help="b requires optical evidence, d also allows verified CAD")
        cli.add_argument("--out", type=Path, required=True, help="New JSON file")
    local = sub.add_parser("local", help="Read a saved pre/post scan")
    local.add_argument("--trial", type=Path, required=True)
    local.add_argument("--phase", choices=("pre_scan", "post_scan"), required=True)
    local.add_argument("--out", type=Path, required=True)
    rgb = sub.add_parser("rgb", help="Optional offline DINO/CLIP adapter")
    rgb.add_argument("--stream", required=True, help="e.g. S01_24")
    rgb.add_argument("--observations",
                     required=True,
                     type=Path,
                     help="Parent of frames/, geo/ and sixd/")
    rgb.add_argument("--out", required=True, type=Path, help="New directory for the RGB review")
    rgb.add_argument("--gpu", type=int, required=True)
    rgb.add_argument("--color",
                     type=Path,
                     help="Optional folder containing a frozen color CNN protocol")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not disable invariant checks with -O")
    try:
        dest = output_path(args.out)
        if args.action in ("refine", "local"):
            check(os.getenv("G2_MODEL_ROOT"), "Set G2_MODEL_ROOT containing object_assets/")
        if args.action == "local":
            check(os.getenv("BENCH"), "Set BENCH containing fixtures/object_catalog.json")
            result = archive.local(args.trial, args.phase)
        elif args.action == "rgb":
            from .rgb import review
            review(args.observations, args.stream, args.gpu, dest, args.color)
            return
        else:
            method = archive.export if args.action == "export" else archive.refine
            result = method(args.archive, args.scene, args.policy, args.frames)
        save(dest, result)
        print(dest, result.get("status", result.get("schema")), result.get("frames", ""))
    except (KeyError, ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
