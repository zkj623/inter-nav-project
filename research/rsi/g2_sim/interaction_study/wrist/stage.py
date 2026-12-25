"""Check pinned wrist sources, optionally reconstruct their original relative paths.

Standard library only. Does not read any files outside this checkout or start jobs.
"""
import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy

ROOT = Path(__file__).resolve().parent
VISION = ROOT.parent / "vision"


def site_wrapper():
    text = (ROOT / "scripts/disk.sh.in").read_text(encoding="utf-8")
    for key in ("G2_DATA_PARENT", "G2_LOGIN_HOME", "TR"):
        value = os.environ.get(key, "")
        if not re.fullmatch(r"/[a-zA-Z0-9_./-]+", value):
            raise ValueError(f"Set {key} to its original absolute Linux path")
        text = text.replace(f"@{key}@", value)
    return text.encode("utf-8")


def assemble(with_site=False):
    if not __debug__:
        raise RuntimeError("Assertions are required")
    files = {}
    for folder in ("scripts", "protocol", "assets"):
        for p in sorted((ROOT / folder).rglob("*")):
            if p.suffix in (".py", ".csv", ".json"):
                files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    services = runpy.run_path(str(VISION / "services.py"))["generated"]()
    parent = services["adjust/scripts/serve_track_batched.py"]
    for suffix in ["wrist", "span"]:
        services[f"env/serve_{suffix}.py"] = parent.replace(
            b"from cross_policy_batched import Controller",
            f"from policy_{suffix} import Controller".encode(),
        )

    # Site wrapper, geometry, compiled rasterizer and trained weights are external.
    external = {}
    if with_site:
        files["env/disk.sh"] = site_wrapper()
    for spec in sorted((ROOT / "protocol").glob("*_[fr].json")):
        recipe = json.loads(spec.read_bytes())
        for name, expected in recipe["files"].items():
            if name in services:
                files[name] = services[name]
            if name not in files and name.endswith((".py", ".json")) and (VISION / name).is_file():
                files[name] = (VISION / name).read_bytes()
            if name in files:
                assert sha256(files[name]).hexdigest() == expected, name
            else:
                assert name == "env/disk.sh" or name.endswith((".pt", ".so", ".npz", ".npy", "/arms.json")), name
                assert external.setdefault(name, expected) == expected
    for name in ("audit_vision.py", "project.py", "raster.cpp"):
        files["scripts/" + name] = (VISION / "scripts" / name).read_bytes()

    # The historical CPU bundle is flat. Match by SHA, not by module name alone.
    manifest = files["protocol/deploy_manifest.json"]
    files["deploy/weights.json"] = manifest
    for name, expected in json.loads(manifest).items():
        if name.endswith((".py", ".cpp")):
            matches = [p for p in [ROOT / "scripts" / name, VISION / "scripts" / name,
                                   VISION / "adjust/scripts" / name, VISION / "spatial/scripts" / name]
                       if p.is_file() and sha256(p.read_bytes()).hexdigest() == expected]
            assert len(matches) == 1, name
            files["deploy/" + name] = matches[0].read_bytes()
        elif name in files:
            assert sha256(files[name]).hexdigest() == expected, name
            files["deploy/" + name] = files[name]
        else:
            external["deploy/" + name] = expected
    for name, data in files.items():
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        if name.endswith(".py"):
            ast.parse(data, name)
    return files, external


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="New directory, must not exist")
    p.add_argument("--external", action="store_true", help="List omitted runtime dependencies and hashes")
    p.add_argument("--with-site", action="store_true", help="Restore and check the private Linux wrapper")
    args = p.parse_args()
    files, external = assemble(args.with_site)
    if args.out is not None:
        args.out = args.out.resolve()
        if any((p / ".git").exists() for p in [args.out, *args.out.parents]):
            p.error("Choose a fresh runtime directory outside Git")
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        for sub in ("state", "runs", "records", "eval", "tmp", "cache", "home", "spatial/policies"):
            (args.out / sub).mkdir(parents=True, exist_ok=True)
        for name, data in sorted(files.items()):
            dst = args.out / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("xb") as fp:
                fp.write(data)
    print(f"Verified {len(files)} source/config paths, {len(external)} external runtime paths")
    if args.external:
        for name, digest in sorted(external.items()):
            print(digest, name)


if __name__ == "__main__":
    main()
