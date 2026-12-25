"""Rebuild the small ACT service variants without importing or starting them."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def generated():
    """Return the exact runtime bytes for the service paths pinned in protocol/."""
    # The source snapshot ended with three blank lines. Keep LF hashes on Windows.
    template = (ROOT / "scripts/serve.py.in").read_text(encoding="utf-8") + "\n" * 3
    files = {"scripts/serve.py": template}
    for name in ("feedback", "latent", "memory", "filter", "lead", "proprio"):
        files[f"env/serve_{name}.py"] = template.replace(
            "from policy_v1 import Controller", f"from policy_{name} import Controller"
        )

    for name in ("lead", "filter"):
        source = files[f"env/serve_{name}.py"]
        first = source.replace(
            "     pred,vis,prob=controller.step(images,q,task)",
            "     if not hasattr(controller,'first'):\n"
            "      controller.first=images.copy()\n"
            "     shown=controller.first.copy()\n"
            "     pred,vis,prob=controller.step(shown,q,task)",
        )
        files[f"env/block_{name}_first.py"] = first.replace(
            "rgb=digest(images),", "rgb=digest(images),controller_rgb=digest(shown),"
        )

    modules = {
        "spatial/scripts/serve_spatial.py": "spatial_policy",
        "adjust/scripts/serve_adjust.py": "flexible_policy",
        "adjust/scripts/serve_cross.py": "cross_policy",
        "adjust/scripts/serve_flex_batched.py": "flexible_policy_batched",
        "adjust/scripts/serve_track_batched.py": "cross_policy_batched",
    }
    for filename, module in modules.items():
        imports = "sys.path.insert(0,str(ver/'spatial/scripts'))\n"
        if filename.startswith("adjust/"):
            imports += "sys.path.insert(0,str(ver/'adjust/scripts'))\n"
        source = template.replace(
            "from policy_v1 import Controller", imports + f"from {module} import Controller"
        )
        files[filename] = source.replace(
            "     if prob is not None:",
            "     rec['registration']=controller.log\n     if prob is not None:",
        )

    pinned = {}
    for path in (ROOT / "protocol").glob("*.json"):
        pinned.update(json.loads(path.read_bytes())["files"])
    result = {}
    for filename, source in files.items():
        compile(source, filename, "exec")
        data = source.encode("utf-8")
        if sha256(data).hexdigest() != pinned[filename]:
            raise ValueError(f"Service mismatch: {filename}")
        result[filename] = data
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write to a new directory only")
    args = parser.parse_args()
    files = generated()
    if args.output:
        args.output.mkdir(exist_ok=False)
        for key, data in files.items():
            path = args.output / key
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(data)
    print(f"Verified {len(files)} ACT service variants. No servers started.")


if __name__ == "__main__":
    main()
