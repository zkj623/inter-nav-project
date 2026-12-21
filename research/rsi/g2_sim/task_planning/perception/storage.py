"""Minimal file contract for the server-side perception CLI."""

import hashlib
import json
import os
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, expected):
    check(sha(path) == expected, f"Digest mismatch: {path}")
    return read(path)


def output_path(path):
    """Only a new file or directory on the data volume is allowed."""
    check(os.name == "posix", "CLI requires a POSIX data volume")
    path = Path(path)
    parent = path.parent.resolve(strict=True)
    check(parent.is_dir() and parent.stat().st_dev != Path("/").stat().st_dev,
          "Choose an existing directory on the data volume")
    check(not path.exists() and not path.is_symlink(), f"Refusing to overwrite {path}")
    return parent / path.name


def save(path, data):
    serialized = json.dumps(data,
                            indent=2,
                            ensure_ascii=False,
                            allow_nan=False,
                            default=lambda x: x.tolist())
    with output_path(path).open("x", encoding="utf8") as out:
        out.write(serialized)
