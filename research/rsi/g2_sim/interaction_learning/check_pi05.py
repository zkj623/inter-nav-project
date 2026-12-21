"""Verify the persisted Regular240 parameters by the policy server's hash convention."""
from hashlib import sha256
from launch import O, RECORDS, read, require

if __name__ == "__main__":
    path = O / "checkpoints/596612"
    records = read(RECORDS / "policies.json")
    expected = {row["sha256"] for suffix in ("heldout", "subset3d")
                for row in records["pi05_regular240_596613_" + suffix]["results"]}
    digest = sha256()
    for item in sorted((path / "params").rglob("*")):
        if item.is_file():
            digest.update(str(item.relative_to(path)).encode())
            with item.open("rb") as stream:
                for block in iter(lambda: stream.read(8 << 20), b""):
                    digest.update(block)
    require(expected == {digest.hexdigest()}, (path, expected, digest.hexdigest()))
    print("PASS", path, digest.hexdigest())
