"""Verify the original scoring code and the hashes tying decisions to observations."""
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "snapshot"
BASKET = "208f92aa432907ab32cd76f78c6e613d5dbe96f4"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def checked_file(root, name, expected):
    path = (root / name).resolve()
    check(path.is_relative_to(root.resolve()), f"Path outside evidence folder: {name}")
    blob = path.read_bytes()
    check(hashlib.sha256(blob).hexdigest() == expected, f"Evidence mismatch: {path}")
    return blob


def verify(archive=None):
    """Do not import historical experiment modules or run their main functions."""
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    check(set(sources) == {p.name for p in SNAPSHOT.glob("*.py")}, "Snapshot file set changed")
    for name, fingerprint in sources.items():
        code = checked_file(SNAPSHOT, name, fingerprint)
        compile(code, name, "exec")
        if archive is not None:
            checked_file(archive / "scripts", name, fingerprint)
    if archive is None:
        return

    results = archive / "results"
    n = 0
    for batch, scenes in (("bkevala01", range(1, 5)), ("bkevala04", range(5, 8))):
        folder = results / batch
        report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        check(report["commit"] == BASKET, f"Unexpected release in {batch}")
        for key, source in (("code", "bk_evaluate.py"), ("independent", "bk_review.py"),
                            ("geometry", "v1_relay_check.py")):
            check(report[key] == sources[source], f"Evaluator mismatch: {source}")
        for name, fingerprint in report["outputs"].items():
            checked_file(folder, name, fingerprint)
        expected = {f"S{i:02d}{policy}" for i in scenes for policy in ("b", "d")}
        check(set(report["inputs"]) == expected, f"Unexpected scopes in {batch}")
        for key, fingerprints in report["inputs"].items():
            identity = results / ("bkid" + key)
            routes = results / ("bkpath" + key)
            obs = json.loads(checked_file(identity, "summary.json", fingerprints["instances"]))
            plans = json.loads(checked_file(routes, "summary.json", fingerprints["proposals"]))
            check(obs["release"] == BASKET and obs["scene"] == plans["scene"] == key[:3], key)
            check(obs["physical_execution_authorized"] is False and
                  plans["physical_execution_authorized"] is False, f"Execution flag: {key}")
            check(plans["source_hash"] == fingerprints["instances"] and
                  obs["observations"] == fingerprints["observations"] and
                  plans["code"] == sources["bk_paths.py"], f"Input binding: {key}")
            check(re.fullmatch(r"bkfitS[0-9]{2}[a-z]", obs["source"]), "Unexpected observation ID")
            checked_file(results / obs["source"], "complete.json", obs["observations"])
            for name, fingerprint in obs["measured"].items():
                checked_file(identity, name + ".json", fingerprint)
            expected_names = {f"{mode}/{key[:3]}-T{i:02d}.json"
                              for mode in ("nominal", "robust") for i in range(1, 11)}
            check(set(plans["decisions"]) == expected_names, f"Missing decisions: {key}")
            for name, fingerprint in plans["decisions"].items():
                checked_file(routes, name, fingerprint)
                n += 1
    print(f"Verified input and output hashes for {n} archived task decisions.")
