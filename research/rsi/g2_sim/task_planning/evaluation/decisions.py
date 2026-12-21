"""Compare full decisions, excluding only the source-bundle ID changed by packaging."""
import hashlib
import json
from pathlib import Path

REFERENCE = Path(__file__).resolve().with_name("decision_hashes.json")


def decision_hash(record):
    if not isinstance(record.get("inputs"), dict) or not record["inputs"].get("bundle"):
        raise ValueError("Missing input bundle ID")
    inputs = {k: v for k, v in record["inputs"].items() if k != "bundle"}
    normalized = dict(record, inputs=inputs)
    encoded = json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def check_decisions(directory, task_ids):
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    for task in sorted(task_ids):
        path = directory / (task + ".json")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["task"] != task or decision_hash(data) != reference[task]:
            raise ValueError(f"{task}: full decision differs from reference")
    print(f"Full decision hashes match for {len(task_ids)} tasks (bundle ID excluded).")
