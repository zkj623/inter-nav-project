"""Check the public release, including negative controls and prevention of outcome leakage."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from research.rsi.g2_sim.closed_loop.__main__ import main
from research.rsi.g2_sim.closed_loop.evaluation.catalog import RECORDS, digest, index, records, summarize
from research.rsi.g2_sim.closed_loop.evaluation.comparisons import verify_controls, verify_stages
from research.rsi.g2_sim.closed_loop.evaluation.verify import (
    verify,
    verify_decisions,
    verify_files,
    verify_pairs,
    verify_versions,
)
from research.rsi.g2_sim.closed_loop.simulation.config import Settings


class EvidenceTest(unittest.TestCase):
    def test_snapshot(self):
        report = verify()
        self.assertEqual(report["starts"], 331)
        self.assertEqual(report["decisions"], 184)
        self.assertEqual(report["not_run"], 29)

    def test_no_inflation_of_task_success(self):
        report = summarize()
        level, rail, bolt, clear = report["conditions"]
        self.assertEqual((level["choice"], rail["choice"]), ("carry", "push"))
        self.assertTrue(bolt["refused"])
        self.assertFalse(bolt["navigation"])
        self.assertIsNone(bolt["goal_mm"])
        self.assertEqual(clear["camera_calls"], 0)
        self.assertIsNone(clear["contact"])
        self.assertAlmostEqual(report["mean_goal_mm"], 5.28, places=2)
        self.assertEqual([v["contact"] for v in report["fixed_approach"].values()], [5, 6, 7, 8])

    def test_manifest_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "result.csv").write_text("changed")
            (root / "SHA256SUMS").write_text("0" * 64 + "  result.csv\n")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                verify_files(root)

    def test_archived_helper_change_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)
            folder = archive / "v01"
            folder.mkdir()
            program = folder / "entry.py"
            helper = folder / "helper.py"
            program.write_bytes(b"import helper")
            helper.write_bytes(b"x = 1")
            manifest = folder / "seal.json"
            manifest.write_text(
                json.dumps(
                    {
                        "version": "v01",
                        "main": program.name,
                        "files": {program.name: digest(program), helper.name: digest(helper)},
                    }
                )
            )
            record = {"v01": {"base": "", "program_sha": digest(program), "seal": digest(manifest)}}
            self.assertEqual(verify_versions(archive, record), 2)
            helper.write_bytes(b"x = 2")
            with self.assertRaisesRegex(ValueError, "Changed code"):
                verify_versions(archive, record)

    def test_shifted_duration_in_matched_control(self):
        audit = index(records(RECORDS / "audit.csv"), "run")
        motion = index(records(RECORDS / "motion.csv"), "run")
        motion["blind04"]["physics_s"] = motion["full04"]["physics_s"]
        with self.assertRaisesRegex(ValueError, "Wrong duration"):
            verify_controls(RECORDS, audit, motion)

    def test_do_not_substitute_replayed_cameras(self):
        audit = index(records(RECORDS / "audit.csv"), "run")
        motion = index(records(RECORDS / "motion.csv"), "run")
        motion["system03"]["valid_camera_calls"] = "0"
        with self.assertRaisesRegex(ValueError, "Frame count"):
            verify_stages(RECORDS, audit, motion)

    def test_duplicate_key_is_reported(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            index([{"a": 1}, {"a": 1}], "a")

    def test_reject_different_act_input(self):
        audit = index(records(RECORDS / "audit.csv"), "run")
        motion = index(records(RECORDS / "motion.csv"), "run")

        def altered(path):
            rows = records(path)
            if path.name == "matched.csv":
                rows[0]["source"] = "different"
            return rows

        with patch("research.rsi.g2_sim.closed_loop.evaluation.verify.records", side_effect=altered):
            with self.assertRaisesRegex(ValueError, "Unmatched source"):
                verify_pairs(RECORDS, audit, motion)

    def test_reject_leaked_measurement(self):
        d = RECORDS / "decisions/observed"
        observations = [json.loads(q) for q in (d / "observations.jsonl").read_text().splitlines()]
        first = next(q for q in observations if q["step"] == "route_check")
        first["observed"]["lift_test"] = {}
        with patch("research.rsi.g2_sim.closed_loop.evaluation.verify.stream_json", return_value=observations):
            with self.assertRaisesRegex(ValueError, "Future information"):
                verify_decisions(d, index(records(RECORDS / "runs.csv"), "name"), False)


class EntryPointTest(unittest.TestCase):
    def test_manifest_tracks_controller_and_preserves_existing_runs(self):
        from research.rsi.g2_sim.closed_loop.simulation.session import write_manifest

        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(Path(tmp), "S03-T06", name="check", gpu=0)
            settings.output.mkdir(parents=True)
            fingerprint = write_manifest(settings)
            data = json.loads((settings.output / "manifest.json").read_bytes())
            self.assertEqual(data["program_hash"], fingerprint)
            self.assertEqual(data["task"], "S03-T06")
            self.assertIn("policy/decision.py", data["files"])
            self.assertIn("simulation/scene.py", data["files"])
            self.assertNotIn(tmp, json.dumps(data))
            with self.assertRaises(FileExistsError):
                write_manifest(settings)

    def test_invalid_run_cannot_escape_workspace(self):
        for name in ("../runs", "a/b", "", "_", ".."):
            with self.assertRaises(ValueError):
                Settings(Path.cwd(), "S01-T08", name=name, gpu=0)
        with self.assertRaises(ValueError):
            Settings(Path.cwd(), "S01-T08", name="demo")
        with self.assertRaises(ValueError):
            Settings(Path.cwd(), "S09-T00")

    def test_inspection_creates_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(["inspect", "--task", "S01-T08", "--workspace", directory]), 1)
            self.assertFalse(list(Path(directory).iterdir()))
