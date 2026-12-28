"""CPU numerical regressions. The data-only tests do not require these packages."""

import importlib.util
import json
import math
import unittest

from research.rsi.g2_sim.closed_loop.evaluation.catalog import RECORDS, stream_json

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
HAVE_SCIPY = importlib.util.find_spec("scipy") is not None


@unittest.skipUnless(HAVE_NUMPY, "Install NumPy for sensor replay")
class SensorTest(unittest.TestCase):
    def test_recompute_recorded_decisions(self):
        from research.rsi.g2_sim.closed_loop.__main__ import replay_records

        report = replay_records()
        self.assertEqual(len(report["cases"]), 8)
        self.assertEqual(report["wrist_checks"], 15)
        by_run = {v["run"]: v for v in report["cases"]}
        self.assertEqual(by_run["sysrail04"]["probes"], ("active_weigh", "test_slide", "confirm_slide"))
        self.assertEqual(by_run["system03"]["action"], "carry")
        self.assertEqual(by_run["syspin04"]["action"], "defer")

    def test_one_sided_wrist_evidence_falls_back(self):
        import numpy as np

        from research.rsi.g2_sim.closed_loop.policy.alignment import handoff

        v = next(r for r in json.loads((RECORDS / "wrist.json").read_text()) if r["source"] == "nextn03")
        rays = [dict(status="accepted", observation=r) for r in v["votes"]]
        _, note = handoff([r["estimate"] for r in v["votes"]], np.array(v["anchor_mm"]) * 0.001, rays, v, "agreement")
        self.assertFalse(note["confidence"]["use"])
        self.assertEqual(note["confidence"]["accepted"], 1)
        self.assertAlmostEqual(note["shift_mm"][1], -1.7)

    def test_insufficient_coverage_refuses(self):
        from research.rsi.g2_sim.closed_loop.evaluation.replay import replay

        sample = next(q for q in stream_json(RECORDS / "probes.jsonl") if q["run"] == "system04")
        sample["vertical"]["coverage"][0][0] = 0
        self.assertEqual(replay(sample).action, "defer")

    def test_yaw_and_lag_work_without_scene_labels(self):
        from research.rsi.g2_sim.closed_loop.policy.stability_hint import check

        sample = next(q for q in stream_json(RECORDS / "probes.jsonl") if q["run"] == "system03")
        s = sample["strokes"][0]
        v = check(s["before"], s["after"], [0, 0], sample["yaw_rad"], s["base_m"], s["command_m"], s["contact"])
        self.assertEqual(v["total"], 10)
        self.assertAlmostEqual(v["all_lines"]["lag_mm"], 2.246081, places=5)

    def test_swept_square_includes_tangent_and_thin_intersections(self):
        import numpy as np

        from research.rsi.g2_sim.closed_loop.planning.swept_guard import valid

        cells = np.zeros((1, 2))
        a, b = np.array([-0.02, 0.01]), np.array([-0.01, 0.02])
        self.assertFalse(valid(a, b, cells, 0.0))
        a, b = np.array([-0.1, 0.02]), np.array([0.1, 0.02])
        self.assertTrue(valid(a, b, cells, 0.004))
        self.assertFalse(valid(a, b, cells, 0.006))

    def test_missing_pressure_or_ranges_are_not_lift_evidence(self):
        import numpy as np

        from research.rsi.g2_sim.closed_loop.policy.frozen_observer import relative

        for frames in (np.zeros((1, 49, 6)), np.zeros((1, 50, 6)), np.full((1, 50, 6), np.nan)):
            with self.assertRaises(ValueError):
                relative(frames)


@unittest.skipUnless(HAVE_NUMPY and HAVE_SCIPY, "Install NumPy and SciPy for motion checks")
class MotionTest(unittest.TestCase):
    def test_base_translation_and_reverse(self):
        from research.rsi.g2_sim.closed_loop.simulation.motion import wheel_command

        for velocity in (-0.07, 0.0, 0.07):
            angle, speed = wheel_command((velocity, 0, 0), (0.23, 0.218), 0.0, -1.57, 1.57)
            self.assertAlmostEqual(angle, 0.0)
            self.assertAlmostEqual(speed, velocity / 0.07)
        angle, speed = wheel_command((0.0, 0.0, 0.0), (0.23, 0.218), 0.1, -math.pi, math.pi)
        self.assertAlmostEqual(angle, 0.1)
        self.assertAlmostEqual(speed, 0.0)

    def test_drive_profiles(self):
        from research.rsi.g2_sim.closed_loop.simulation.scene import gains

        joint = {"effort": 50.0, "mimic": False}
        self.assertEqual(gains("body_joint2", joint, False, True)[2], 300.0)
        self.assertEqual(gains("gripper_l", joint, False, False)[2], 2.0)
        self.assertEqual(gains("wheel", joint, True, False), (0.0, 100.0, 50.0))
        self.assertEqual(gains("follower", {**joint, "mimic": True}, False, False), (0.0, 0.0, 0.0))

    def test_smooth_interpolation_endpoints(self):
        from research.rsi.g2_sim.closed_loop.simulation.motion import d7, s7

        self.assertAlmostEqual(s7(0.0), 0.0)
        self.assertAlmostEqual(s7(1.0), 1.0)
        self.assertAlmostEqual(d7(0.0), 0.0)
        self.assertAlmostEqual(d7(1.0), 0.0)
