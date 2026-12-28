"""Tests of control decisions that run without Kit, models or scientific dependencies."""

import json
import math
import unittest
from unittest.mock import Mock, call

from research.rsi.g2_sim.closed_loop.control.pressure_stop import PADS, Squeeze
from research.rsi.g2_sim.closed_loop.evaluation.catalog import RECORDS
from research.rsi.g2_sim.closed_loop.policy.decision import allow_confirmation, decide
from research.rsi.g2_sim.closed_loop.policy.follow_plane import compare
from research.rsi.g2_sim.closed_loop.policy.lift import classify, guarded
from research.rsi.g2_sim.closed_loop.policy.probe_order import choose


def slide_feedback(success=True, contact=1.0, arrived=True):
    return {"success": success, "contact_fraction": contact, "actually_reached": arrived, "forward_m": 0.011}


class SequencingTest(unittest.TestCase):
    def setUp(self):
        self.probes = Mock()
        self.probes.lift.return_value = {"action": "carry"}
        self.probes.slide.return_value = slide_feedback()

    def run_policy(self, first):
        return decide(first, slide=self.probes.slide, lift=self.probes.lift, prepare_slide=self.probes.lower)

    def test_slide_success_stays_on_ground(self):
        result = self.run_policy("lateral")
        self.assertEqual(result.action, "push")
        self.assertTrue(result.at_surface)
        self.assertEqual(self.probes.mock_calls, [call.slide()])

    def test_lag_requests_lift_only_when_supported(self):
        self.probes.slide.return_value = slide_feedback(False, 0.8)
        self.assertEqual(self.run_policy("lateral").action, "carry")
        self.assertEqual(self.probes.mock_calls, [call.slide(), call.lift()])

    def test_a_failed_second_probe_never_loops(self):
        self.probes.slide.return_value = slide_feedback(False)
        self.probes.lift.return_value = {"action": "push_test"}
        self.assertEqual(self.run_policy("lateral").action, "defer")
        self.assertEqual(self.probes.mock_calls, [call.slide(), call.lift()])

    def test_do_not_lift_on_lost_contact_or_incomplete_stroke(self):
        for contact, complete in [(0.79, True), (1.0, False)]:
            self.probes.slide.return_value = slide_feedback(False, contact, complete)
            result = self.run_policy("lateral")
            self.assertEqual(result.action, "defer")
            self.assertTrue(result.at_surface)
        self.probes.lift.assert_not_called()

    def test_limited_lift_repositions_before_ground_test(self):
        self.probes.lift.return_value = {"action": "push_test"}
        result = self.run_policy("lift")
        self.assertEqual(result.action, "push")
        self.assertEqual(self.probes.mock_calls, [call.lift(), call.lower(), call.slide()])

    def test_failed_lift_and_slide_decline(self):
        self.probes.lift.return_value = {"action": "push_test"}
        self.probes.slide.return_value = slide_feedback(False)
        self.assertEqual(self.run_policy("lift").action, "defer")

    def test_lift_alone_can_finish_the_decision(self):
        for action in ("defer", "carry"):
            self.probes.lift.return_value = {"action": action}
            self.assertEqual(self.run_policy("lift").action, action)
        self.probes.slide.assert_not_called()

    def test_reject_invalid_phase_or_verdict(self):
        with self.assertRaises(ValueError):
            self.run_policy("unknown")
        self.probes.lift.return_value = {"action": "push"}
        with self.assertRaises(ValueError):
            self.run_policy("lift")


class GuardTest(unittest.TestCase):
    def test_handle_axis_is_symmetric(self):
        for yaw in (0.0, 180.0, -180.0):
            self.assertEqual(choose([0.4, 0.0], [0.0, 0.0], yaw)["first"], "lateral")
        self.assertEqual(choose([0.4, 0.0], [0.0, 0.0], 90.0)["first"], "lift")
        with self.assertRaises(ValueError):
            choose([0.01, 0.0], [0.0, 0.0], 90.0)

    def test_follower_veto_is_one_way(self):
        for value, original, allow in [
            (0.011, True, True),
            (0.011, False, False),
            (0.010, True, False),
            (None, True, False),
            (math.nan, True, False),
        ]:
            outcome = compare({"forward_m": value, "success": original}, [0.012, 0], [0.35, 0])
            self.assertEqual(outcome["proceed"], allow)
        for vector in ([0.0, 0.0], [0.1, math.inf]):
            with self.assertRaises(ValueError):
                compare({"success": True}, [0.012, 0], vector)

    def test_limited_confirmation_requires_all_conditions(self):
        args = dict(lifted_first=True, limited=True, reached=True, contact=0.8)
        tracking = dict(original_pass=True, proceed=False, lag_m=0.0016, object_along_m=0.008)
        self.assertTrue(allow_confirmation(tracking, **args))
        for key, value in [("lifted_first", False), ("limited", False), ("reached", False), ("contact", 0.79)]:
            self.assertFalse(allow_confirmation(tracking, **{**args, key: value}))
        for key, value in [
            ("lag_m", 0.0015),
            ("lag_m", 0.0041),
            ("lag_m", None),
            ("object_along_m", 0.00799),
            ("original_pass", False),
            ("proceed", True),
        ]:
            self.assertFalse(allow_confirmation({**tracking, key: value}, **args))

    def test_lift_requires_geometry_score_and_an_exit(self):
        self.assertEqual(classify([5.0, 11.0], [7.0, 7.0], 0.5, can_exit=True), ("carry", True))
        for rim, hand, score in [
            ([0.1, 0.1], [10, 10], 0.99),
            ([6, 13], [14, 14], 0.99),
            ([10, 10], [6, 9], 1.0),
            ([10, 10], [11, 11], 0.49),
        ]:
            self.assertEqual(classify(rim, hand, score, can_exit=True)[0], "push_test")
        self.assertEqual(classify([10, 10], [11, 11], 1.0, can_exit=False)[0], "defer")
        self.assertEqual(guarded("carry", 0.64, False)[0], "defer")
        self.assertEqual(guarded("carry", 1.0, True)[0], "defer")

    def test_pressure_window_uses_one_hundred_ms(self):
        monitor = Squeeze()
        for _ in range(11):
            self.assertIsNone(monitor.add({PADS[0]: 20.0 / 120}))
        self.assertIsNotNone(monitor.add({PADS[0]: 20.0 / 120}))
        for _ in range(20):
            self.assertIsNone(monitor.add(dict.fromkeys(PADS, 0.25)))
        with self.assertRaises(ValueError):
            monitor.add({PADS[2]: math.nan})

    def test_measured_pressure_brake(self):
        example = json.loads((RECORDS / "pad_window.json").read_text())
        guard = Squeeze()
        for step, row in enumerate(example["impulses_ns"], start=example["first_step"]):
            event = guard.add(dict(zip(PADS, row, strict=True)))
            if event:
                brake_step = step + 1
                break
        else:
            self.fail("Pressure imbalance was missed")
        self.assertEqual(brake_step, example["expected_brake_step"])
        self.assertAlmostEqual((example["paired_contact_step"] - brake_step) / 120.0, 1.35)
        for value, recorded in zip(event["mean_N"], example["mean_n"], strict=True):
            self.assertAlmostEqual(value, recorded)
