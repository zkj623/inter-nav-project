"""Offline contract checks with synthetic numbers only. No assets or GPU needed."""
import unittest

import numpy as np

from .archive import cpu_packet
from .bk_local2 import axis, estimate
from .bk_track import bind, pairwise, supported
from .joint import matrix
from .vote import make
from .yaw import compact


class ReviewTests(unittest.TestCase):

    def test_reordered_detections(self):
        tracks = {"B01": {"xy": [0, 0]}, "B02": {"xy": [1, 0]}}
        detections = [{"xy": [1, .01]}, {"xy": [0, .007]}]
        ids, _, conflict = bind(tracks, detections)
        self.assertEqual(ids, {0: "B02", 1: "B01"})
        self.assertFalse(conflict)

    def test_many_to_one(self):
        tracks = {"B01": {"xy": [0, 0]}, "B02": {"xy": [.1, 0]}}
        ids, _, conflicts = bind(tracks, [{"xy": [.05, 0]}])
        self.assertEqual(ids, {})
        self.assertTrue(conflicts)

    def test_optical_evidence_and_cad_limits(self):
        record = dict(accepted=False,
                      rgb={"corroboration": []},
                      views={
                          "v00": {},
                          "v01": {}
                      },
                      rescan_reasons=["no_rgb_corroboration"],
                      multi=dict(asset="basket_woven", point_count=350, fit_m=.005, margin_m=.008))
        self.assertTrue(supported(record))
        record["multi"]["point_count"] = 349
        self.assertFalse(supported(record))
        record["multi"]["point_count"] = 350
        record["rescan_reasons"].append("unstable_pose")
        self.assertFalse(supported(record))

    def test_exchangeable_handles(self):
        hands = np.array([[.12, 0, .4], [-.12, 0, .4]])
        poses = [hands @ rot.T for rot in matrix(np.array([0., 180.]))]
        direct, swapped = pairwise(np.stack(poses))
        self.assertAlmostEqual(direct, 240.)
        self.assertAlmostEqual(swapped, 0.)
        self.assertEqual(axis(180.), 0.)
        self.assertEqual(axis(90.), 90.)

    def test_unobservable_rotation(self):
        record = dict(asset="basket_woven",
                      mesh_hash="mesh",
                      object_id="B01",
                      confirmed=True,
                      used_views=["v00", "v01"],
                      xyz_m=[0, 0, 0],
                      primary_deg=15.,
                      hypotheses=[15.],
                      decision="stable_skip",
                      physical_execution_authorized=False)
        meta = dict(asset="basket_woven", sha256="mesh", order=2, period_deg=180.)
        answer = make(record, meta)
        self.assertEqual(answer["hypotheses"], [15., 195.])
        self.assertFalse(answer["physical_execution_authorized"])

    def test_disjoint_pixel_splits(self):
        packet = [(np.zeros(3), np.ones((101, 3)), np.arange(101), np.arange(101))]
        fit = set(compact(packet, 0, 101)[2])
        held = set(compact(packet, 1, 101)[2])
        self.assertFalse(fit & held)
        self.assertEqual(len(fit | held), 101)

    def test_reject_identical_depth_files(self):
        result = estimate(["v00.npz", "./v00.npz"], [0., 0.], "basket_woven", 0.)
        self.assertFalse(result["accepted"])

    def test_missing_inventory(self):
        with self.assertRaisesRegex(ValueError, "Incomplete inventory"):
            cpu_packet(dict(tracks={}, complete=False, physical_execution_authorized=False))


if __name__ == "__main__":
    unittest.main()
