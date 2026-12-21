"""CPU-only input and decision tests for an unpacked data-volume bundle."""
import sys

sys.dont_write_bytecode = True
import os
import argparse
import unittest
import copy
import demo
import numpy as np
from pathlib import Path
import basket as b

BUNDLE = None


class Check(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if BUNDLE is None:
            cls.clean, cls.fields, cls.seed = demo.sample()
            return
        b.integrity(BUNDLE)
        data = BUNDLE / 'inputs'
        d = data / 'S01'
        cls.clean = b.read(d / 'tracks.json')
        with np.load(d / 'static.npz') as f:
            cls.fields = {k: f[k] for k in f}
        cls.seed = b.read(data / 'seed.json')

    def setUp(self):
        self.data = copy.deepcopy(self.clean)
        self.v = self.data['tracks'][0]

    def admit(self):
        return b.track(self.data, 'S01', self.fields, self.seed)['complete']

    def bad(self):
        with self.assertRaises(ValueError):
            self.admit()

    def test_00_sealed(self):
        self.assertTrue(b.integrity(BUNDLE))

    def test_01_happy(self):
        self.assertTrue(self.admit())

    def test_02_ref(self):
        self.v['parking_position_m'] = [1., 2.]
        self.bad()

    def test_03_robot(self):
        self.data['physical_execution_authorized'] = True
        self.bad()

    def test_04_other_scene(self):
        self.data['scene'] = 'S06'
        self.bad()

    def test_05_near(self):
        self.data['tracks'][1]['xyz_m'] = self.v['xyz_m'][:]
        self.assertFalse(self.admit())

    def test_06_lost(self):
        self.data['tracks'].pop()
        self.assertFalse(self.admit())

    def test_07_actor(self):
        self.v['track'] = 'O03'
        self.bad()

    def test_08_duplicate(self):
        self.v['track'] = self.data['tracks'][1]['track']
        self.bad()

    def test_09_alias(self):
        self.v['asset'] = 'other'
        self.bad()

    def test_10_incomplete(self):
        self.v['used_views'] = self.v['used_views'][:1]
        self.assertFalse(self.admit())

    def test_11_view_inflation(self):
        self.v['used_views'] *= 2
        self.bad()

    def test_12_signal(self):
        self.v['evidence'] = []
        self.assertFalse(self.admit())

    def test_13_missing(self):
        self.v['xyz_m'][0] = float('nan')
        self.bad()

    def test_14_cad(self):
        self.v.update(evidence=['cad_multiview'],
                      model_margin_mm=7.999,
                      validation_mm=1.,
                      support_points=500)
        self.assertFalse(self.admit())

    def test_15_cad_missing(self):
        self.v.update(evidence=['cad_multiview'],
                      model_margin_mm=20.,
                      validation_mm=None,
                      support_points=500)
        self.assertFalse(self.admit())

    def test_16_cad_equal(self):
        self.v.update(evidence=['cad_multiview'],
                      model_margin_mm=8.,
                      validation_mm=1.,
                      support_points=350)
        self.assertTrue(self.admit())

    def test_17_cad_weak(self):
        self.v.update(evidence=['cad_multiview'],
                      model_margin_mm=10.,
                      validation_mm=.5,
                      support_points=349)
        self.assertFalse(self.admit())

    def test_18_angle(self):
        self.v['headings_deg'] = [1., 91.]
        self.assertFalse(self.admit())

    def test_19_xy(self):
        self.v['xyz_m'][1] = -1.e6
        self.assertFalse(self.admit())

    def test_20_units(self):
        self.data['frame'] = 'mm'
        self.bad()

    def test_21_mirror(self):
        self.v['headings_deg'] = [0., 180.]
        r = b.track(self.data, 'S01', self.fields, self.seed)
        self.assertNotEqual(r['tracks'][self.v['track']]['status'], 'ordered_review')

    def test_22_fit(self):
        self.v['fit_mm'] = 6.
        self.assertFalse(self.admit())

    def test_23_z(self):
        self.v['xyz_m'][2] = .4
        self.assertFalse(self.admit())

    def test_24_dir(self):
        with self.assertRaises(ValueError):
            b.guard_dir(b.HERE / 'tasks')

    def test_25_invalid_storage(self):
        with self.assertRaises(ValueError):
            b.guard_dir(
                (Path('/') if os.name == 'posix' else Path(os.environ['SystemDrive'] + '/')) /
                'do_not_create')

    def test_26_map_boundary(self):
        self.assertFalse(b.bk_space.valid(np.ones((3, 3), bool), [(-1, 1), (0, 1)]))

    def test_27_missing_hands(self):
        self.v['headings_deg'] = []
        self.bad()

    def test_28_zero(self):
        self.data['tracks'] = []
        self.assertFalse(self.admit())

    def test_29_other_hand(self):
        self.v['authorized'] = True
        self.bad()

    def test_30_unknown_code(self):
        self.v['evidence'] = ['guessed']
        self.bad()

    def test_31_pseudorgb(self):
        self.v['evidence'] = ['clip', 'cad_multiview']
        self.bad()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description='Check the public fixture or the pinned S01 records')
    cli.add_argument('--bundle', type=Path, help='Sealed CPU data package root')
    args = cli.parse_args()
    BUNDLE = args.bundle
    unittest.main(argv=[sys.argv[0]], verbosity=1)
