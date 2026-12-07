import unittest

import numpy as np

from grutopia_extension.interactive_navigation import (
    G1_FIRST_PERSON_CLIPPING_RANGE,
    G1_FIRST_PERSON_OFFSET,
    G1_FIRST_PERSON_PITCH_DEGREES,
)
from grutopia_extension.interactive_navigation.visualization import (
    following_camera_world_pose,
)


TABLE_FRONT_X = 5.800057285961181
STANDOFF = (5.68, -2.607, 0.8)


class FirstPersonCameraPlacementTest(unittest.TestCase):
    def test_g1_first_person_camera_looks_forward(self):
        position, orientation = following_camera_world_pose(
            STANDOFF,
            yaw=0.0,
            offset=G1_FIRST_PERSON_OFFSET,
            pitch_degrees=G1_FIRST_PERSON_PITCH_DEGREES,
        )
        look = _forward_axis(orientation)

        self.assertEqual(tuple(G1_FIRST_PERSON_OFFSET), (0.14, 0.0, 0.48))
        self.assertEqual(G1_FIRST_PERSON_PITCH_DEGREES, 3.0)
        self.assertGreater(position[0], TABLE_FRONT_X)
        self.assertGreater(position[2], 1.20)
        self.assertGreater(look[0], 0.95)
        self.assertLess(abs(look[2]), 0.10)

    def test_near_clip_is_below_the_table_standoff(self):
        near, far = G1_FIRST_PERSON_CLIPPING_RANGE

        self.assertLess(near, 0.05)
        self.assertLess(near, TABLE_FRONT_X - STANDOFF[0])
        self.assertGreater(far, 10.0)


def _forward_axis(orientation):
    w, x, y, z = orientation
    return np.array(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
        ]
    )


if __name__ == '__main__':
    unittest.main()
