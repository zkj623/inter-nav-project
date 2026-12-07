import unittest
import numpy as np
from grutopia_extension.interactive_navigation.go2_contact_control import (
    ContactAlignmentGate, contact_axis_delta, contact_braking_required,
    contact_centering_velocity, contact_pose_ready)


class ContactControlTests(unittest.TestCase):
    def test_centering_velocity_uses_the_selected_world_axis(self):
        # Automatic selection corrects lateral drift before advancing to the box.
        for delta, direction, axis, expected in (
            ((-.40, -.04), (-1, 0), None, (0, -.35)),
            ((-.20, -.02), (-1, 0), None, (-.25, 0)),
            ((.20, 0), (-1, 0), None, (.35, 0)),
            ((-.05, .20), (0, 1), None, (-.35, 0)),
            ((.20, .05), (1, 0), 'longitudinal', (.25, 0)),
            ((.20, .05), (1, 0), 'lateral', (0, .35)),
        ):
            with self.subTest(delta=delta, direction=direction, axis=axis):
                velocity = contact_centering_velocity(delta, direction, .25, axis=axis)
                np.testing.assert_allclose(velocity, expected)

    def test_braking_starts_before_the_old_half_second_threshold(self):
        self.assertTrue(contact_braking_required((-.18,0),(-.20,0)))
        self.assertFalse(contact_braking_required((-.18,0),(.20,0)))
        self.assertFalse(contact_braking_required((-.18,0),(0,0)))

    def test_safe_interval_accepts_the_original_standoff_after_braking(self):
        self.assertTrue(contact_pose_ready((4.316,0),np.pi,(3.3,0),(.85,.65,.7),(-1,0),.40,.08))
        self.assertFalse(contact_pose_ready((4.12,0),np.pi,(3.3,0),(.85,.65,.7),(-1,0),.40,.08))
        self.assertFalse(contact_pose_ready((4.316,.10),np.pi,(3.3,0),(.85,.65,.7),(-1,0),.40,.08))

    def test_forward_standoff_error_cannot_hide_lateral_stopping_distance(self):
        delta=np.array([.20,.06]);velocity=np.array([0.,.20])
        self.assertFalse(contact_braking_required(delta,velocity,horizon=.4))
        self.assertTrue(contact_braking_required(contact_axis_delta(delta,[1,0],'lateral'),velocity,horizon=.4))

    def test_settle_waits_for_motion_but_does_not_interrupt_an_active_correction(self):
        gate=ContactAlignmentGate()
        self.assertTrue(gate.settling_required('lateral',0,measured_speed=.3))
        self.assertTrue(gate.settling_required('lateral',101,measured_speed=.15))
        self.assertFalse(gate.settling_required('lateral',120,measured_speed=.02))
        self.assertFalse(gate.settling_required('lateral',121,measured_speed=.3))
        self.assertTrue(gate.settling_required('yaw',122,measured_speed=.3))


if __name__=='__main__':unittest.main()
