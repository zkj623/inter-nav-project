"""Align-then-push primitives for the field box ("对齐即直推").

The legacy first-push pipeline re-verifies the box after every stop (fresh
scan of the face, lid centering, landing re-checks, stopped-pose standoff
checks) and checks every alignment command against the predicted body sweep.
On the real Go2 that produced three failure modes:

* turns that never finish: the sweep check zeroes the yaw request near a
  wall, or a tight 6-7 degree band makes the turn brake/settle/re-turn forever;
* sidesteps that never move: a collision-limited lateral request falls below
  the speed where Go2 lifts its feet, so it only sways;
* endless face re-selection: any failed re-check after alignment rejects the
  face and starts over.

These controllers do one thing each, with a measured settle, a wide
acceptance band and a hard timeout. They never zero a command because of a
predicted collision; the caller decides whether to check the map at all.
"""
from __future__ import annotations

import math

import numpy as np

from deploy.robot.localization import rotation
from grutopia_extension.interactive_navigation.go2_interaction_motion import MeasuredStopGate

# Pure lateral strides are held by the SDK writer without re-ramping (see
# CommandGuard). The legacy lease is 0.16 s, barely one 10 Hz control period:
# any jitter drops the output to zero between strides and the gait never
# lifts off. Direct sidesteps use a lease that survives one late cycle.
DIRECT_SIDESTEP_SECONDS = .30


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def face_frame(box, direction):
    """Outward face normal along the push, its in-face axis, depth and width."""
    axes = rotation(box.orientation)[:2, :2]
    alignment = np.asarray(direction, float) @ axes
    axis = int(np.argmax(abs(alignment)))
    normal = axes[:, axis] * np.sign(alignment[axis])
    across = np.array([-normal[1], normal[0]])
    return normal, across, float(box.local_dimensions[axis]), float(box.local_dimensions[1 - axis])


def nose_landing(box, direction, position, heading, nose_offset):
    """Gap from the nose to the selected face along the heading, and where it lands.

    Returns ``(gap, landing, half_width, across)``: ``landing`` is the signed
    offset of the impact point from the face centre along ``across``; moving
    the robot by ``s * across`` changes it by ``s``. ``gap`` is ``inf`` when
    the robot does not face the box.
    """
    normal, across, depth, width = face_frame(box, direction)
    forward = np.array([math.cos(heading), math.sin(heading)])
    nose = np.asarray(position[:2], float) + nose_offset * forward
    toward = float(forward @ normal)
    if toward <= 1e-6:
        return math.inf, math.inf, width / 2, across
    delta = np.asarray(box.xy, float) - nose
    gap = (float(delta @ normal) - depth / 2) / toward
    landing = float((max(0., gap) * forward - delta) @ across)
    return gap, landing, width / 2, across


class DirectTurn:
    """Turn in place: proportional yaw with a floor, brake early, settle, repeat.

    Go2 hardly turns below ~0.5 rad/s and keeps rotating for a while after a
    zero request, so the controller brakes when the predicted coast would
    reach the aiming band, waits for a measured stop and accepts any heading
    inside the (wider) settled band.
    """

    def __init__(self, goal_heading, settings, profile, now):
        self.goal = float(goal_heading)
        self.aim = math.radians(settings['yaw_tolerance_deg'])
        self.accept = math.radians(settings['settled_yaw_tolerance_deg'])
        self.min_rate = min(settings['min_yaw_rps'], profile.max_yaw_rps)
        self.max_rate = profile.max_yaw_rps
        self.coast_seconds = profile.yaw_stop_seconds / 2
        self.timeout = settings['turn_timeout_s']
        self.started = now
        self.braking = False
        self.cycles = 0
        self.stop = MeasuredStopGate(profile.settle_seconds)

    def update(self, heading, yaw_rate, position, linear, angular, tilt, now):
        """Return ``(command, status, detail)``; status is None, 'done' or 'timeout'."""
        error = wrap(self.goal - heading)
        detail = dict(heading_error_rad=error, turn_cycles=self.cycles, braking=self.braking,
                      elapsed_s=now - self.started)
        if now - self.started >= self.timeout:
            # Out of time: a heading roughly at the face still gets its push.
            return np.zeros(3), ('done' if abs(error) <= 1.5 * self.accept else 'timeout'), detail
        if self.braking:
            if self.stop.update(position, linear, angular, tilt, now):
                if abs(error) <= self.accept:
                    return np.zeros(3), 'done', detail
                self.braking = False
                self.cycles += 1
            else:
                return np.zeros(3), None, detail
        toward = max(0., math.copysign(1., error) * float(yaw_rate))
        # Brake once the predicted coast ends near the middle of the aiming band.
        if abs(error) - toward * self.coast_seconds <= self.aim / 2 or (abs(error) <= self.aim and toward < .05):
            self.braking = True
            self.stop.reset()
            return np.zeros(3), None, detail
        rate = float(np.clip(2. * abs(error), self.min_rate, self.max_rate))
        return np.array([0., 0., math.copysign(rate, error)]), None, detail


class DirectSidestep:
    """Pure lateral stride at a fixed, gait-effective speed over a measured distance."""

    def __init__(self, shift, across, position, heading, settings, profile, now):
        self.axis = np.asarray(across, float) * math.copysign(1., shift)
        self.distance = abs(float(shift))
        self.origin = np.asarray(position[:2], float).copy()
        # Lateral stride in the body frame; the heading was just aligned.
        body = np.array([math.cos(heading) * self.axis[0] + math.sin(heading) * self.axis[1],
                         -math.sin(heading) * self.axis[0] + math.cos(heading) * self.axis[1]])
        self.command = np.array([0., math.copysign(settings['lateral_speed_mps'], body[1]), 0.])
        self.coast_seconds = profile.translation_stop_seconds / 2
        self.timeout = 2. + 3. * self.distance / settings['lateral_speed_mps']
        self.started = now
        self.braking = False
        self.stop = MeasuredStopGate(profile.settle_seconds)

    def moved(self, position):
        return float((np.asarray(position[:2], float) - self.origin) @ self.axis)

    def update(self, position, heading, linear, angular, tilt, now):
        """Return ``(command, done, detail)``."""
        moved = self.moved(position)
        c, s = math.cos(heading), math.sin(heading)
        world = np.array([c * linear[0] - s * linear[1], s * linear[0] + c * linear[1]])
        closing = max(0., float(world @ self.axis))
        remaining = self.distance - moved
        detail = dict(sidestep_target_m=self.distance, sidestep_moved_m=moved, closing_mps=closing,
                      braking=self.braking, elapsed_s=now - self.started)
        if not self.braking and (remaining <= max(.015, closing * self.coast_seconds)
                                 or now - self.started >= self.timeout):
            self.braking = True
            self.stop.reset()
        if self.braking:
            return np.zeros(3), self.stop.update(position, linear, angular, tilt, now), detail
        return self.command.copy(), False, detail
