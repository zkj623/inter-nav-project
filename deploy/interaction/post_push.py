"""Odometry targets for withdrawing along a completed, straight field push."""
import math

import numpy as np

from grutopia_extension.interactive_navigation.go2_voronoi_navigation import (
    BodySweepMap, body_translation_recovery_clear, navigation_footprint_samples)
from deploy.interaction.motion import SdkNavigationMotion


class PostPushRetreat:
    step_m = .20
    arrival_m = .015

    def __init__(self, push, stopped_at, profile, command_ttl_s):
        self.origin = push.origin.copy()
        self.forward = push.forward.copy()
        self.scan_after = stopped_at
        self.motion = SdkNavigationMotion(profile)
        self.command_ttl_s = command_ttl_s
        self.allow_step = True

    def begin_step(self, xy, now):
        back = self.origin - xy
        distance = float(np.linalg.norm(back))
        # A turn, lateral drift or rebound past the original station cannot
        # authorize a new reverse path across the room.
        if distance <= self.arrival_m or -(back @ self.forward) < .95 * distance:
            return False
        self.direction = back / distance
        self.target = xy + self.direction * min(distance, self.step_m)
        self.deadline = now + self.motion.profile.stall_seconds
        return True

    def within_origin(self, xy, heading, velocity, *, measured=False):
        c, s = math.cos(heading), math.sin(heading)
        vx, vy = velocity[:2]
        world = np.array([c*vx-s*vy, s*vx+c*vy])
        reverse = -float(world @ self.forward)
        if reverse <= 1e-8:
            return True
        profile = self.motion.profile
        reaction_s = 0. if measured else self.command_ttl_s
        coast = reverse * (reaction_s + profile.translation_stop_seconds
                           + np.linalg.norm(world) / (2 * profile.linear_acceleration_mps2))
        return coast <= (xy - self.origin) @ self.forward

    def command(self, xy, heading, planner, boxes, limiter, now, hit, free):
        """Return a checked reverse command or the reason to stop this step."""
        delta = self.target - xy
        remaining = float(delta @ self.direction)
        if remaining <= self.arrival_m:
            return None, 'at_target'
        if now >= self.deadline:
            return None, 'retreat_timeout'
        c, s = math.cos(heading), math.sin(heading)
        body_direction = np.array([[c, s], [-s, c]]) @ self.direction
        if body_direction[0] > -.95 or np.linalg.norm(delta - remaining*self.direction) > .05:
            return None, 'push_line_lost'
        profile = self.motion.profile
        swept = BodySweepMap(planner, boxes)
        if swept.raw is None:
            return None, 'rear_blocked'
        swept.raw &= ~hit
        # Verify the entire remaining step on each new scan. The initial nose
        # overlap may shrink, but backing into new or unseen geometry is blocked.
        end = xy + remaining * self.direction
        if not body_translation_recovery_clear(planner, boxes, xy, heading, end, sweep=swept):
            return None, 'rear_blocked'
        # A previously surveyed corridor alone cannot confirm rear visibility.
        # Require a current free-space ray at the back edge of the landing footprint.
        xx, yy = navigation_footprint_samples(planner)
        rear_y = yy[xx == xx.min()]
        rear_edge = end + np.column_stack((c*xx.min()-s*rear_y, s*xx.min()+c*rear_y))
        if not any(planner.valid_cell(cell) and free[cell] for cell in map(planner.cell, rear_edge)):
            return None, 'rear_unobserved'
        # Limit speed before the target so the writer interval and braking fit.
        horizon = (self.command_ttl_s + profile.translation_stop_seconds
                   + profile.reverse_mps / (2 * profile.linear_acceleration_mps2))
        speed = min(profile.reverse_mps, remaining / horizon)
        request = np.r_[speed * body_direction, 0.]
        command, clear = self.motion.checked_contact_command(
            request, xy, heading, planner, boxes, limiter, now, sweep=swept)
        if not clear or not self.within_origin(xy, heading, command):
            return None, 'rear_blocked'
        if not self.within_origin(xy, heading, limiter.measured, measured=True):
            return None, 'origin_braking'
        return command, None
