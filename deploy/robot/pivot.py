"""Continuous-pose clearance for a Go2 turning in place on its navigation map."""
import math
from copy import copy

import cv2
import numpy as np

from deploy.robot.safety import checked_velocity
from grutopia_extension.interactive_navigation.go2_voronoi_navigation import (
    calibrated_buffer_translation, navigation_footprint_samples)
from grutopia_extension.interactive_navigation.smooth_go2_navigation import smooth_recovery_action


PIVOT_CLEARANCE_M = .025


def _padded_body(planner):
    xx, yy = navigation_footprint_samples(planner, PIVOT_CLEARANCE_M)
    x_min, x_max = xx.min(), xx.max()
    length, width = (x_max - x_min) / 2, np.max(np.abs(yy))
    offset = (x_min + x_max) / 2
    radius = math.hypot(max(-x_min, x_max), width)
    return length, width, offset, radius


def _blocked_centers(planner, boxes, xy, reach):
    """Cell centers relative to xy, including unknown floor and the grid edge."""
    step = planner.resolution
    origin = np.array([axis[0] for axis in planner.limits])
    lo = np.floor((xy - reach - origin) / step).astype(int)
    hi = np.floor((xy + reach - origin) / step).astype(int)
    cols, rows = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1))
    inside = (rows >= 0) & (rows < planner.free.shape[0]) & (cols >= 0) & (cols < planner.free.shape[1])
    blocked = ~inside
    blocked[inside] = ~planner.free[rows[inside], cols[inside]]
    for box in boxes:
        # Include cells touching the fitted box as well as its measured returns.
        mask = planner.box_mask(box, padding=step / math.sqrt(2))
        if mask is None:
            return None
        blocked[inside] |= mask[rows[inside], cols[inside]]
    return origin + (np.column_stack((cols[blocked], rows[blocked])) + .5)*step - xy


def measured_pivot_clear(planner, boxes, position, heading, end_heading, drift_m=0.):
    """Test the padded body against entire blocked cell squares through the turn."""
    length, width, offset, radius = _padded_body(planner)
    sweep = end_heading - heading
    intervals = max(1, math.ceil(abs(sweep) / math.radians(.5)))
    padding = drift_m + 2 * radius * math.sin(abs(sweep) / (4 * intervals))
    cells = _blocked_centers(planner, boxes, np.asarray(position[:2]), radius + padding)
    if cells is None:
        return False
    if not len(cells):
        return True
    dx, dy = cells.T
    angles = np.linspace(heading, end_heading, intervals + 1)[:, None]
    c, s = np.cos(angles), np.sin(angles)
    cell = planner.resolution / 2 + padding
    # Separating axes are world X/Y and the body's forward/lateral axes.
    body_cell = cell * (abs(c) + abs(s))
    overlap = ((abs(dx*c + dy*s - offset) <= length + body_cell)
               & (abs(-dx*s + dy*c) <= width + body_cell)
               & (abs(dx - offset*c) <= cell + length*abs(c) + width*abs(s))
               & (abs(dy - offset*s) <= cell + length*abs(s) + width*abs(c)))
    return not overlap.any()


def measured_translation_clear(planner, boxes, position, heading, target, drift_m=0.):
    """Separating-axis test for the whole fixed-heading translation, including its interior."""
    length, width, offset, radius = _padded_body(planner)
    start = np.asarray(position[:2])
    half_move = (np.asarray(target[:2]) - start) / 2
    cells = _blocked_centers(planner, boxes, start + half_move, radius + abs(half_move) + drift_m)
    if cells is None:
        return False
    forward = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-forward[1], forward[0]])
    # The swept polygon is the padded body plus the translation segment.
    # Test normals of the cell, the body, and the two parallel sides of the sweep.
    axes = np.array([[1., 0.], [0., 1.], forward, left, [-half_move[1], half_move[0]]])
    extent = (length * abs(axes @ forward) + width * abs(axes @ left) + abs(axes @ half_move)
              + (planner.resolution/2 + drift_m) * abs(axes).sum(axis=1))
    overlap = (abs((cells - offset*forward) @ axes.T) <= extent).all(axis=1)
    return not overlap.any()


def _clear_turn_end(planner, boxes, xy, heading, goal, drift_m=0.):
    short = (goal - heading + math.pi) % (2*math.pi) - math.pi
    for sweep in (short, short - math.copysign(2*math.pi, short)):
        if measured_pivot_clear(planner, boxes, xy, heading, heading + sweep, drift_m):
            return heading + sweep
    return None


def _body_polygon(body, xy, heading, extra=0.):
    length, width, offset, _ = body
    length, width = length + extra, width + extra
    c, s = math.cos(heading), math.sin(heading)
    corners = np.array([[offset-length, -width], [offset+length, -width],
                        [offset+length, width], [offset-length, width]])
    return (corners @ np.array([[c, s], [-s, c]]) + xy).astype(np.float32)


class UnderfootWithdrawal:
    """During a translation only, allow the already covered part of an unknown cell."""

    def __init__(self, planner, boxes, xy, heading):
        self.body = _padded_body(planner)
        self.origin = _body_polygon(self.body, xy, heading)
        self.cells = {}
        offsets = _blocked_centers(planner, boxes, xy, self.body[3])
        if offsets is None:
            return
        half = planner.resolution / 2
        corners = half * np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
        for center in xy + offsets:
            cell = planner.cell(center)
            square = (center + corners).astype(np.float32)
            if (planner.valid_cell(cell) and planner.unknown_with_no_returns(cell)
                    and cv2.intersectConvexConvex(self.origin, square)[0] > 0.):
                self.cells[cell] = square

    def view(self, planner):
        # Never modify the route or pivot map. Fresh hits and tracked boxes
        # still block the sweep, including hits at the original contact.
        view = copy(planner)
        view.free = planner.free.copy()
        for cell in self.cells:
            if planner.unknown_with_no_returns(cell):
                view.free[cell] = True
        return view

    def permits(self, xy, heading, target, drift, executing):
        # At selection the whole padded sweep must withdraw or slide along
        # the original contact. In feedback, allow the actual body to use its
        # reserved 2.5 cm for gait sway inside that same initial envelope.
        extra = math.sqrt(2)*drift - (PIVOT_CLEARANCE_M if executing else 0.)
        body = _body_polygon(self.body, xy, heading, extra)
        sweep = cv2.convexHull(np.vstack((body, body + (target-xy).astype(np.float32))))
        for square in self.cells.values():
            area, intersection = cv2.intersectConvexConvex(sweep, square)
            if area > 0. and any(cv2.pointPolygonTest(self.origin, tuple(map(float, vertex)), True) < -2e-6
                                 for vertex in intersection.reshape(-1, 2)):
                return False
        return True


def _shift_clear(planner, boxes, xy, heading, target, drift, withdrawal, *, executing=False):
    return (measured_translation_clear(planner, boxes, xy, heading, target, drift)
            and (withdrawal is None or withdrawal.permits(xy, heading, target, drift, executing)))


def _stopping_sweep_clear(planner, boxes, xy, heading, velocity, yaw_rate, acceleration, withdrawal=None):
    speed = np.linalg.norm(velocity)
    horizon = .60 + speed / (2 * acceleration)
    c, s = math.cos(heading), math.sin(heading)
    travel = np.array([[c, -s], [s, c]]) @ velocity * horizon
    radius = _padded_body(planner)[3]
    drift = (radius + np.linalg.norm(travel)) * abs(yaw_rate) * horizon
    return _shift_clear(planner, boxes, xy, heading, xy + travel, drift, withdrawal, executing=True)


class MeasuredPivotShift:
    def __init__(self, target, goal_heading, withdrawal=None):
        self.target, self.goal_heading = target, goal_heading
        self.withdrawal = withdrawal
        self.phase = 'shift_initial_stop'
        self.turn_end = None

    @classmethod
    def find(cls, planner, boxes, xy, heading, goal, preferred=None, *, limiter):
        if getattr(planner, 'before_turn_search', None):
            planner.before_turn_search('local_turn_search')
        withdrawal = None
        motion = planner
        if not measured_pivot_clear(planner, boxes, xy, heading, heading):
            if not hasattr(planner, 'unknown_with_no_returns'):
                return None
            withdrawal = UnderfootWithdrawal(planner, boxes, xy, heading)
            motion = withdrawal.view(planner)
            if not withdrawal.cells or not measured_pivot_clear(motion, boxes, xy, heading, heading):
                return None

        def reachable(target):
            if not _shift_clear(motion, boxes, xy, heading, target, 0., withdrawal):
                return False
            request = calibrated_buffer_translation(motion, boxes, xy, heading, target)
            if request is None:
                return False
            stride = checked_velocity(request, limiter.limits)
            landing = .02 if withdrawal is not None else 0.
            return (_stopping_sweep_clear(motion, boxes, xy, heading, stride[:2], 0., limiter.linear_acceleration, withdrawal)
                    and _clear_turn_end(planner, boxes, target, heading, goal, landing) is not None)

        if preferred is not None and reachable(preferred):
            return cls(preferred, goal, withdrawal)
        # The existing buffer exit searches one metre. A long body may have
        # to clear its entire footprint before it can turn around.
        radius = 1. if withdrawal is not None else .8
        step = planner.resolution / 2
        n = math.floor(radius / step)
        offsets = np.arange(-n, n+1) * step
        fwd, left = np.meshgrid(offsets, offsets)
        distance = np.hypot(fwd, left)
        forward = np.array([math.cos(heading), math.sin(heading)])
        lateral = np.array([-forward[1], forward[0]])
        progress = fwd*math.cos(goal-heading) + left*math.sin(goal-heading)
        order = np.lexsort((-progress.ravel(), distance.ravel()))
        for index in order:
            if not 0 < distance.flat[index] <= radius or (withdrawal is not None and progress.flat[index] <= 0):
                continue
            target = xy + fwd.flat[index]*forward + left.flat[index]*lateral
            if reachable(target):
                return cls(target, goal, withdrawal)
        return None

    def _stride(self, xy, heading, planner, boxes, limiter, now):
        request = calibrated_buffer_translation(planner, boxes, xy, heading, self.target)
        if request is None:
            return None
        action = smooth_recovery_action({'move_by_speed': request}, xy, heading, planner,
                                        boxes, limiter, now, directional_translation=True)
        if limiter.recovery_diagnostic.get('sweep_safe') is False:
            return None
        command = np.asarray(action['move_by_speed'])
        _, linear, angular, _, _ = limiter.body_state
        sweeps = ((command[:2], angular[2]), (linear[:2], angular[2]), (limiter.measured[:2], limiter.measured[2]))
        if all(_stopping_sweep_clear(planner, boxes, xy, heading, velocity, yaw_rate, limiter.linear_acceleration, self.withdrawal)
               for velocity, yaw_rate in sweeps):
            return command
        return None

    def update(self, xy, heading, planner, boxes, limiter, now):
        distance = np.linalg.norm(self.target - xy)
        tolerance = min(.02, planner.resolution / 4)
        body = limiter.body_state
        command = np.zeros(3)
        motion = self.withdrawal.view(planner) if self.withdrawal is not None else planner
        clear = _shift_clear(motion, boxes, xy, heading, self.target, 0., self.withdrawal, executing=True)
        if clear and body is not None:
            if self.phase == 'shift_move':
                stride = self._stride(xy, heading, motion, boxes, limiter, now) if distance > tolerance else None
                if stride is None:
                    # A closing stride needs a measured stop. Recheck the full
                    # turn at the landing even if the gait stopped short.
                    self.phase = 'shift_final_stop'
                else:
                    command = stride
            elif limiter.recovery_gate.leave_recovery(limiter.measured, now, body_state=body, command=limiter.command):
                if self.phase == 'shift_initial_stop':
                    self.phase = 'shift_move'
                else:
                    self.turn_end = _clear_turn_end(planner, boxes, xy, heading, self.goal_heading)
                    clear = self.turn_end is not None
        return command, dict(measured_turn_shift=True, underfoot_withdrawal=self.withdrawal is not None, staging_phase=self.phase,
                             target=self.target.tolist(), stage_error_m=float(distance),
                             body_motion_safe=bool(clear), needs_replan=not clear)
