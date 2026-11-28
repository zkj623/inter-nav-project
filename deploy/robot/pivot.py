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
    """Withdraw from initial clearance overlap before turning on the unchanged map."""

    def __init__(self, planner, boxes, xy, heading):
        self.body = _padded_body(planner)
        self.origin = _body_polygon(self.body, xy, heading)
        self.cells = {}
        self.margin_cells = set()
        physical = _body_polygon(self.body, xy, heading, -PIVOT_CLEARANCE_M)
        mapped_obstacle = getattr(planner, 'mapped_pivot_obstacle', None)
        offsets = _blocked_centers(planner, boxes, xy, self.body[3])
        if offsets is None:
            return
        half = planner.resolution / 2
        corners = half * np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
        for center in xy + offsets:
            cell = planner.cell(center)
            square = (center + corners).astype(np.float32)
            if not planner.valid_cell(cell) or cv2.intersectConvexConvex(self.origin, square)[0] <= 0.:
                continue
            if not planner.unknown_with_no_returns(cell):
                if (mapped_obstacle is None or not mapped_obstacle(cell)
                        or cv2.intersectConvexConvex(physical, square)[0] > 0.):
                    continue
                self.margin_cells.add(cell)
            self.cells[cell] = square

    def view(self, planner):
        # These cells are checked against the continuous sweep in permits().
        # A new hit in an initially unknown cell still cancels the withdrawal.
        view = copy(planner)
        view.free = planner.free.copy()
        for cell in self.cells:
            allowed = (planner.mapped_pivot_obstacle(cell) if cell in self.margin_cells
                       else planner.unknown_with_no_returns(cell))
            if allowed:
                view.free[cell] = True
        return view

    def permits(self, xy, heading, target, drift, executing):
        # At selection the whole padded sweep must withdraw or slide along
        # the original contact. In feedback, allow the actual body to use its
        # reserved 2.5 cm for gait sway inside that same initial envelope.
        def sweep_with_margin(extra):
            body = _body_polygon(self.body, xy, heading, extra)
            return cv2.convexHull(np.vstack((body, body + (target-xy).astype(np.float32))))

        drift_padding = math.sqrt(2)*drift
        physical = sweep_with_margin(drift_padding - PIVOT_CLEARANCE_M) if executing or self.margin_cells else None
        sweep = physical if executing else sweep_with_margin(drift_padding)
        for cell, square in self.cells.items():
            area, intersection = cv2.intersectConvexConvex(sweep, square)
            if cell in self.margin_cells and cv2.intersectConvexConvex(physical, square)[0] > 0.:
                return False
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
    body = _padded_body(planner)
    yaw_span = abs(yaw_rate) * horizon
    drift = (body[3] + np.linalg.norm(travel)) * yaw_span
    if _shift_clear(planner, boxes, xy, heading, xy + travel, drift, withdrawal, executing=True):
        return True
    if not yaw_span or withdrawal is not None:
        return False

    # During a pure translation the trunk can sway in either yaw direction.
    # Bound every rotated footprint and every partial stopping displacement
    # independently. Their convex sum includes a stride that stops between scans.
    yaw_span = min(yaw_span, math.pi)
    intervals = math.ceil(yaw_span / math.radians(8.))
    angles = np.linspace(-yaw_span, yaw_span, 2*intervals + 1)
    cosines, sines = np.cos(angles), np.sin(angles)
    rotations = np.stack((cosines, -sines, sines, cosines), axis=1).reshape(-1, 2, 2)
    corners = _body_polygon(body, np.zeros(2), heading)
    footprints = (corners @ rotations.transpose(0, 2, 1)).reshape(-1, 2)
    stops = np.vstack(([0., 0.], rotations @ travel))
    points = (footprints[:, None, :] + stops).reshape(-1, 2)
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
    # Cover the arc between sampled corners and between sampled stride ends.
    padding = (body[3] + np.linalg.norm(travel)) * (1 - math.cos(yaw_span / (2*intervals))) + 1e-6
    cells = _blocked_centers(planner, boxes, xy, np.max(abs(hull), axis=0) + padding)
    if cells is None:
        return False
    edges = np.roll(hull, -1, axis=0) - hull
    axes = np.vstack((np.eye(2), np.column_stack((-edges[:, 1], edges[:, 0]))))
    bounds = hull @ axes.T
    half_cell = (planner.resolution/2 + padding) * abs(axes).sum(axis=1)
    projected = cells @ axes.T
    overlap = (projected >= bounds.min(axis=0) - half_cell) & (projected <= bounds.max(axis=0) + half_cell)
    return not overlap.all(axis=1).any()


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
            # Accept a landing only if the turn also fits at the edge of the
            # same position tolerance that ends the measured translation.
            landing = min(.02, planner.resolution / 4)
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
        # To turn beside a mapped obstacle the shortest retreat may initially
        # lead away from the route. Unknown floor still requires forward progress.
        crosses_unknown = withdrawal is not None and withdrawal.cells.keys() != withdrawal.margin_cells
        for index in order:
            if not 0 < distance.flat[index] <= radius or (crosses_unknown and progress.flat[index] <= 0):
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
        def can_stop(velocity, yaw_rate):
            return _stopping_sweep_clear(planner, boxes, xy, heading, velocity, yaw_rate,
                                         limiter.linear_acceleration, self.withdrawal)

        if not can_stop(linear[:2], angular[2]) or not can_stop(limiter.measured[:2], limiter.measured[2]):
            return None
        if can_stop(command[:2], angular[2]):
            return command
        # A sway can rule out the next acceleration step while a slower stride
        # towards the station still fits. Check the actual braking command.
        slower = limiter.preview(np.zeros(3), now)
        if slower[2] == 0. and slower[:2] @ command[:2] > 0. and can_stop(slower[:2], angular[2]):
            return slower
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
