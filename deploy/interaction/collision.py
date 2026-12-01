"""Contact checks from measured rays, independent of movable-object map masks.

The ordinary mapper deliberately owns whole object envelopes. This second,
small evidence grid never erases those envelopes when objects move. Walking
requires observed space. In the fixed short-end trial, the box may slide into
unobserved cells while measured obstacles and the field boundary remain blocking.
"""
from copy import copy
from dataclasses import replace
import math
import numpy as np
from scipy.spatial import cKDTree

from grutopia_extension.interactive_navigation.mapping import OccupancyGridMap
from grutopia_extension.interactive_navigation.online_lidar_evidence import height_above_ground
from grutopia_extension.interactive_navigation.go2_voronoi_navigation import body_motion_clear


def box_sweep_space(planner, observed_free):
    field_space = getattr(planner, 'field_box_sweep_free', None)
    return observed_free if field_space is None else field_space(observed_free)


class ContactCollisionChecker:
    def __init__(self, config, planner, profile, world_boundary=None):
        self.config, self.planner, self.profile = config, planner, profile
        self.world_boundary = world_boundary
        self.evidence = OccupancyGridMap(replace(config, sticky_free_scale=1.))
        self.interior = (world_boundary.interior_mask(config, self.evidence.observed.shape)
                         if world_boundary is not None else None)
        self.last_scan = None
        self.points = np.empty((0, 3))
        self.ground_plane = None
        self.top_returns = {}
        self.diagnostic = {'clear': False, 'reason': 'no_contact_scan'}
        self.update_grid_coordinates()

    def update_grid_coordinates(self):
        planner = self.planner
        rows, cols = np.indices(self.evidence.observed.shape)
        self.xy = np.stack((planner.limits[0][0]+(cols+.5)*planner.resolution,
                            planner.limits[1][0]+(rows+.5)*planner.resolution), axis=-1)

    def update(self, observation, layers):
        scan = observation.get('sensors', {}).get('lidar', {}).get('physics_step')
        if scan is None or layers.last_scan != scan:
            return
        # Replace the cloud, lid and identity together. A fit can also arrive
        # on a repeated delivery of the same cloud, without tracing rays twice.
        top = getattr(layers, 'top_returns', {})
        if scan == self.last_scan and len(self.points):
            self.top_returns = top
            return
        self.last_scan, self.points, self.top_returns = scan, np.empty((0, 3)), {}
        lidar = layers.filter_robot_returns(observation)['sensors']['lidar']
        points = np.asarray(lidar.get('pointcloud', []), float)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            return
        # The mapper has already traced these exact rays before masking object
        # ownership. Reuse them; tracing a large scan twice stalls the control loop.
        hit = getattr(layers, 'measured_hit', None)
        measured_free = getattr(layers, 'measured_free', None)
        if hit is None or measured_free is None:
            return
        free = measured_free & ~hit
        # Registered surface returns are checked against the actual boxes and
        # current raw cloud on every command. Accumulating them as fixed walls
        # leaves a ghost corner in front of the feet as the short end moves.
        for _, owned in getattr(self.planner, 'measured_box_cells', {}).values():
            hit = hit & ~owned
        self.evidence.log_odds[hit] += self.config.occupied_update
        self.evidence.log_odds[free] -= self.config.free_update
        np.clip(self.evidence.log_odds, -4., 4., out=self.evidence.log_odds)
        self.evidence.observed[hit | free] = True
        self.points, self.top_returns = points.copy(), top
        self.ground_plane = layers.local_ground.plane

    @staticmethod
    def _geometry(box):
        if box.local_dimensions is None or box.orientation is None or box.center_z is None:
            raise ValueError('contact_requires_full_box_geometry')
        dimensions = np.asarray(box.local_dimensions, float)
        q = np.asarray(box.orientation, float)
        if dimensions.shape != (3,) or q.shape != (4,) or not np.isfinite([*dimensions, *q, box.center_z]).all():
            raise ValueError('invalid_contact_box_geometry')
        w, x, y, z = q/np.linalg.norm(q)
        if abs(x)+abs(y) > .05:
            raise ValueError('contact_box_not_upright')
        yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        c, s = math.cos(yaw), math.sin(yaw)
        return dimensions, np.array([[c, -s], [s, c]])

    def _mask(self, center, dimensions, rotation, margin=0.):
        local = (self.xy-np.asarray(center)) @ rotation
        # Cover cell centers and their half-diagonal, not just grid nodes.
        padding = margin+self.planner.resolution/math.sqrt(2)
        return (np.abs(local) <= dimensions[:2]/2+padding).all(axis=-1)

    def _point_mask(self, points):
        result = np.zeros_like(self.evidence.observed)
        if not len(points):
            return result
        col = np.floor((points[:, 0]-self.planner.limits[0][0])/self.planner.resolution).astype(int)
        row = np.floor((points[:, 1]-self.planner.limits[1][0])/self.planner.resolution).astype(int)
        valid = (row >= 0) & (row < result.shape[0]) & (col >= 0) & (col < result.shape[1])
        result[row[valid], col[valid]] = True
        return result

    def _surface_returns(self, points, box, dims, rot, *, measured_lid=None):
        local = np.column_stack(((points[:, :2]-box.xy) @ rot, points[:, 2]-box.center_z))
        tol = min(.04, self.profile.release_margin_m)
        inside = (np.abs(local) <= dims/2+tol).all(axis=1)
        surface = (np.abs(np.abs(local)-dims/2) <= tol).any(axis=1)
        owned = inside & surface
        if measured_lid is not None and len(measured_lid):
            # The fit records original XYZ inliers. Some lie just above the
            # nominal 30 cm lid. Attribute those exact returns, never their cell.
            distance, _ = cKDTree(measured_lid).query(points, distance_upper_bound=1e-5)
            owned |= np.isfinite(distance)
        return owned

    def _surface_measured(self, box, dims, rot, raw_hits=None):
        top = self.top_returns.get(box.id)
        lid_count = 0 if top is None else np.count_nonzero(self._surface_returns(top, box, dims, rot))
        if lid_count >= 3:
            return True
        if raw_hits is None:
            raw_hits = self._surface_returns(self.points, box, dims, rot)
        return lid_count + np.count_nonzero(raw_hits) >= 3

    def target_measured(self, box, scan_id):
        return (scan_id is not None and scan_id == self.last_scan and len(self.points) > 0
                and self._surface_measured(box, *self._geometry(box)))

    def _obstacle_band(self, points, ground_plane):
        heights = height_above_ground(points, ground_plane)
        z0, z1 = self.config.obstacle_height
        return (heights >= z0) & (heights <= z1)

    def obstacles_beside_target(self, box):
        hits = self.points[self._obstacle_band(self.points, self.ground_plane)]
        target = self._surface_returns(hits, box, *self._geometry(box), measured_lid=self.top_returns.get(box.id))
        return self.evidence.static_occupied | self._point_mask(hits[~target])

    def surface_cells(self, points, box, *, measured_lid=None, ground_plane=None):
        """Attribute obstacle-height hits to the box, retaining mixed cells."""
        dims, rot = self._geometry(box)
        obstacles = points[self._obstacle_band(points, ground_plane)]
        on_box = self._surface_returns(obstacles, box, dims, rot, measured_lid=measured_lid)
        hit = self._point_mask(obstacles[on_box])
        mixed = hit & self._point_mask(obstacles[~on_box])
        owned = hit & ~mixed
        if measured_lid is None and np.count_nonzero(on_box) < 3:
            owned.fill(False)
        return owned, mixed

    def __call__(self, command, context, *, pushing=True):
        def finish(clear, reason, **details):
            self.diagnostic = {'clear': bool(clear), 'reason': reason, 'scan_id': self.last_scan, **details}
            return bool(clear)
        try:
            target = context.box
            dims, rot = self._geometry(target)
            velocity = np.asarray(command, float)
            if velocity.shape != (3,) or not np.isfinite(velocity).all() or not len(self.points):
                return finish(False, 'contact_scan_or_command_invalid')
            points = self.points
            target_returns = self._surface_returns(points, target, dims, rot)
            # A measured lid confirms the target. It cannot clear the ground
            # around the box edges or conceal an obstacle in a mixed cell.
            if not self._surface_measured(target, dims, rot, target_returns):
                return finish(False, 'target_surface_not_measured')
            non_target = points[(~target_returns) & self._obstacle_band(points, self.ground_plane)]
            current = self._mask(target.xy, dims, rot)
            # Only cells wholly inside the known solid may waive unknown.
            # Boundary cells still require measured free space or target returns.
            core_local = (self.xy-np.asarray(target.xy)) @ rot
            core = (np.abs(core_local) <= np.maximum(0., dims[:2]/2-self.planner.resolution/math.sqrt(2))).all(axis=-1)
            owned = self._point_mask(points[target_returns]) | core
            occupied = self.evidence.occupied_mask()
            free = self.evidence.observed & ~occupied
            free = free | owned
            # Actual occupied body footprint is known, without revealing future space.
            c, s = math.cos(context.heading), math.sin(context.heading)
            body = (self.xy-context.position[:2]) @ np.array([[c, -s], [s, c]])
            p = self.profile
            body_here = ((body[..., 0] >= p.foot_x_min_m) & (body[..., 0] <= p.foot_x_max_m)
                         & (np.abs(body[..., 1]) <= p.foot_half_width_m))
            free |= body_here
            if self.interior is not None:
                free &= self.interior
            non_target_cells = self._point_mask(non_target)
            free[non_target_cells] = False
            shadow = copy(self.planner)
            shadow.free = shadow.box_free = free
            others = [box for box in context.boxes if box.id != target.id]
            measured = float(np.linalg.norm(context.body_velocity[:2]))
            requested = float(np.linalg.norm(velocity[:2]))
            distance = p.stopping_distance(measured, pushing=pushing, command_speed=requested)
            horizon = max(.2, p.yaw_stop_seconds, distance/max(requested, measured, .05))
            if not body_motion_clear(shadow, others, context.position[:2], context.heading,
                    velocity[0], velocity[2], horizon=horizon, lateral=velocity[1], margin=p.release_margin_m):
                return finish(False, 'non_target_body_sweep_blocked')
            measured_twist = np.array([*np.asarray(context.body_velocity)[:2],
                                       float(getattr(context, 'yaw_rate', 0.))])
            if not body_motion_clear(shadow, others, context.position[:2], context.heading,
                    measured_twist[0], measured_twist[2], horizon=horizon,
                    lateral=measured_twist[1], margin=p.release_margin_m):
                return finish(False, 'measured_body_stop_sweep_blocked')
            world_velocity = np.array([[c, -s], [s, c]]) @ velocity[:2]
            # A conservative box sweep includes the requested translation and
            # measured stopping envelope; target-only cells are allowed at t=0.
            if pushing and requested > 1e-8:
                direction = world_velocity/requested
                if self.world_boundary is not None and not getattr(self.planner, 'box_may_cross_boundary', False):
                    # A fixed-orientation box translated along a straight line
                    # stays within a rectangle if its start and end fit.
                    yaw = math.atan2(rot[1, 0], rot[0, 0])
                    size = dims[:2] + 2*p.release_margin_m
                    destination = np.asarray(target.xy) + direction*distance
                    if not all(self.world_boundary.contains_box(xy, size, yaw)
                               for xy in (target.xy, destination)):
                        return finish(False, 'box_sweep_outside_world_boundary')
                field_space = getattr(self.planner, 'field_box_sweep_free', None)
                if field_space is None:
                    blocked = ~free & ~current
                else:
                    # "free" includes the measured target and the actual body
                    # footprint. The outer padded box raster proves neither.
                    blocked = occupied & ~free
                    blocked |= self.evidence.static_occupied | ~field_space(self.planner.free & self.planner.box_free)
                blocked |= non_target_cells
                # At the trailing box edge one grid cell can contain both
                # the lid's footprint and a low return of uncertain ownership.
                # A second scan can resolve it. Other boxes and fixed walls
                # always take priority, as do blocks elsewhere in the sweep.
                edge = np.zeros_like(blocked)
                if field_space is not None and target.id in self.top_returns:
                    local_direction = direction @ rot
                    axis = int(np.argmax(abs(local_direction)))
                    if abs(local_direction[axis]) > .9:
                        behind = -np.sign(local_direction[axis]) * core_local[..., axis]
                        edge = (current & (abs(behind - dims[axis]/2) <= self.planner.resolution/math.sqrt(2))
                                & ~self.evidence.static_occupied)
                for box in others:
                    mask = shadow.box_mask(box)
                    if mask is None:
                        return finish(False, 'other_box_outside_map')
                    blocked |= mask
                    edge &= ~mask
                uncertain = None
                for step in np.linspace(0., distance, max(2, int(math.ceil(distance/shadow.resolution))+1)):
                    center = np.asarray(target.xy)+direction*step
                    corners = np.array([[a, b] for a in (-1., 1.) for b in (-1., 1.)])
                    corners = (corners*(dims[:2]/2+p.release_margin_m)) @ rot.T+center
                    if not all(np.all((corners[:, axis] >= lo) & (corners[:, axis] < hi))
                               for axis, (lo, hi) in enumerate(shadow.limits)):
                        return finish(False, 'box_sweep_outside_map')
                    swept = self._mask(center, dims, rot, p.release_margin_m)
                    overlap = swept & blocked
                    if overlap.any():
                        if np.any(overlap & ~edge):
                            overlap &= ~edge
                        else:
                            uncertain = np.unravel_index(overlap.argmax(), overlap.shape)
                            continue
                        row, col = np.unravel_index(overlap.argmax(), overlap.shape)
                        reason = 'box_sweep_obstacle' if field_space is not None else 'box_sweep_blocked_or_unknown'
                        return finish(False, reason, cell_rc=[int(row), int(col)],
                                      cell_xy_m=self.xy[row, col].tolist())
                if uncertain is not None:
                    row, col = uncertain
                    return finish(False, 'box_edge_needs_new_scan', cell_rc=[int(row), int(col)],
                                  cell_xy_m=self.xy[row, col].tolist())
            return finish(True, 'measured_contact_sweep_clear')
        except (ValueError, TypeError, IndexError, AttributeError, FloatingPointError):
            return finish(False, 'invalid_contact_geometry')
