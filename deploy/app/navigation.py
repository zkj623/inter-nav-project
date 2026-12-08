"""Real-sensor orchestration of the shared simulation-release algorithms.

The planner sees measured map-frame LiDAR and tracked object geometry.  This
module never imports the Isaac runner, scene layouts or simulator body handles.
Commands are body-frame (forward, lateral, yaw rate) for the SDK adapter.
"""
import math
from collections import deque
from copy import copy
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from deploy.app.expanding_map import expand_for_scan, initial_grid
from deploy.app.field_survey import FieldSurvey
from deploy.app.narrow_passage import PassageGrid, angle_error, find_passage
from deploy.perception.box_memory import BoxGuidancePose, BoxMapMemory
from deploy.perception.local_ground import LocalGround
from deploy.robot.safety import checked_velocity
from deploy.interaction.execution import InteractionExecution, TIMED_PUSH_PHASES
from deploy.interaction.exploration import ExplorationPushRoutes
from deploy.interaction.collision import ContactCollisionChecker
from deploy.interaction.box_motion import ObservedBoxMotion
from deploy.interaction.profile import ContactProfile
from deploy.interaction.motion import SdkSidestep, SdkHeadingTrim, SdkNavigationMotion
from deploy.interaction.skill_backend import create_push_skill
from deploy.interaction.first_push import (RegisteredFacePlanner, TimedFacePush, NEARBY_TURN_RADIUS_M, SHORT_END_YAW_TOLERANCE,
                                          SHORT_END_SETTLED_YAW_TOLERANCE, SHORT_END_MAX_STANDOFF_M, SHORT_END_PUSH_DISTANCE_M, SIDE_STAGE_ARRIVAL_M,
                                          TIMED_PUSH_APPROACH_BUDGET_MPS, TRIAL_YAW_TOLERANCE, box_stroke_mask, face_dimensions,
                                          face_intersection, face_landing_limit, face_turn_profile, timed_stroke_distance,
                                          trial_push_speed)
from deploy.interaction.direct_push import DirectSidestep, DirectTurn, nose_landing
from deploy.interaction.post_push import PostPushRetreat
from grutopia_extension.interactive_navigation.interaction_catalog import InteractionPermission
from deploy.robot.observation import navigation_lidar
from deploy.robot.world_boundary import WorldBoundary
from deploy.robot.pivot import MeasuredPivotShift, measured_pivot_clear, measured_translation_clear
from grutopia_extension.interactive_navigation.box_push_navigation import BoxDecision, BoxState

from grutopia_extension.interactive_navigation.mapping import MappingConfig, OccupancyGridMap, world_segment_clear
from grutopia_extension.interactive_navigation.online_navigation_map import OnlineNavigationMap
from grutopia_extension.interactive_navigation.online_lidar_evidence import height_above_ground, online_lidar_masks
from grutopia_extension.interactive_navigation.online_navigation_decision import OnlineGoalSelector
from grutopia_extension.interactive_navigation.side_push_navigation import SidePushPlanner
from grutopia_extension.interactive_navigation.go2_voronoi_navigation import (
    ExplorationVoronoiRoutes, ForwardExplorationPathTracker, decision_recovery_required, body_motion_clear,
    route_blocked, navigation_footprint_samples, body_rotation_clear, body_translation_recovery_clear,
    body_axis_recovery_target)
from grutopia_extension.interactive_navigation.go2_exploration_tracking import decision_buffer_recovery
from grutopia_extension.interactive_navigation.smooth_go2_navigation import (
    SmoothExplorationTracker, VelocitySlewLimiter, smooth_recovery_action)
from grutopia_extension.interactive_navigation.interaction_skill import SkillContext
from grutopia_extension.interactive_navigation.push_aside_skill import PushAsideConfig
from grutopia_extension.interactive_navigation.go2_interaction_motion import (
    MeasuredStopGate, ObservedSubgoalArrival, checked_skill_action, navigation_recovery_enabled)
from grutopia_extension.interactive_navigation.go2_attitude_recovery import NavigationAttitudeRecovery
from grutopia_extension.interactive_navigation.go2_contact_turn import checked_contact_turn_command
from grutopia_extension.interactive_navigation.go2_passage_guidance import PassageEntryGuide
from grutopia_extension.interactive_navigation.local_path_guidance import local_guidance_path


class PlanningRequired(RuntimeError):
    """Yield before unbounded global work while a motion lease is active."""


# Decision cycles the strict short-end preference stays patient while fresh
# scans could still reveal a stance, before automatic selection takes over.
UPPER_SHORT_END_FALLBACK_DECISIONS = 3


class DeploymentNavigationMap(OnlineNavigationMap):
    def __init__(self, *args, world_boundary=None, startup_clear_area=None, box_map_occupied_threshold=None,
                 box_approach_margin=0., upper_short_end=False, field_floor_ids=(), **kwargs):
        self.upper_short_end = upper_short_end
        self.field_floor_ids = frozenset(field_floor_ids)
        self.box_floor_areas = {}
        self.box_floor_changed = False
        self.world_boundary = world_boundary
        self.startup_clear_area = startup_clear_area
        self.interior = None
        self.field_survey = None
        self.measured_inside = False
        self.has_mapped_floor = False
        self.local_ground = LocalGround()
        self.map_invalidated_at = -math.inf
        super().__init__(*args, **kwargs)
        self.approach_reference = None
        self.surface_checker = None
        self.top_returns = {}
        self.recent_box_geometry = {}
        self.box_map_occupied_threshold = box_map_occupied_threshold
        self.box_approach_margin = box_approach_margin
        if box_map_occupied_threshold is not None and (
                type(box_map_occupied_threshold) not in (float, int)
                or not self.config.occupied_threshold <= box_map_occupied_threshold <= 4.):
            raise ValueError('box_map_occupied_threshold must be between occupied_threshold and 4')
        self.events = deque(maxlen=2000)
        if world_boundary is not None:
            self.interior = world_boundary.interior_mask(self.config, self.observed.shape)
            self.boundary_wall = binary_dilation(self.interior, structure=np.ones((3, 3), bool)) & ~self.interior
            self.field_survey = FieldSurvey(self.config, self.observed.shape)
            clearance = distance_transform_edt(self.interior)*self.planner.resolution
            # Three 10 cm cells give 0.30000000000000004 m on this grid.
            self.boundary_goal_blocked = clearance <= np.nextafter(self.planner.navigation_route_radius, np.inf)
            self.evidence.static_occupied[~self.interior] = True
            self._latest_static[~self.interior] = True
            self.static_occupied[~self.interior] = True
            self.observed[self.boundary_wall] = self.global_observed[self.boundary_wall] = True
            self._bind_local()

    def _mask(self, boxes):
        mask = super()._mask(boxes)
        if self.interior is not None:
            mask &= self.interior
        return mask

    def planning_box(self, measured):
        # In the field, anchor the raster to the last mapped pose through
        # approach, contact and review. Small real steps accumulate against it.
        # Compare physical corners, including equivalent 180° fitted poses.
        anchor = self.detected_boxes.get(measured.id) if self.upper_short_end else self.approach_reference
        if anchor is None or measured.id != anchor.id or measured is anchor:
            return measured
        if (measured.orientation is None or anchor.orientation is None or
                measured.local_dimensions is None or anchor.local_dimensions is None):
            return measured
        first, second = ObservedBoxMotion.corners(anchor), ObservedBoxMotion.corners(measured)
        distances = np.linalg.norm(first[:, None] - second[None, :], axis=2)
        shift = max(distances.min(axis=0).max(), distances.min(axis=1).max())
        return anchor if shift <= self.planner.resolution/2 else measured

    def predicted_route_planner(self):
        """Predict connectivity through unmapped floor without changing the execution map."""
        planner = copy(self.planner)
        planner.free = ~(self._latest_static | self.static_occupied | self.local_dynamic | self.evidence.static_occupied)
        if self.interior is not None:
            planner.free &= self.interior
        for mixed in getattr(planner, 'mixed_box_cells', {}).values():
            planner.free &= ~mixed
        planner.planning_scope = 'global'
        planner.planning_observed = None
        return planner

    def unknown_with_no_returns(self, cell):
        return (not self.observed[cell] and not self.global_observed[cell]
                and (self.interior is None or self.interior[cell])
                and not (self._latest_static[cell] or self.static_occupied[cell] or self.local_hits[cell]
                         or self.tracked_occupied[cell] or self.global_tracked[cell] or self.stable_obstacles[cell]
                         or self.evidence.static_occupied[cell] or self.evidence.log_odds[cell] > 0.
                         or any(mask[cell] for mask in getattr(self.planner, 'mixed_box_cells', {}).values())))

    def mapped_pivot_obstacle(self, cell):
        return (self.interior is not None and self.interior[cell] and self.observed[cell]
                and self.static_occupied[cell] and not self.local_dynamic[cell]
                and not self.tracked_occupied[cell] and not self.global_tracked[cell])

    def field_box_sweep_free(self, observed_free):
        """Where the field box may slide. The robot still uses the observed walking map."""
        blocked = self._latest_static | self.static_occupied | self.local_dynamic | self.evidence.static_occupied
        # Selection can combine the last global map with a newer local map.
        # A lack of coverage in either is acceptable only for the box sweep.
        free = (observed_free | ~self.observed | ~self.global_observed) & ~blocked
        if self.interior is not None:
            if self.planner.box_may_cross_boundary:
                free = np.where(self.interior, free, ~self.field_survey.measured_obstacles)
            else:
                free &= self.interior
        for mixed in getattr(self.planner, 'mixed_box_cells', {}).values():
            free &= ~mixed
        return free

    def _visible_proposals(self, points, proposals):
        visible = super()._visible_proposals(points, proposals)
        if self.top_returns:
            seen = {box.id for box in visible}
            visible.extend(box for box in proposals if box.id in self.top_returns and box.id not in seen)
        if self.surface_checker is None:
            return visible
        # This hook runs before the mapper builds its object mask. Each fresh
        # scan replaces the previous ownership, including an empty detection.
        self.planner.measured_box_cells = {}
        self.planner.mixed_box_cells = {}
        mapped = []
        measured = dict(self.recent_box_geometry)
        for box in visible:
            mapped.append(self.planning_box(box))
            measured[box.id] = box
        for box in measured.values():
            if box.local_dimensions is None or box.orientation is None or box.center_z is None:
                continue
            owned, mixed = self.surface_checker.surface_cells(points, box, measured_lid=self.top_returns.get(box.id),
                                                              ground_plane=self.local_ground.plane)
            owned &= ~self.evidence.static_occupied
            if owned.any():
                self.planner.measured_box_cells[box.id] = (self.planning_box(box).xy, owned)
                self.local_hits[owned] = False
            if mixed.any():
                self.planner.mixed_box_cells[box.id] = mixed
        return mapped

    def _global_static_mask(self):
        occupied = super()._global_static_mask()
        threshold = self.box_map_occupied_threshold
        if threshold is None or not self.stationary_box_ids or self.box_approach_margin <= 0.:
            return occupied
        # Only reconsider weak hits in cells the previous global map knew as free.
        weak = (occupied & self.global_observed & ~self.global_occupied
                & ~self.evidence.static_occupied & (self.evidence.log_odds < threshold)
                & (self.vacated_time < self.last_global))
        if weak.any():
            footprint = self._mask(b for b in self.current_boxes if b.id in self.stationary_box_ids)
            if footprint.any():
                distance = distance_transform_edt(~footprint) * self.planner.resolution
                occupied[weak & (distance <= self.box_approach_margin)] = False
        return occupied

    def robot_footprint_box(self, forward):
        geometry = getattr(self.planner, 'body_geometry', None)
        if geometry is None:
            return super().robot_footprint_box(forward)
        center = (geometry.x_min+geometry.x_max)/2
        return BoxState('__robot__', tuple(self.robot_xy+center*forward),
                        (geometry.x_max-geometry.x_min, 2*geometry.half_width, .5), np.degrees(self.robot_yaw))

    def prepare_scan(self, position, points):
        self.local_ground.update(points, position)

    def scan_masks(self, origin, points, *, max_range, min_range):
        if self.field_survey is None:
            return online_lidar_masks(self.config, origin, points, max_range, min_range,
                                      ground_plane=self.local_ground.plane)
        return self.field_survey.scan_masks(origin, points, max_range, min_range, ground_plane=self.local_ground.plane)

    def frontier_grid(self):
        grid = super().frontier_grid()
        if self.interior is not None:
            # Ignore unknown slivers where the robot could never stand by the
            # wall. Known floor keeps its true clearance; the survey stays raw.
            excluded = ~self.interior | (self.boundary_goal_blocked & ~grid.observed)
            grid.observed[excluded] = True
            grid.static_occupied[excluded] = True
        return grid

    def measured_scan_masks(self, hit, free):
        if self.interior is not None:
            hit &= self.interior
            free &= self.interior
            self.measured_inside = bool(hit.any() or free.any())
        if self.scan_count == 0 and self.startup_clear_area is not None:
            area = self.startup_clear_area
            cells = area.interior_mask(self.config, self.observed.shape) & ~self.observed
            if self.interior is not None:
                cells &= self.interior
            # Prior knowledge of the fixed site. Keep neutral log odds so the
            # very first measured obstacle wins. Contact checks use actual rays.
            self.observed[cells] = True
            self.events.append(dict(event='startup_clear_area_initialized', time_s=self.now,
                                    x_limits=area.x, y_limits=area.y, cells=int(cells.sum())))
        if getattr(self, 'capture_contact_evidence', False):
            self.measured_hit, self.measured_free = hit.copy(), free.copy()
        if self.field_floor_ids:
            self._observe_box_floor(hit)

    def _observe_box_floor(self, hit):
        # A registered field box establishes floor under its mapped footprint
        # and one neighboring grid ring. A missing detection cannot move it.
        for box in self.current_boxes:
            if box.id not in self.field_floor_ids or box.local_dimensions is None or box.orientation is None:
                continue
            previous = self.box_floor_areas.get(box.id)
            if previous is not None:
                self.observed[previous] = True
            if box.id not in self.visible_box_ids and box.id not in self.recent_box_geometry:
                continue
            footprint = self.planner.box_mask(box, xy=box.xy)
            if footprint is None:
                continue
            area = binary_dilation(footprint, structure=np.ones((3, 3), bool)) & ~self.evidence.static_occupied
            if self.interior is not None:
                area &= self.interior
            if previous is None or not np.array_equal(area, previous):
                self.box_floor_areas[box.id] = area
                self.confirmed_box_floor |= area
                self.box_floor_changed = True
            # Clean clutter around the current fit. Independent obstacles at
            # a previous location now follow normal sensor updates.
            obstacle = hit & area
            owned = self.planner.measured_box_cells.get(box.id)
            if owned is not None:
                obstacle &= ~owned[1]
            clear = area & ~obstacle
            for evidence in (self.evidence, self.surface_checker.evidence):
                evidence.observed[area] = True
                evidence.log_odds[clear] = np.minimum(0., evidence.log_odds[clear])
            self.static_occupied[clear] = self.stable_obstacles[clear] = False
            self.local_hits[clear] = False
            self.hit_time[clear] = -math.inf
            self.local_hits[obstacle] = True
            self.hit_time[obstacle] = self.now

    def update(self, now, observation, boxes, **kwargs):
        self.box_floor_changed = False
        updated = super().update(now, observation, boxes, **kwargs)
        if self.box_floor_changed and self.last_global != self.now:
            self.refresh_global(reason='confirmed_field_box_moved')
        return updated

    def save(self, directory):
        super().save(directory)
        if self.field_survey is not None:
            field = self.field_survey.snapshot(self)
            if field is not None:
                np.savez_compressed(Path(directory)/'field_map.npz', **field, resolution=self.planner.resolution)

    def statistics(self):
        return {**super().statistics(),
                'world_boundary': ({'x_limits': self.world_boundary.x, 'y_limits': self.world_boundary.y}
                                   if self.world_boundary is not None else None),
                'startup_clear_area': ({'x_limits': self.startup_clear_area.x, 'y_limits': self.startup_clear_area.y}
                                       if self.startup_clear_area is not None else None),
                'movable_pose_source': 'registered_box_lidar',
                'uses_simulator_object_poses': False,
                'free_ray_model': 'height_clipped_measured_return_rays_only_no_synthetic_misses'}


class DeploymentVelocityLimiter(VelocitySlewLimiter):
    """Apply device limits before the release checks the resulting body sweep."""
    def __init__(self, limits, **kwargs):
        super().__init__(**kwargs)
        self.limits = limits

    def preview(self, target, now):
        return super().preview(checked_velocity(target, self.limits), now)

    @property
    def staging_yaw_rate(self):
        return self.limits['max_wz']

    def preview_directional_translation(self, target, now):
        return super().preview_directional_translation(checked_velocity(target, self.limits), now)


class NavigationEngine:
    """Keep one observed map while tasks replace their execution state."""

    interaction_source = 'registered_box_lidar'

    def __init__(self, config, interaction=None, box_memory=None):
        self.config = config
        self.interaction = interaction or {}
        self.box_memory = box_memory
        self.registered_ids = {row['id'] for row in self.interaction.get('boxes', ())}
        raw_profile = self.interaction.get('contact_profile')
        self.contact_profile = None if raw_profile is None else ContactProfile.from_dict(raw_profile)
        self.first_push = self.contact_profile is not None and self.contact_profile.mode == 'first_push'
        self.upper_short_end = self.first_push and self.interaction.get('first_push_face') == 'upper_short_end'
        self.auto_face = self.first_push and self.interaction.get('first_push_face') == 'auto'
        # Align, then push at once (interaction.direct_push). None keeps the
        # legacy stopped-scan review pipeline.
        self.direct_push = self.interaction.get('direct_push') if self.timed_face_push else None
        if self.timed_face_push and self.box_memory is None:
            self.box_memory = BoxMapMemory()
        self.guidance_poses = {key: BoxGuidancePose() for key in self.registered_ids} if self.timed_face_push else {}
        self.stroke_dispatched = False
        self.trial_report = None
        self.interrupted_push = None
        self.rejected_push_faces = {}
        self.upper_plan_failures = 0
        self.pushable_ids = {row['id'] for row in self.interaction.get('boxes', ()) if row['push_allowed']}
        self.execution = InteractionExecution(self.contact_profile, self.interaction.get('max_skill_seconds', 180.))
        self.interaction_command = None
        if not 0. < float(config.get('success_distance', .25)) <= .25:
            raise ValueError('success_distance must be in (0, 0.25] for the release goal contract')
        # Exact measured rays are part of the release map contract.
        self.mapping_config = replace(MappingConfig(**config['mapping']), ray_traversal='exact')
        self.expanding_map = config.get('expand_map', False)
        if self.expanding_map:
            self.mapping_config = initial_grid(self.mapping_config)
        self.world_boundary = WorldBoundary.from_navigation(config)
        if self.world_boundary is not None:
            exterior = 0.
            if self.auto_face:
                speed = self.interaction['timed_push_speed_mps']
                braking = self.contact_profile.stopping_distance(speed, pushing=True, command_speed=speed)
                # Store the whole swept box and the inflated parked box on the same grid.
                padding = max(self.contact_profile.stop_margin_m, self.mapping_config.robot_radius + .08)
                travel = timed_stroke_distance(SHORT_END_PUSH_DISTANCE_M, speed)
                if self.direct_push is not None:
                    travel, braking = self.direct_push['push_distance_m'], self.contact_profile.stop_margin_m
                    if self.direct_push.get('distance_mode') == 'box_depth':
                        travel = max(max(row['dimensions_m'][:2]) for row in self.interaction['boxes']
                                     if row['push_allowed']) + self.direct_push['extra_push_m']
                exterior = travel + braking + math.sqrt(2)*padding
            self.mapping_config = self.world_boundary.grid_config(self.mapping_config, exterior_margin_m=exterior)
        blank = OccupancyGridMap(self.mapping_config)
        planner_type = RegisteredFacePlanner if self.first_push else SidePushPlanner
        self.planner = planner_type(
            np.zeros_like(blank.observed), [self.mapping_config.x_limits, self.mapping_config.y_limits],
            resolution=self.mapping_config.grid_resolution, robot_radius=self.mapping_config.robot_radius,
            passages={})
        self.planner.direct_push = self.direct_push
        self.planner.navigation_route_radius = float(config.get('route_clearance', .30))
        self.planner.navigation_half_width = float(config.get('navigation_half_width', .22))
        self.planner.voronoi_clearance_weight = float(config.get('voronoi_clearance_weight', .30))
        self.planner.full_navigation_footprint = True
        self.planner.box_may_cross_boundary = self.auto_face and self.world_boundary is not None
        self.planner.measured_pivot_clear = measured_pivot_clear
        self.planner.layered_local_control = True
        self.planner.interactable_ids = frozenset()
        if self.contact_profile is not None and not self.first_push:
            SdkNavigationMotion(self.contact_profile).bind(self.planner)
        self.navigation_motion = {name: getattr(self.planner, name) for name in
            ('motion_backend', 'body_geometry', 'release_braking_margin', 'contact_offset') if hasattr(self.planner, name)}
        if self.world_boundary is not None:
            xx, yy = navigation_footprint_samples(self.planner)
            self.body_corners = np.array([(x, y) for x in (xx.min(), xx.max()) for y in (yy.min(), yy.max())])
        self.layers = DeploymentNavigationMap(
            self.planner, self.mapping_config, floor_height=0., world_boundary=self.world_boundary,
            upper_short_end=self.timed_face_push,
            field_floor_ids=self.pushable_ids if self.timed_face_push else (),
            startup_clear_area=WorldBoundary.startup_area(config),
            stationary_box_ids=self.registered_ids,
            box_map_occupied_threshold=config.get('box_map_occupied_threshold'),
            box_approach_margin=(self.contact_profile.nose_offset_m + PushAsideConfig.front_gap
                                 + self.planner.navigation_route_radius if self.contact_profile else 0.),
            local_hz=float(config.get('local_map_hz', 10.)), global_hz=float(config.get('global_map_hz', 1.)),
            local_radius=float(config.get('local_map_radius', 3.)))
        self.planner.unknown_with_no_returns = self.layers.unknown_with_no_returns
        self.planner.mapped_pivot_obstacle = self.layers.mapped_pivot_obstacle
        self.layers.capture_contact_evidence = self.contact_profile is not None
        self.contact_collision = (ContactCollisionChecker(self.mapping_config, self.planner, self.contact_profile,
                                                          world_boundary=self.world_boundary)
                                  if self.contact_profile is not None else None)
        if self.first_push:
            self.layers.surface_checker = self.contact_collision
        if self.timed_face_push:
            self.planner.field_box_sweep_free = self.layers.field_box_sweep_free
        self.routes = ExplorationVoronoiRoutes(self.planner)
        self.visible_at = {}
        self.latest_visible_ids = frozenset()
        self.current_proposals = {}
        self.observation = None
        self.map_observed_at = self.map_observation_id = None
        self.now = 0.
        self.events = deque(maxlen=2000)
        self.skill_reports = []
        self.status = 'idle'
        self.goal = None
        self.result = None
        self.before_planning = None
        self.planner.before_contact_planning = self._planning_boundary
        self.planner.before_turn_search = self._planning_boundary
        self._reset_execution()
        self.skill_reports.clear()

    @property
    def timed_face_push(self):
        return self.upper_short_end or self.auto_face

    @property
    def _stable_for_motion(self):
        return (self.tilt < 30.
                and self.layers.local_ground.base_height(self.position) >= float(self.config.get('fall_height', .16)))

    @property
    def mapped_route_control(self):
        """These phases track surveyed floor with odometry, including the approach to a box."""
        return (self.layers.has_mapped_floor and self.post_push_retreat is None
                and not self.execution.active and not self.execution.awaiting_stop
                and self.phase in ('decide', 'navigate', 'observe_box_candidate', 'inspect_blocking_box', 'replan_frontier', 'cross_passage',
                                   'box_approach', 'box_turn', 'direct_align'))

    @property
    def preparing_box_push(self):
        return (self.timed_face_push and not self.execution.active and not self.execution.awaiting_stop
                and self.phase in ('box_approach', 'box_stage_brake', 'box_stage_translate', 'box_turn', 'box_confirm',
                                   'direct_align', 'skill'))

    @property
    def direct_alignment(self):
        """Turn/sidestep at the face under interaction.direct_push (odometry paced)."""
        return self.direct_push is not None and self.phase in ('box_turn', 'direct_align')

    @property
    def box_sidestep_control(self):
        return self.preparing_box_push and (self.phase == 'box_stage_translate' or (
            self.phase == 'skill' and self.skill is not None and self.skill.state == 'align_lateral'))

    @property
    def aligning_mapped_box(self):
        return (self.auto_face and self.phase == 'skill' and self.skill is not None
                and not self.execution.active and self.skill.mapped_box_at is not None
                and self.skill.state in ('align_lateral', 'refine_heading'))

    @property
    def pose_paced_control(self):
        return self.mapped_route_control or self.preparing_box_push or self.phase in TIMED_PUSH_PHASES

    @property
    def allows_stale_lidar(self):
        return self.mapped_route_control or self.phase in TIMED_PUSH_PHASES or self.phase == 'post_push_reobserve'

    @property
    def path(self):
        if self.tracker is not None:
            return tuple(self.tracker._planned_path[self.tracker._waypoint_index:])
        return tuple(self.layers.global_path)

    @property
    def decision(self):
        if self.waiting_for_field_scan and self.status == 'running':
            return dict(kind='wait', reason='waiting_for_field_scan')
        return self.layers.decision

    def push_speed_sent(self, object_id, *, interaction_id=None, worker_at=None):
        """Apply a dispatch receipt only to the stroke that issued the command."""
        lease = self.interaction_command or {}
        if interaction_id is not None and interaction_id != lease.get('id'):
            return
        self.layers.stationary_box_ids.discard(object_id)
        self.guidance_poses.pop(object_id, None)
        if self.first_push and object_id in self.pushable_ids:
            self.stroke_dispatched = True
        if (self.phase == 'timed_push' and interaction_id == lease.get('id') and worker_at is not None
                and self.skill.plan.box_id == object_id):
            push = self.skill.timed_push
            if push.sdk_started_at is None:
                push.sdk_started_at = worker_at

    def _inside_bounds(self, point):
        if self.world_boundary is not None:
            return self.world_boundary.contains(point)
        return all(low <= float(value) < high for value, (low, high) in zip(point[:2], self.planner.limits))

    def check_boundary_goal(self, point):
        if self.world_boundary is None:
            return
        if not self.world_boundary.contains(point):
            raise ValueError('目标超出实验边界的可用范围')
        if self.layers.boundary_goal_blocked[self.planner.cell(point[:2])]:
            raise ValueError(f'目标太靠近实验边界，请向内移。当前路线预留 {self.planner.navigation_route_radius:g} 米净空')

    def _clear_object_tracks(self):
        """Reset current-scan permissions. Registry IDs belong to the experiment map."""
        self._retire_object_tracks(set(self.layers.detected_boxes)-self.registered_ids, 'perception_epoch_reset')
        self.visible_at.clear()
        self.latest_visible_ids = frozenset()
        self.current_proposals.clear()
        self.planner.interactable_ids = frozenset()

    def _retire_object_tracks(self, retired_ids, reason, *, after_push=False, swept_area=None):
        layers = self.layers
        if not retired_ids:
            return
        retained = [box for key, box in layers.detected_boxes.items() if key not in retired_ids]
        removed = [box for key, box in layers.detected_boxes.items() if key in retired_ids]
        owned = layers._mask(removed)
        if swept_area is not None:
            owned |= swept_area
        retained_sensor = layers._mask(retained)
        if not after_push:
            for box in removed:
                part = self.planner.box_mask(box, padding=.04)
                if part is not None:
                    owned |= part
        for box in retained:
            part = self.planner.box_mask(box, padding=.04)
            if part is not None:
                retained_sensor |= part
        # A new measured identity can overlap an expired identity. Its live
        # object footprint remains occupied while only unowned cells retire.
        owned &= ~retained_sensor
        if layers.interior is not None:
            owned &= layers.interior
        if after_push:
            for key in retired_ids:
                mixed = self.planner.mixed_box_cells.pop(key, None)
                if mixed is not None:
                    owned &= ~mixed
                    if self.map_observed_at is not None:
                        layers.local_hits[mixed] = True
                        layers.hit_time[mixed] = self.map_observed_at
                self.planner.measured_box_cells.pop(key, None)
                layers.box_floor_areas.pop(key, None)
                layers.recent_box_geometry.pop(key, None)
                layers.top_returns.pop(key, None)
                self.current_proposals.pop(key, None)
        if owned.any():
            owned = layers.clear_vacated_box_evidence(owned, preserve_obstacles=after_push)
            if swept_area is not None:
                # Fresh rays must re-establish the floor anywhere the carton
                # could have stopped, including if it never moved at all.
                layers.confirmed_box_floor[owned] = False
            layers.observed[owned] = layers.confirmed_box_floor[owned]
            layers.vacated_time[owned] = self.now
        layers.detected_boxes = {box.id: box for box in retained}
        layers.current_boxes = retained
        layers.global_boxes = [box for box in layers.global_boxes if box.id not in retired_ids]
        layers.visible_box_ids = [key for key in layers.visible_box_ids if key not in retired_ids]
        layers.tracked_occupied = layers._mask(retained)
        layers.tracked_sensor_mask = retained_sensor | layers.tracked_occupied
        layers._latest_static = layers.evidence.occupied_mask() & ~layers.tracked_occupied
        layers.refresh_global(reason=reason)
        layers._bind_local()
        for key in retired_ids:
            self.visible_at.pop(key, None)
        self.latest_visible_ids -= retired_ids
        self.planner.interactable_ids -= retired_ids
        layers.events.append({'event': 'object_tracks_retired', 'time_s': self.now,
                              'object_ids': sorted(retired_ids), 'reason': reason,
                              'cells_reset_to_unknown': int(np.count_nonzero(owned & ~layers.observed))})

    def _reset_execution(self):
        if self.auto_face and self.execution.active and getattr(self.skill, 'timed_push', None) is not None:
            # The writer may have moved before pause/cancel, even if its receipt
            # is still in transit. Reobserve on the next explicit start/resume.
            self.interrupted_push = self.skill.timed_push, self.skill.review_timeout_s
        self._restore_navigation_motion()
        self.execution.reset()
        self.field_sidestep = False
        self._sidestep_planner = None
        self._sidestep_scan = None
        self.boundary_speed_limited = False
        self.waiting_for_field_scan = False
        self.interaction_command = None
        self.selector = OnlineGoalSelector()
        self._failed_push_probe = None
        self.trial_targets = frozenset()
        self.velocity_limits = {
            'max_vx': float(self.config.get('max_forward_speed', .5)),
            'max_vy': float(self.config.get('max_lateral_speed', .18)),
            'max_wz': float(self.config.get('max_yaw_speed', .5)),
        }
        self.limiter = DeploymentVelocityLimiter(self.velocity_limits,
            linear_acceleration=float(self.config.get('linear_acceleration', .50)),
            yaw_acceleration=float(self.config.get('yaw_acceleration', 1.50)))
        self.planner.find_measured_pivot_shift = partial(MeasuredPivotShift.find, limiter=self.limiter)
        self.tracker = None
        self._prepared_tracker = None
        self.observation_hold = None
        self.failed_candidate_views = {}
        self.box_viewpoints_tried = {}
        self.box_view_started = None
        self.skill = None
        self.narrow = None
        self.narrow_attempt = None
        self.narrow_stop = MeasuredStopGate()
        self.box_approach = None
        self.layers.approach_reference = None
        self.box_turn_backoff = 0.
        self.stage_sidestep = None
        self.rejected_stages = []
        self.stage_retry_reason = None
        self.box_turn = None
        self.box_turn_started = self.box_aligned_at = None
        self.box_heading_outside_since = None
        self.direct_sidestep = None
        self.direct_corrections = 0
        self.phase = 'idle'
        self.endpoint = None
        self.goal_kind = 'task'
        self.goal_route_start = None
        self.task_start = None
        self.next_decision = 0.
        self.next_reconsider = 0.
        self.last_replan = -math.inf
        self.goal_stop = MeasuredStopGate()
        self.sub_arrival = ObservedSubgoalArrival()
        self._reset_subnavigation()
        self.passage = None
        self.layers.global_path = self.layers.local_path = ()
        self.layers.decision = None
        self.planner.passages = {}
        self.planner.active_passages = {}
        self.planner._global_buffer_exit = None
        self.last_tracking = None
        self.recovery_tracker = None
        self.recovery_started = None
        self.recovery_pending_settle = False
        self.post_push_retreat = None
        hz = float(self.config.get('tick_hz', 10.))
        stable = max(2, int(math.ceil(.4*hz)))
        minimum = max(stable, int(math.ceil(.8*hz)))
        self.attitude = NavigationAttitudeRecovery(
            stable_ticks=stable, minimum_hold_ticks=minimum,
            maximum_hold_ticks=max(minimum+1, int(math.ceil(6.*hz))))

    def set_goal(self, goal, now, *, resume=False):
        point = np.asarray(goal, float)
        if point.ndim != 1 or len(point) not in (2, 3) or not np.isfinite(point).all():
            raise ValueError('Goal must contain finite map coordinates')
        self.check_boundary_goal(point)
        if not self.expanding_map and (not self._inside_bounds(point) or not self.planner.valid_cell(self.planner.cell(point))):
            raise ValueError('Goal is outside map bounds')
        self._clear_object_tracks()
        self._reset_execution()
        if not resume:
            self.rejected_push_faces.clear()
            self.skill_reports.clear()
        self.now = float(now)
        if self.interrupted_push is not None:
            push, timeout = self.interrupted_push
            self._invalidate_push_map(push, self.now, timeout)
            self.interrupted_push = None
            self.stroke_dispatched = False
        if not self.stroke_dispatched:
            self.trial_report = None
        self.goal = tuple(map(float, point))
        self.status, self.phase = 'running', 'decide'
        if self.layers.map_invalidated_at > -math.inf and (
                self.map_observed_at is None or self.map_observed_at <= self.layers.map_invalidated_at):
            self.phase = 'post_push_reobserve'
            self.layers.decision = dict(kind='wait', reason='waiting_for_post_push_scan')
        self.result = None

    def pause(self):
        # Resuming uses set_goal: a contact maneuver cannot survive a pause.
        self._reset_execution()
        self.status = 'idle'
        self.phase = 'paused'

    def cancel(self):
        self.pause()
        self._clear_object_tracks()
        self.goal = None
        self.result = None
        self.phase = 'idle'

    def _finish(self, success, reason):
        if not success and self.first_push and self.skill is not None and self.trial_report is None:
            self.trial_report = dict(self.skill.report(), status='failed', reason=reason)
            if reason == 'push_aside:contact_motion_blocked' and self.contact_collision is not None:
                self.trial_report['contact_collision'] = self.contact_collision.diagnostic.copy()
            if self.trial_report.get('object_pose_feedback') != 'registered_box_map':
                self.trial_report['object_pose_feedback'] = self.interaction_source
            self.events.append(dict(event='first_push_result', time_s=self.now, report=self.trial_report))
            self.skill_reports.append(self.trial_report)
        self.status = 'completed' if success else 'failed'
        self.phase = self.status
        self.result = {'success': bool(success), 'reason': reason,
                       'goal': self.goal, 'skill_reports': list(self.skill_reports)}
        self.limiter.accept(np.zeros(3), self.now)
        return None

    def _include_map_bounds(self, minimum, maximum):
        if expand_for_scan(self.layers, self.contact_collision, minimum, maximum):
            self.mapping_config = self.layers.config
            self.routes._cache.clear()
            self.narrow_attempt = self._failed_push_probe = None

    def _update_sidestep_view(self, observation):
        """Check fresh nearby hits against known floor while holding the global map fixed."""
        lidar = observation.get('sensors', {}).get('lidar', {})
        scan = lidar.get('physics_step')
        view = self._sidestep_planner
        if view is not None and scan is not None and self._sidestep_scan == scan:
            return
        planner = self.planner
        size = math.ceil(2. / planner.resolution)
        row, col = planner.cell(self.position[:2])
        rows = slice(max(0, row-size), min(planner.free.shape[0], row+size+1))
        cols = slice(max(0, col-size), min(planner.free.shape[1], col+size+1))
        view = copy(planner)
        view.limits = [[planner.limits[i][0]+edge*planner.resolution for edge in (sl.start, sl.stop)]
                       for i, sl in enumerate((cols, rows))]
        view.free = planner.free[rows, cols].copy()
        view.clip_sweep_boxes = True
        view.measured_box_cells = {key: (xy, mask[rows, cols]) for key, (xy, mask) in
                                   getattr(planner, 'measured_box_cells', {}).items()}
        points = np.asarray(lidar.get('pointcloud', ()))
        if points.size:
            if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                raise ValueError('LiDAR requires finite measured N x 3 points')
            points = navigation_lidar(lidar, points, self.layers.config.point_height, None).measured_returns(self.position)
            low, high = self.layers.config.obstacle_height
            heights = height_above_ground(points, self.layers.local_ground.plane)
            origin = lidar.get('position', self.position)
            beyond_sensor = np.linalg.norm(points - origin, axis=1) >= lidar.get('min_range', .25)
            xy = points[(heights >= low) & (heights <= high) & beyond_sensor, :2]
            cells = np.floor((xy - [axis[0] for axis in view.limits]) / planner.resolution).astype(int)
            x, y = cells.T
            valid = (x >= 0) & (x < view.free.shape[1]) & (y >= 0) & (y < view.free.shape[0])
            hits = np.zeros_like(view.free)
            hits[y[valid], x[valid]] = True
            forward = np.array([math.cos(self.heading), math.sin(self.heading)])
            geometry = view.body_geometry
            center = self.position[:2] + (geometry.x_min + geometry.x_max) / 2 * forward
            footprint = replace(self.layers.robot_footprint_box(forward), xy=tuple(center), yaw=math.degrees(self.heading))
            # Remove returns inside the body. Keep newly measured wall cells
            # just outside the footprint, where they can affect this stride.
            hits &= ~view.box_mask(footprint)
            view.free &= ~hits
        self._sidestep_planner, self._sidestep_scan = view, scan

    def observe(self, observation, now, boxes=(), recognition=None, *, sidestep_only=False):
        """Update mapping and measured feedback without advancing a task."""
        self.now = float(now)
        self.observation = observation
        self.position = np.asarray(observation['position'], float)
        q = np.asarray(observation['orientation'], float)
        if self.position.shape != (3,) or q.shape != (4,) or not np.isfinite(self.position).all() or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
            raise ValueError('Navigation requires a finite pose and wxyz orientation')
        self.orientation = q / np.linalg.norm(q)
        w, x, y, z = self.orientation
        self.heading = float(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
        self.tilt = float(math.degrees(math.acos(np.clip(1-2*(x*x+y*y), -1., 1.))))
        supplied_linear = observation.get('body_linear_velocity')
        supplied_angular = observation.get('body_angular_velocity')
        self.full_motion_feedback = supplied_linear is not None and supplied_angular is not None
        planar = np.asarray(observation.get('velocity', (0., 0., 0.)), float)
        if planar.shape != (3,) or not np.isfinite(planar).all():
            raise ValueError('Navigation requires finite (vx, vy, wz) feedback')
        self.linear = np.asarray(supplied_linear if supplied_linear is not None else (*planar[:2], 0.), float)
        self.angular = np.asarray(supplied_angular if supplied_angular is not None else (0., 0., planar[2]), float)
        if self.linear.shape != (3,) or self.angular.shape != (3,) or not np.isfinite(self.linear).all() or not np.isfinite(self.angular).all():
            raise ValueError('Navigation motion feedback must be finite body-frame XYZ')
        self.limiter.observe([*self.linear[:2], self.angular[2]], self.now,
                             body_state=(self.position, self.linear, self.angular, self.tilt))
        # The SDK does not expose the release's internal 45D learned policy.
        self.limiter.policy_command = None
        self.planner.control_time = self.now
        self.planner.robot_heading = self.heading
        if self.phase in TIMED_PUSH_PHASES:
            return self.layers
        if sidestep_only and self.layers.has_mapped_floor:
            self._update_sidestep_view(observation)
            return self.layers
        self._sidestep_planner, self._sidestep_scan = None, None
        if self.phase == 'post_push_reobserve':
            scan_at = observation.get('lidar_captured_at')
            if self.execution.awaiting_stop or scan_at is None or not scan_at > self._post_push_scan_cutoff():
                return self.layers
        self.current_proposals = {box.id: box for box in boxes
                                  if self.world_boundary is None or self.world_boundary.contains_box(
                                      box.xy, box.dimensions, math.radians(box.yaw))}
        if self.timed_face_push and self.current_proposals:
            # A detached perception sample may have been captured before the writer stopped.
            for key, cutoff in self.box_memory.reset_times().items():
                if key in self.current_proposals:
                    stamps = recognition.snapshot(self.now) if hasattr(recognition, 'snapshot') else {}
                    stamp = stamps.get(key, {}).get('latest_at')
                    if stamp is None or stamp <= cutoff:
                        self.current_proposals.pop(key)
        previous_scan_count = self.layers.scan_count
        previous_scan = self.layers.last_scan
        # ROS clouds contain measured returns, not PhysX no-hit range shells.
        # The shared ray mapper reserves >=99% range for simulated misses, so
        # drop those real boundary returns instead of falsely clearing space.
        sensors = dict(observation.get('sensors', {}))
        lidar = sensors.get('lidar')
        self.layers.top_returns = (recognition.top_returns(lidar.get('physics_step'), self.now)
                                   if self.timed_face_push and lidar and hasattr(recognition, 'top_returns') else {})
        measured = np.empty((0, 3))
        if lidar is not None:
            points = np.asarray(lidar.get('pointcloud', ()), float)
            if points.size:
                if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                    raise ValueError('LiDAR requires finite measured N x 3 points')
                cropped = navigation_lidar(lidar, points, self.layers.config.point_height, None)
                measured = cropped.measured_returns(self.position)
                sensors['lidar'] = {**lidar, 'pointcloud': measured,
                                    'measured_returns_only': True}
        locations = self.box_memory.locations(self.now) if self.box_memory is not None else {}
        if self.expanding_map:
            origin = np.asarray((lidar or {}).get('position', self.position), float)
            low = np.minimum(self.position[:2], origin[:2])
            high = np.maximum(self.position[:2], origin[:2])
            if measured.size:
                low = np.minimum(low, measured.min(axis=0)[:2])
                high = np.maximum(high, measured.max(axis=0)[:2])
            # Reserve unknown neighbours for frontier selection and box geometry.
            # Only sensor evidence can mark the new cells free.
            margin = self.layers.config.robot_radius + self.layers.config.grid_resolution
            remembered = (loc.box for key, loc in locations.items() if key in self.registered_ids)
            for box in (*self.current_proposals.values(), *remembered):
                radius = .5 * math.hypot(*box.dimensions[:2])
                low = np.minimum(low, np.asarray(box.xy) - radius)
                high = np.maximum(high, np.asarray(box.xy) + radius)
            self._include_map_bounds(low - margin, high + margin)
        self.observation = {**observation, 'sensors': sensors}
        if self.box_memory is not None:
            self.layers.recent_box_geometry.clear()
            for key, location in locations.items():
                if key in self.registered_ids and (self.world_boundary is None or self.world_boundary.contains_box(
                        location.center, location.box.local_dimensions, location.yaw_rad)):
                    self.layers.detected_boxes[key] = self.layers.planning_box(location.box)
                    if key in self.guidance_poses:
                        self.guidance_poses[key].observe(location.box, location.captured_at, window=location.from_window)
                    # A recent multi-scan fit can explain raw map hits without
                    # providing single-scan visibility.
                    if key not in self.current_proposals and self.now < location.display.get('expires_at', -math.inf):
                        self.layers.recent_box_geometry[key] = location.box
        if self.guidance_poses and recognition is not None and self.current_proposals:
            sources = recognition.snapshot(self.now)
            for key, box in self.current_proposals.items():
                if key in self.guidance_poses:
                    self.guidance_poses[key].observe(box, sources.get(key, {}).get('latest_at'))
        # Contact decisions consume individually identified MID360 scans. A
        # 99 ms interval on a 10 Hz map must not split the fit from its rays.
        scan = lidar.get('physics_step') if lidar else None
        contact_scan = (scan is not None and scan != previous_scan and (
            self.phase in ('post_push_reobserve', 'post_push_retreat', 'post_push_retreat_settle') or
            (self._at_field_face() and self.skill.plan.box_id in self.current_proposals)))
        updated = self.layers.update(self.now, self.observation, tuple(self.current_proposals.values()),
                                     force=self.layers.local_updates == 0, force_local=contact_scan)
        if self.contact_collision is not None:
            self.contact_collision.update(self.observation, self.layers)
        if self.layers.scan_count != previous_scan_count:
            # Map processing time is not the source observation time. Keep
            # provenance only for the scan actually admitted by the mapper.
            stamp = observation.get('lidar_captured_at')
            valid_stamp = (isinstance(stamp, (int, float)) and not isinstance(stamp, bool)
                           and math.isfinite(stamp) and stamp <= self.now)
            self.map_observed_at = float(stamp) if valid_stamp else None
            if self.world_boundary is None or self.layers.measured_inside:
                # Untimestamped fixtures may establish an initial map, but only a
                # measured capture after a push may authorize using that map again.
                if (self.layers.map_invalidated_at == -math.inf
                        or valid_stamp and stamp > self.layers.map_invalidated_at):
                    self.layers.has_mapped_floor = True
            self.map_observation_id = self.layers.last_scan
            self.latest_visible_ids = frozenset(self.layers.visible_box_ids)
            self.visible_at.update({object_id: self.now for object_id in self.latest_visible_ids})
        elif updated and lidar is not None and (lidar.get('physics_step') is None or lidar.get('physics_step') != previous_scan):
            # A new real scan can contain only discarded boundary returns.
            # It provides no current target visibility despite no map ingest.
            self.latest_visible_ids = frozenset()
        stale_ids = {key for key in self.layers.detected_boxes
                     if key not in self.registered_ids and not self._fresh_object(key)
                     and self.now-self.visible_at.get(key, -math.inf) > float(self.config.get('object_max_age_s', 1.))}
        self._retire_object_tracks(stale_ids, 'object_geometry_expired')
        return self.layers

    def _fresh_object(self, object_id):
        age = self.now-self.visible_at.get(object_id, -math.inf)
        return (object_id in self.current_proposals and object_id in self.latest_visible_ids
                and 0. <= age <= float(self.config.get('object_max_age_s', 1.)))

    def _permission(self, object_id, recognition, push_direction=None):
        if not self.config.get('interaction_enabled', False) or not self.full_motion_feedback or not self._fresh_object(object_id) or recognition is None:
            return None
        from deploy.perception.registered_boxes import RegisteredBoxPerception, RegisteredBoxEvidence
        if self.contact_profile is None or not isinstance(recognition, (RegisteredBoxPerception, RegisteredBoxEvidence)):
            return None
        permission = recognition.permission(object_id, self.now, push_direction=push_direction,
                                            face_tolerance=TRIAL_YAW_TOLERANCE)
        return permission if permission is not None and permission.source == self.interaction_source else None

    def _at_field_face(self):
        return (self.timed_face_push and self.phase in ('skill', 'first_push_wait_scan') and self.skill is not None
                and self.skill.state in ('recheck_lid', 'settle_contact', 'engage', 'push'))

    def _stationary_box(self, object_id):
        if (self.auto_face and not self.stroke_dispatched and self.full_motion_feedback
                and self.config.get('interaction_enabled') and self.interaction.get('geometry_verified')
                and object_id in self.pushable_ids and object_id in self.layers.detected_boxes):
            return self.box_memory.locations(self.now).get(object_id)
        return None

    def _skill_permission(self, recognition):
        plan = self.skill.plan
        permission = self._permission(plan.box_id, recognition, plan.direction if self.first_push else None)
        if permission is not None and self._at_field_face():
            scan = recognition.snapshot(self.now)[plan.box_id]['scan_id']
            live_scan = self.observation['sensors'].get('lidar', {}).get('physics_step')
            if scan != live_scan or not self.contact_collision.target_measured(self.current_proposals[plan.box_id], scan):
                # Take the existing wait-at-face path. A missing measurement
                # cannot distinguish an obstacle from clear forward space.
                return None
        return permission

    def _output(self, velocity):
        command = np.array(velocity, float, copy=True)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError('Navigation emitted an invalid velocity')
        limited = checked_velocity(command, self.velocity_limits)
        if self.phase != 'timed_push' and not np.array_equal(command, limited):
            # Normal tracking already limits BEFORE its collision check. If a
            # skill bypasses preview, independent yaw clipping changes its arc;
            # check that actual bounded arc instead of assuming it stays safe.
            horizon = .60+max(np.linalg.norm(limited[:2]), np.linalg.norm(self.limiter.measured[:2]))/(2*self.limiter.linear_acceleration)
            clear = self.observation is not None and body_motion_clear(
                self.planner, self.layers.current_boxes, self.position[:2], self.heading,
                limited[0], limited[2], horizon=horizon, lateral=limited[1])
            if not clear:
                self.events.append({'event': 'velocity_limit_blocked', 'time_s': self.now,
                                    'requested': command.tolist(), 'limited': limited.tolist()})
                limited = np.zeros(3)
        command = limited
        if self.skill is not None and self.contact_profile is not None:
            command = self.contact_profile.limit(command)
            if self.first_push and self.skill.contact_started is not None:
                command[:2] /= max(1., np.linalg.norm(command[:2])/self.skill.config.push_max_speed)
            # Includes nonzero braking produced AFTER the shared skill's stop
            # intent, and any final limit-induced change in its checked arc.
            if (np.any(command) and getattr(self.skill, 'contact_started', None) is not None
                    and self.phase != 'timed_push'):
                context = getattr(self, '_contact_context', None)
                if context is None or not self._check_contact_motion(command, context):
                    if (context is None or self.contact_collision is None
                            or self.contact_collision.diagnostic['reason'] != 'box_edge_needs_new_scan'
                            or not self.wait_for_contact_scan(self.contact_collision.diagnostic)):
                        return self._finish(False, 'push_aside:contact_motion_blocked')
                    command = np.zeros(3)
        return self._output_within_boundary(command)

    def _output_within_boundary(self, command):
        if self.world_boundary is not None:
            if not self._boundary_motion_fits(self.limiter.measured):
                inside = self._boundary_motion_fits(np.zeros(3))
                if not self.boundary_speed_limited or not inside:
                    self.events.append(dict(event='world_boundary_brake', time_s=self.now,
                                            position_xy=self.position[:2].tolist(), heading_rad=self.heading,
                                            measured_twist=self.limiter.measured.tolist(), footprint_inside=inside))
                if not inside:
                    return self._finish(False, 'world_boundary_stop')
                if self.phase == 'timed_push' and self.stroke_dispatched:
                    return self._finish(False, 'push_aside:boundary_brake_during_stroke')
                self.boundary_speed_limited = True
                command = np.zeros(3)
                self.limiter.accept(command, self.now)
                return command
            # Leave another control cycle to brake. A uniform reduction follows
            # a prefix of the translation/turn arc already checked for contact.
            reserve = 1 / self.config.get('tick_hz', 10.)
            if self._boundary_motion_fits(command, reserve):
                self.boundary_speed_limited = False
            else:
                lo, hi = 0., 1.
                for _ in range(8):
                    scale = (lo + hi) / 2
                    if self._boundary_motion_fits(command * scale, reserve):
                        lo = scale
                    else:
                        hi = scale
                if not self.boundary_speed_limited:
                    self.events.append(dict(event='world_boundary_speed_limited', time_s=self.now,
                                            requested=command.tolist(), scale=lo))
                self.boundary_speed_limited = True
                command = command * lo
        self.limiter.accept(command, self.now)
        return command

    def _boundary_motion_fits(self, twist, reserve=0.):
        braking = max(math.hypot(*twist[:2])/(2*self.limiter.linear_acceleration),
                      abs(twist[2])/(2*self.limiter.yaw_acceleration))
        return self.world_boundary.contains_motion(self.position[:2], self.heading, twist,
                                                   .60 + reserve + braking, self.body_corners)

    def _check_contact_motion(self, command, context):
        if self.contact_collision is None:
            return False
        pushing = self.skill is not None and self.skill.state in ('recheck_lid', 'engage', 'push', 'settle_push_progress', 'brake_after_push')
        if pushing and self.first_push and self.timed_face_push:
            pushing = self.skill.box_within_stopping_reach(context, command)
        return self.contact_collision(command, context, pushing=pushing)

    def _interaction_lease(self, recognition):
        if not self.execution.active or self.skill is None or self.contact_profile is None:
            return
        expiry = recognition.expires_at(self.skill.plan.box_id)
        self.interaction_command = self.execution.metadata(self.skill.state, self.now, expiry)
        if self.first_push and self.skill.contact_started is not None:
            speed = self.skill.config.push_max_speed
            self.interaction_command['limits'].update(max_vx=speed, max_vy=speed)
            if self.skill.near_at is not None:
                self.interaction_command['deadline'] = min(self.interaction_command['deadline'],
                                                          self.skill.near_at+self.skill.near_seconds)

    def _restore_navigation_motion(self):
        if self.first_push:
            for name in ('motion_backend', 'body_geometry', 'release_braking_margin', 'contact_offset'):
                if name in self.navigation_motion:
                    setattr(self.planner, name, self.navigation_motion[name])
                elif hasattr(self.planner, name):
                    delattr(self.planner, name)

    def wait_for_contact_scan(self, collision=None):
        """Keep this aligned trial and its original budget through a geometry stop."""
        if self.phase == 'first_push_wait_scan':
            return True
        if (not self.first_push or self.phase != 'skill' or not self.execution.active
                or self.skill is None or self.skill.state not in ('engage', 'push')):
            return False
        self.phase = 'first_push_wait_scan'
        self.layers.decision.update(skill_state='wait_at_box')
        self.execution.completed()
        event = dict(event='first_push_wait_scan', box_id=self.skill.plan.box_id, time_s=self.now)
        if collision is not None:
            event['contact_collision'] = dict(collision)
        self.events.append(event)
        return True

    def interaction_stopped(self, stopped_at=None):
        if self.phase == 'first_push_wait_scan':
            self.skill.resume_after = self.now if stopped_at is None else stopped_at
            self.execution.awaiting_stop = False  # rotate the writer segment, retain the same trial
            self.limiter.accept(np.zeros(3), self.skill.resume_after)
        completed = self.execution.awaiting_stop
        self.execution.stopped()
        self.interaction_command = None
        if completed:
            self._restore_after_contact()
            if self.phase == 'post_push_reobserve':
                self._release_timed_push(self.now if stopped_at is None else stopped_at)

    def _restore_after_contact(self, command=(0., 0., 0.)):
        self._restore_navigation_motion()
        self.velocity_limits = dict(max_vx=float(self.config['max_forward_speed']),
                                    max_vy=float(self.config['max_lateral_speed']),
                                    max_wz=float(self.config['max_yaw_speed']))
        self.limiter.limits = self.velocity_limits
        self.limiter.linear_acceleration = float(self.config['linear_acceleration'])
        self.limiter.yaw_acceleration = float(self.config['yaw_acceleration'])
        self.limiter.accept(command, self.now)

    def _brake(self):
        command, _ = checked_contact_turn_command(
            [0., 0., 0.], self.position, self.heading, self._sidestep_planner or self.planner,
            self.layers.current_boxes, self.limiter, self.now)
        return self._output(command)

    def _observe_box_candidate(self):
        if self.observation_hold is not None:
            key, deadline = self.observation_hold
            confirmed = key in self.box_memory.locations(self.now)
            if confirmed or self.now >= deadline:
                self.events.append(dict(event='box_observation_finished', time_s=self.now, object_id=key,
                                        reason='confirmed' if confirmed else 'timeout'))
                if not confirmed:
                    self.failed_candidate_views.setdefault(key, []).append((self.position[:2].copy(), self.heading))
                self.observation_hold = None
                self.phase = 'decide'
                self.next_decision = self.now
                return False
            return True
        if not (self.auto_face and self.phase == 'navigate' and self.goal_kind in ('frontier', 'task')):
            return False
        candidates = self.box_memory.observation_candidates(self.now)
        for key in sorted(candidates, key=lambda k: np.linalg.norm(self.position[:2]-candidates[k])):
            if key not in self.registered_ids or any(
                    np.linalg.norm(self.position[:2]-xy) < self.mapping_config.robot_radius
                    and abs(angle_error(self.heading, yaw)) < math.radians(30)
                    for xy, yaw in self.failed_candidate_views.get(key, ())):
                continue
            # Allow braking and both independent stationary observation windows.
            tracking = self.interaction.get('tracking', {})
            timeout = 1. + tracking.get('min_confirmations', 2)*tracking.get('stationary_window_s', 1.)
            self.observation_hold = key, self.now+timeout
            self.phase = 'observe_box_candidate'
            self.tracker = None
            self.layers.global_path = self.layers.local_path = ()
            self.layers.decision = dict(kind='wait', reason='confirming_box_candidate', object_id=key)
            self.events.append(dict(event='box_observation_started', time_s=self.now, object_id=key,
                                    candidate_xy=list(candidates[key])))
            return True
        return False

    def _use_contact_motion(self, profile):
        if self.first_push:
            SdkNavigationMotion(profile).bind(self.planner)
        self.velocity_limits = {
            'max_vx': min(self.velocity_limits['max_vx'], max(profile.max_forward_mps, profile.max_reverse_mps)),
            'max_vy': (profile.max_lateral_mps if self.timed_face_push else
                       min(self.velocity_limits['max_vy'], profile.max_lateral_mps)),
            'max_wz': min(self.velocity_limits['max_wz'], profile.max_yaw_rps)}
        self.limiter.limits = self.velocity_limits
        self.limiter.linear_acceleration = profile.linear_acceleration_mps2
        self.limiter.yaw_acceleration = profile.yaw_acceleration_rps2

    def _route(self, target):
        self._planning_boundary('global_route')
        with self.layers.global_planning() as boxes:
            start = self.position[:2]
            task_goal = self.goal is not None and tuple(target[:2]) == tuple(self.goal[:2])
            path = self.routes.plan(start, target, boxes, task_goal=task_goal)
        self.layers.global_path = path
        self.layers.local_path = ()
        self.layers.guidance_revision = self.layers.global_revision
        return path

    def _local_navigation_path(self):
        start = self.position[:2]
        goal_origin = self.goal_route_start if self.goal_kind == 'task' else None
        if goal_origin is not None and len(self.layers.global_path) > 1:
            # New scans or progress past a corner can open a direct finish.
            with self.layers.global_planning() as boxes:
                visible = world_segment_clear(start, self.goal, self.planner.config, route_blocked(self.planner, boxes))
            if visible and world_segment_clear(start, self.goal, self.planner.config,
                                               route_blocked(self.planner, self.layers.current_boxes)):
                self.layers.global_path = ((*self.goal[:2], 0.),)
                self.goal_route_start = goal_origin = tuple(start)
        return local_guidance_path(self.planner, start, self.layers.global_path, self.layers.current_boxes,
                                   self.heading, self.layers.local_radius, route_start=goal_origin)

    def _tracker_route_start_blocked(self, boxes):
        """Whether the route tracker will reject a segment from this pose.

        SmoothExplorationTracker checks route segments with the global route
        clearance applied to the current (local, 10 Hz) map. The decision's
        buffer exit uses the 1 Hz global map. When only the fresher local map
        puts the robot cell inside that clearance, the decision keeps choosing
        an ordinary route that the tracker refuses to start, forever.
        """
        scope = getattr(self.planner, 'planning_scope', 'local')
        try:
            self.planner.planning_scope = 'global'
            return bool(route_blocked(self.planner, boxes)[self.planner.cell(self.position[:2])])
        finally:
            self.planner.planning_scope = scope

    def _tracker_view_buffer_exit(self, boxes, local_free):
        """Run the same body-checked buffer exit in the tracker's own view."""
        scope = getattr(self.planner, 'planning_scope', 'local')
        try:
            self.planner.planning_scope = 'global'
            return decision_buffer_recovery(
                self.position[:2], self.heading, self.planner, boxes, self.goal[:2], self.heading,
                local_free=local_free, local_boxes=boxes, require_goal_connection=False,
                before_search=lambda: self._planning_boundary('decision_buffer_recovery'))
        finally:
            self.planner.planning_scope = scope

    def _planning_boundary(self, reason):
        # The live controller installs this hook; offline replay/simulation
        # keep their synchronous algorithm. A yield occurs BEFORE mutations.
        if self.before_planning is not None:
            self.before_planning(reason)

    def _tracker(self, path, *, short_goal=False):
        box_stage = short_goal and self.phase == 'box_approach' and self.direct_push is not None
        return SmoothExplorationTracker(
            self.position[:2], path, self.limiter,
            max_forward=float(self.config.get('max_forward_speed', .5)),
            max_lateral=float(self.config.get('max_lateral_speed', .18)),
            final_goal_slow_radius=.30 if short_goal else float(self.config.get('final_goal_slow_radius', .75)),
            final_task_goal=None if short_goal else self.goal[:2],
            goal_stop_response_s=self.contact_profile.translation_stop_seconds if box_stage else None)

    def _reject_failed_frontier(self, detail):
        if self.goal_kind not in ('frontier', 'box_view') or not detail.get('needs_replan'):
            return False
        failure = self.selector.consume_execution_failure(self.endpoint, self.layers.observed.sum(), detail)
        if failure is None:
            return False
        self.events.append({'event': 'frontier_execution_rejected', 'time_s': self.now, **failure})
        self.tracker = self._prepared_tracker = self.endpoint = None
        self.layers.global_path = self.layers.local_path = ()
        self.limiter.clear_guidance(self.position, self.now)
        self.phase = 'replan_frontier'
        self.next_decision = self.now
        return True

    def _preview_tracker(self, tracker):
        try:
            _, detail = tracker.action(self.position[:2], self.heading, self.planner, self.layers.current_boxes)
            return detail
        finally:
            # A preview never seeds the next command with unsent speed.
            self.limiter.accept(np.zeros(3), self.now)

    def prepare_tracking(self, recognition=None):
        """Check the first local maneuver on the stopped robot's measured map."""
        if self.waiting_for_field_scan:
            return
        while True:
            if self.phase == 'replan_frontier':
                # Each rejected destination is excluded on this snapshot. The
                # selector eventually returns another action or an explicit wait.
                self.phase = 'decide'
                self._decide(recognition)
                continue
            tracker = self.tracker
            if self.phase != 'navigate' or tracker is None or tracker is self._prepared_tracker:
                return
            self.last_tracking = self._preview_tracker(tracker)
            if self.goal_kind in ('frontier', 'box_view') and self.selector.execution_failure_reason(self.last_tracking):
                # The Voronoi guide can add a corner to a short approach.
                # Try the selector's A* route on the current observed map too.
                with self.layers.global_planning() as boxes:
                    path = self.planner.path(self.position[:2], self.endpoint, boxes)
                if path and [tuple(pt[:2]) for pt in path] != [tuple(pt[:2]) for pt in self.path]:
                    self.limiter.clear_guidance(self.position, self.now)
                    alternate = self._tracker(path, short_goal=True)
                    detail = self._preview_tracker(alternate)
                    if detail.get('body_motion_safe') and not detail.get('needs_replan'):
                        self.tracker = alternate
                        self.layers.global_path, self.layers.local_path = path, ()
                        self.last_tracking, self.last_replan = detail, self.now
            if not self._reject_failed_frontier(self.last_tracking):
                self._prepared_tracker = self.tracker
                return

    def _within_goal_tolerance(self):
        return np.linalg.norm(self.position[:2] - self.goal[:2]) < self.config.get('success_distance', .25)

    def _task_route_available(self):
        """Check observed connectivity before stopping to compare actual pushes."""
        start, goal = self.planner.cell(self.position[:2]), self.planner.cell(self.goal[:2])
        if not self.planner.valid_cell(start) or not self.planner.valid_cell(goal):
            return False
        if not self.layers.global_observed[start] or not self.layers.global_observed[goal]:
            return False

        def connected(boxes):
            # Four neighbors match A* with diagonal corner cutting prohibited.
            blocked = self.planner.blocked(boxes)
            if blocked[start] or blocked[goal]:
                return False
            components, _ = label(~blocked)
            return bool(components[start] == components[goal])

        eligible = self.planner.interactable_ids
        with self.layers.global_planning() as boxes:
            fixed = [box for box in boxes if box.id not in eligible]
            if not connected(fixed):
                return False
            if len(fixed) == len(boxes) or connected(boxes):
                return True
        # The field robot stops to evaluate its push faces. Retry from a new
        # cell or after the cooldown. The shared selector also retries on a map revision.
        key = (start, goal, frozenset(eligible), None if self.auto_face else self.layers.global_revision)
        if self._failed_push_probe is not None:
            previous, retry_at = self._failed_push_probe
            if key == previous and self.now < retry_at:
                return False
        self._planning_boundary('frontier_reconsideration')
        if self.auto_face:
            plan, _, _ = self._auto_push_options()
            feasible = plan is not None and plan.continuation.frontier_xy is None
        else:
            feasible = self.selector.task_decision(self.layers, self.position[:2], self.goal[:2]) is not None
        self._failed_push_probe = None if feasible else (key, self.now + 5.)
        return feasible

    def _reset_subnavigation(self):
        self.subtracker = self.subtarget = self.sub_started = None
        self.sub_retry_at = -math.inf
        self.sub_reached = False
        self.sub_arrival.reset()

    def _direct_stage_tolerance(self, target):
        radius = self.direct_push['stage_arrival_m']
        delta = target - self.position[:2]
        distance = np.linalg.norm(delta)
        if distance <= radius:
            return radius
        plan = self.box_approach
        # In field traces the trunk moved back about 6 cm on braking. Allow up
        # to one map cell of recoil only after a stop has already been requested.
        recoil = min(radius, self.planner.resolution) if self.sub_arrival.braking else 0.
        if abs(delta @ plan.direction) > 2 * radius + recoil:
            return radius
        box = self.layers.detected_boxes[plan.box_id]
        if box.local_dimensions is None or box.orientation is None:
            return radius
        yaw = math.atan2(plan.direction[1], plan.direction[0])
        gap, offset, half_width, across = nose_landing(box, plan.direction, self.position, yaw,
                                                      self.contact_profile.nose_offset_m)
        # Approaching from the side can leave more lateral than longitudinal
        # error. Use the same body/face overlap band as direct alignment.
        nearby = max(2 * radius, half_width + self.contact_profile.foot_half_width_m)
        if distance > nearby + recoil or not 0. <= gap <= self.direct_push['max_standoff_m']:
            return radius
        boxes = self.layers.current_boxes
        end_yaw = self.heading + angle_error(yaw, self.heading)
        if not measured_pivot_clear(self.planner, boxes, self.position, self.heading, end_yaw):
            return radius
        # Check the same centering move that direct alignment would request,
        # then the extra forward travel from this pose to the planned stand-off.
        start = self.position[:2]
        if abs(offset) > max(.02, half_width - self.direct_push['landing_margin_m']):
            centered = start - offset * across
            if (not self.direct_push['max_lateral_corrections']
                    or not measured_translation_clear(self.planner, boxes, start, yaw, centered)):
                return radius
            start = centered
        travel = max(0., float((target - start) @ plan.direction))
        end = start + travel * np.asarray(plan.direction)
        if measured_translation_clear(self.planner, boxes, start, yaw, end):
            return nearby + recoil if self.sub_arrival.braking else 1.5 * radius
        return radius

    def _subnavigation(self, target):
        target = np.asarray(target[:2], float)
        if self.subtarget is None or np.linalg.norm(target-self.subtarget) > .02:
            self._reset_subnavigation()
            self.subtarget, self.sub_started = target.copy(), self.now
            self.sub_arrival = ObservedSubgoalArrival()
            if self.timed_face_push and self.box_approach is not None:
                plan = self.box_approach
                if plan.approach_path and np.allclose(target, plan.approach_xy):
                    self.subtracker = self._tracker(plan.approach_path, short_goal=True)
                tangent = np.array([-plan.direction[1], plan.direction[0]])
                if self.direct_push is None and (self.rejected_stages or abs((target - plan.initial_xy) @ tangent) > .05):
                    # Walking 16 cm short of a side stage leaves another
                    # whole stride for the near-box sidestep to recover.
                    self.sub_arrival.tolerance = SIDE_STAGE_ARRIVAL_M
        if self.now-self.sub_started > float(self.config.get('subnavigation_timeout_s', 80.)):
            return self._output(np.zeros(3)), False, 'subnavigation_timeout'
        direct_stage = self.phase == 'box_approach' and self.direct_push is not None and self.box_approach is not None
        if direct_stage:
            if self.sub_arrival.braking and np.any(self.limiter.command):
                # A quiet body can still be leaning against an active gait request.
                # Start the measured settle only once the brake has ramped to zero.
                self.sub_arrival.stop.reset()
                return self._brake(), False, None
            self.sub_arrival.tolerance = self._direct_stage_tolerance(target)
        arrival = self.sub_arrival.update(target, self.position, self.linear, self.angular, self.tilt, self.now,
                                         heading=self.heading, command=self.limiter.command)
        reached = arrival['subgoal_reached']
        if arrival['replan']:
            self.subtracker = None
            # The stop gate measured a stationary robot just outside the
            # tight walking target. Check this pose before routing there again.
            if (self.direct_push is None and self.timed_face_push and self.box_approach is not None
                    and self.sub_arrival.tolerance == SIDE_STAGE_ARRIVAL_M
                    and arrival['subgoal_error_m'] <= NEARBY_TURN_RADIUS_M
                    and not self._at_rejected_stage()
                    and np.linalg.norm(self.limiter.command[:2]) < .03 and abs(self.limiter.command[2]) < .06
                    and self.planner.nearby_side_stage_clear(self.position, self.heading, self.box_approach,
                                                             self.layers.current_boxes, self.contact_profile)):
                reached = True
        if arrival['subgoal_braking'] or reached:
            if reached:
                if arrival['replan'] or (direct_stage and arrival['subgoal_error_m'] >= self.direct_push['stage_arrival_m']):
                    self.events.append(dict(event='box_turn_from_nearby_stage', time_s=self.now,
                                            box_id=self.box_approach.box_id, stage_error_m=arrival['subgoal_error_m'],
                                            position_xy=self.position[:2].tolist(), target_xy=target.tolist()))
                self.limiter.clear_guidance(self.position, self.now)
            return self._brake(), reached, None
        if self.subtracker is None:
            if self.box_approach is not None and self.now < self.sub_retry_at:
                return self._brake(), False, None
            path = self._route(target)
            if not path:
                self.sub_retry_at = self.now + self.layers.global_period
                return self._brake(), False, None
            self.subtracker = self._tracker(path, short_goal=True)
        action, detail = self.subtracker.action(self.position[:2], self.heading, self.planner, self.layers.current_boxes)
        self.last_tracking = detail
        if self.timed_face_push and self.phase == 'box_approach' and self.box_approach is not None:
            delta = target - self.position[:2]
            distance = float(np.linalg.norm(delta))
            self.layers.decision['stage_tracking'] = dict(stage_error_m=distance,
                desired=detail.get('desired_command'), applied=action['move_by_speed'],
                measured_body_mps=self.linear[:2].tolist(), stalled=bool(detail.get('execution_stalled')))
            direction = np.asarray(self.box_approach.direction)
            local_target = detail.get('target')
            if self.direct_push is not None:
                blocked = (detail.get('execution_stalled') or detail.get('needs_replan')
                           or detail.get('emergency_collision_stop') or detail.get('measured_braking_space_blocked'))
                if blocked and self.sub_arrival.tolerance > self.direct_push['stage_arrival_m']:
                    # The path tracker cannot creep the last few cm; stop and turn here.
                    self.sub_arrival.braking = True
                    self.sub_arrival.stop.reset()
                    return self._brake(), False, None
            elif (local_target is not None and distance <= self.subtracker.final_goal_slow_radius
                    and np.linalg.norm(target - local_target) < .01):
                can_turn = not self._at_rejected_stage() and self.planner.nearby_side_stage_clear(
                    self.position, self.heading, self.box_approach, self.layers.current_boxes, self.contact_profile)
                stalled = detail.get('execution_stalled')
                if can_turn or (stalled and abs(delta @ direction) < abs(delta @ [-direction[1], direction[0]])):
                    self.stage_sidestep = SdkSidestep(target, self.sub_arrival.tolerance, self.now, self.contact_profile)
                    self.phase = 'box_stage_brake'
                    self.layers.decision.update(skill_state=self.phase)
                    self.events.append(dict(event='box_stage_stalled' if stalled else 'box_stage_in_turn_range',
                                            time_s=self.now, box_id=self.box_approach.box_id,
                                            position_xy=self.position[:2].tolist(), target_xy=target.tolist(),
                                            **self.layers.decision['stage_tracking']))
                    return self._brake(), False, None
        if detail.get('needs_replan'):
            self.subtracker = None
            self.sub_retry_at = self.now + self.layers.global_period
        return self._output(action['move_by_speed']), False, None

    def _stage_faces_box(self):
        plan = self.box_approach
        box = self.layers.detected_boxes[plan.box_id]
        forward = np.array([math.cos(self.heading), math.sin(self.heading)])
        if forward @ plan.direction < math.cos(SHORT_END_SETTLED_YAW_TOLERANCE):
            return False
        nose = self.position[:2] + self.contact_profile.nose_offset_m * forward
        gap, landing = face_intersection(box, np.asarray(plan.direction), nose, forward)
        limit = face_landing_limit(face_dimensions(box, plan.direction)[1])
        return .20 <= gap <= SHORT_END_MAX_STANDOFF_M and abs(landing) <= limit + 1e-9

    def _walk_fixed_stage(self, stage, heading):
        if self.phase == 'box_stage_translate' and stage.progress_at is None and self._stage_faces_box():
            self.phase = 'box_stage_brake'
            stage.stop.reset()
        if self.phase == 'box_stage_brake':
            command = self._brake()
            if command is not None and stage.stopped(command, self.position, self.linear, self.angular, self.tilt, self.now):
                if self.stage_retry_reason:
                    return self._relocate_upper_stage(self.stage_retry_reason, command)
                self._use_contact_motion(face_turn_profile(self.contact_profile, self.config['max_yaw_speed']))
                boxes = self.layers.current_boxes
                end = self.heading + angle_error(heading, self.heading)
                if not self._at_rejected_stage() and (self._stage_faces_box() or self.planner.nearby_side_stage_clear(
                        self.position, self.heading, self.box_approach, boxes, self.contact_profile)):
                    self.stage_sidestep = None
                    self.events.append(dict(event='box_turn_from_nearby_stage', time_s=self.now,
                                            box_id=self.box_approach.box_id, position_xy=self.position[:2].tolist(),
                                            target_xy=stage.target.tolist(),
                                            stage_error_m=float(np.linalg.norm(stage.target-self.position[:2]))))
                elif not body_rotation_clear(self.planner, boxes, self.position, self.heading, end):
                    return self._relocate_upper_stage('turn_blocked', command)
                elif not body_translation_recovery_clear(self.planner, boxes, self.position, end, stage.target):
                    return self._relocate_upper_stage('sidestep_blocked', command)
                stage.stop.reset()
                self.box_turn_started, self.box_turn = self.now, None
                self.phase = 'box_turn'
                self.layers.global_path = self.layers.local_path = ()
                self.layers.decision.update(skill_state=self.phase)
            return command
        if abs(angle_error(heading, self.heading)) > TRIAL_YAW_TOLERANCE:
            self.phase = 'box_stage_brake'
            stage.braking = False
            stage.stop.reset()
            self.layers.decision.update(skill_state=self.phase)
            return self._brake()
        command, arrived, detail = stage.move(self.position, self.heading, self._sidestep_planner or self.planner,
            self.layers.current_boxes,
            self.limiter, self.now, self.linear, self.angular, self.tilt)
        self.layers.decision.update(stage_tracking=detail)
        if (detail['limited_by_sweep'] and not detail['braking']
                and detail['measured_closing_mps'] < self.contact_profile.min_translation_mps
                and not np.any(command[:2])):
            return self._stop_to_change_stage('sidestep_blocked')
        if detail['stalled'] and not arrived:
            return self._stop_to_change_stage('no_progress')
        if arrived:
            self.events.append(dict(event='box_stage_reached_after_sidestep', time_s=self.now, box_id=self.box_approach.box_id,
                                    target_xy=stage.target.tolist(), position_xy=self.position[:2].tolist(), **detail))
            self.stage_sidestep = self.box_turn = None
            self._use_contact_motion(face_turn_profile(self.contact_profile, self.config['max_yaw_speed']))
            self.box_turn_started = self.now
            self.phase = 'box_turn'
            self.layers.decision.update(skill_state=self.phase)
        self.field_sidestep = detail['field_sidestep']
        return self._output(command)

    def _at_rejected_stage(self):
        return any(np.linalg.norm(self.position[:2] - xy) <= SIDE_STAGE_ARRIVAL_M for xy in self.rejected_stages)

    def _stop_to_change_stage(self, reason):
        self.stage_retry_reason = reason
        self.stage_sidestep = SdkSidestep(self.box_approach.approach_xy, SIDE_STAGE_ARRIVAL_M, self.now, self.contact_profile)
        self.phase = 'box_stage_brake'
        self.layers.decision.update(skill_state=self.phase, interaction_allowed=False)
        return self._brake()

    def _recover_box_turn(self, reason, target_heading):
        if not self.auto_face:
            return self._finish(False, 'push_aside:'+reason)
        self.events.append(dict(event='box_turn_retry', time_s=self.now, box_id=self.box_approach.box_id,
                                reason=reason, target_heading_deg=math.degrees(target_heading),
                                measured_heading_deg=math.degrees(self.heading),
                                error_deg=math.degrees(angle_error(target_heading, self.heading))))
        return self._stop_to_change_stage(reason)

    def _relocate_upper_stage(self, reason, command):
        """After a measured stop, try another reachable station on the same face."""
        self._planning_boundary('automatic_face_reposition' if self.auto_face else 'upper_short_end_reposition')
        plan = self.box_approach
        failed = np.asarray(plan.approach_xy) - self.box_turn_backoff*np.asarray(plan.direction)
        self.rejected_stages.extend((failed, self.position[:2].copy()))
        stage, path = self.planner.alternate_upper_stage(self.position[:2], self.layers.current_boxes,
                                                         self.contact_profile, plan, self.rejected_stages)
        self.events.append(dict(event='box_stage_reposition', time_s=self.now, box_id=plan.box_id, reason=reason,
                                old_target=failed.tolist(), new_target=None if stage is None else stage.tolist()))
        if stage is None:
            return self._reject_push_face('fixed_stage_'+reason)
        self.box_approach = replace(plan, approach_xy=tuple(stage), approach_path=path)
        self.box_turn_backoff = 0.
        self.stage_retry_reason = None
        self.stage_sidestep = self.box_turn = None
        self._restore_after_contact(command)
        self._reset_subnavigation()
        self.phase = 'box_approach'
        self.layers.global_path = path
        self.layers.decision.update(approach_xy=stage.tolist(), skill_state=self.phase)
        return command

    def _approach_box_face(self, recognition):
        plan = self.box_approach
        if not self.full_motion_feedback or plan.box_id not in self.layers.detected_boxes:
            return self._finish(False, 'push_aside:box_approach_inputs_unavailable')
        if self.direct_push is not None and self.phase in ('box_turn', 'direct_align'):
            # At the face: no box re-checks, no stage changes. Turn, centre, push.
            return self._direct_turn_step(plan) if self.phase == 'box_turn' else self._direct_align_step(plan, recognition)
        anchor_box = self.layers.approach_reference
        guide = self.guidance_poses.get(plan.box_id)
        changed = (guide.moved_from(plan, self.now) if guide is not None and guide.box is not None
                   else anchor_box is not None and self.layers.detected_boxes[plan.box_id] is not anchor_box)
        if changed:
            velocity = self._brake()
            if velocity is None:
                return None
            self.events.append(dict(event='box_approach_geometry_changed', time_s=self.now, box_id=plan.box_id))
            self.layers.approach_reference = self.box_approach = self.box_turn = None
            self.stage_sidestep = None
            self._restore_after_contact(velocity)
            self._reset_subnavigation()
            self.phase = 'decide'
            self.next_decision = self.now + self.layers.global_period
            return velocity

        direction = np.asarray(plan.direction)
        heading = math.atan2(direction[1], direction[0])
        tolerance = SHORT_END_YAW_TOLERANCE if self.timed_face_push else TRIAL_YAW_TOLERANCE
        settled_tolerance = SHORT_END_SETTLED_YAW_TOLERANCE if self.timed_face_push else tolerance
        anchor = np.asarray(plan.approach_xy)
        stage = self.stage_sidestep
        if stage is not None:
            if self.now - stage.started >= self.config.get('subnavigation_timeout_s', 80.):
                return self._finish(False, 'push_aside:fixed_stage_no_progress')
            if self.tilt >= self.contact_profile.max_tilt_degrees:
                return self._finish(False, 'push_aside:robot_unstable')
            if self.phase in ('box_stage_brake', 'box_stage_translate'):
                return self._walk_fixed_stage(stage, heading)
        if self.phase == 'box_approach':
            velocity, arrived, failed = self._subnavigation(anchor - self.box_turn_backoff*direction)
            if velocity is None:
                return None
            if failed:
                self.events.append(dict(event='box_approach_failed', time_s=self.now,
                                        box_id=plan.box_id, reason=failed))
                if self.auto_face:
                    return self._reject_push_face(failed)
                self.box_approach = self.layers.approach_reference = None
                self.phase = 'decide'
                self.next_decision = self.now + self.layers.global_period
                return velocity
            if arrived and self.direct_push is not None:
                self._use_contact_motion(face_turn_profile(self.contact_profile, self.config['max_yaw_speed']))
                self.box_turn, self.box_turn_started = None, self.now
                self.direct_corrections, self.direct_sidestep = 0, None
                self.phase = 'box_turn'
                self._reset_subnavigation()
                self.layers.global_path = self.layers.local_path = ()
                self.layers.decision.update(skill_state=self.phase)
                return velocity
            if arrived:
                profile = face_turn_profile(self.contact_profile, self.config['max_yaw_speed'])
                self._use_contact_motion(profile)
                # Check the entire shortest turn at the actual stopped pose.
                backoff = self.planner.turn_standoff(self.position, self.heading, plan, self.layers.current_boxes,
                                                    self.box_turn_backoff, self.sub_arrival.tolerance, settled_tolerance)
                if backoff is None:
                    if self.timed_face_push:
                        return self._relocate_upper_stage('turn_blocked', velocity)
                    return self._finish(False, 'push_aside:box_face_turn_blocked')
                if backoff != self.box_turn_backoff:
                    self.box_turn_backoff = backoff
                    stage = (anchor - backoff*direction).tolist()
                    self.events.append(dict(event='box_face_turn_reposition', time_s=self.now,
                                            box_id=plan.box_id, target_xy=stage))
                    self.layers.decision.update(turn_clear=False, turn_stage_xy=stage)
                    self._restore_after_contact(velocity)
                    self._reset_subnavigation()
                    return velocity
                self.box_turn_started = self.now
                self.phase = 'box_turn'
                self._reset_subnavigation()
                self.layers.global_path = self.layers.local_path = ()
                self.layers.decision.update(skill_state=self.phase)
            return velocity

        if self.phase == 'box_confirm':
            if abs(angle_error(heading, self.heading)) > settled_tolerance:
                if self.box_heading_outside_since is None:
                    self.box_heading_outside_since = self.now
                if self.timed_face_push and self.now - self.box_heading_outside_since < self.contact_profile.settle_seconds:
                    return self._brake()
                # The stopped scan wait is not active turning time. Preserve the
                # time already spent turning if the heading drifts a second time.
                self.box_turn_started += self.now - self.box_aligned_at
                self.box_turn = None
                self.phase = 'box_turn'
                self.layers.decision.update(skill_state=self.phase)
            else:
                self.box_heading_outside_since = None
        if self.phase == 'box_turn':
            if self.tilt >= self.contact_profile.max_tilt_degrees:
                return self._finish(False, 'push_aside:robot_unstable')
            if self.now - self.box_turn_started >= PushAsideConfig.max_turn_seconds:
                return self._recover_box_turn('box_face_turn_timeout', heading)
            if self.box_turn is None:
                self.box_turn = SdkHeadingTrim(heading, tolerance, acceptance_tolerance=settled_tolerance,
                                               profile=self.planner.motion_backend.profile, compensate_rebound=self.timed_face_push)
            command, aligned, detail = self.box_turn.update(
                self.position, self.heading, self.planner, self.layers.current_boxes,
                self.limiter, self.now, self.linear, self.angular, self.tilt)
            self.layers.decision.update(target_heading_rad=heading, heading_error_rad=detail['heading_error_rad'],
                                        turn_clear=detail['body_motion_safe'], turn_mode=detail['mode'],
                                        measured_rebound_rad=detail['measured_rebound_rad'],
                                        turn_no_progress_s=detail['seconds_without_progress'],
                                        requested_yaw_rps=float(command[2]), measured_yaw_rps=float(self.angular[2]))
            if self.box_turn.failed:
                if self.box_turn.failed == 'sdk_heading_stalled':
                    return self._recover_box_turn(self.box_turn.failed, heading)
                return self._finish(False, 'push_aside:'+self.box_turn.failed)
            if aligned:
                if stage is not None and self._stage_faces_box():
                    self.stage_sidestep = stage = None
                if stage is not None:
                    if not body_translation_recovery_clear(self.planner, self.layers.current_boxes, self.position,
                                                           self.heading, stage.target):
                        return self._stop_to_change_stage('sidestep_blocked')
                    stage.progress_at = None
                    self.phase = 'box_stage_translate'
                    # The SDK writer and approach slew limiter both use the navigation
                    # acceleration here. Check the stopping sweep with that same ramp.
                    self._use_contact_motion(self.contact_profile)
                    self.limiter.linear_acceleration = self.config['linear_acceleration']
                    self.layers.decision.update(skill_state=self.phase)
                    return self._output(command)
                self.box_aligned_at = self.now
                self.box_heading_outside_since = None
                self.phase = 'box_confirm'
                self.layers.decision.update(skill_state=self.phase)
                self.events.append(dict(event='box_face_aligned', time_s=self.now, box_id=plan.box_id,
                                        heading_error_rad=detail['heading_error_rad']))
            return self._output(command)

        location = self._stationary_box(plan.box_id)
        if location is not None:
            from deploy.perception.registered_boxes import registry_digest
            reference = self.interaction['registry_reference']
            permission = location.push_permission(reference, registry_digest(self.interaction['boxes'], reference))
            self.events.append(dict(event='box_face_from_map', time_s=self.now, box_id=plan.box_id,
                                    box_observed_at=location.captured_at, aligned_at=self.box_aligned_at))
            return self._start_push_skill(plan, permission, recognition, box=location.box)
        permission = self._permission(plan.box_id, recognition, plan.direction)
        if permission is not None:
            stamp = recognition.snapshot(self.now)[plan.box_id]['latest_at']
            if stamp is not None and stamp > self.box_aligned_at:
                self.events.append(dict(event='box_face_confirmed', time_s=self.now, box_id=plan.box_id,
                                        scan_at=stamp, aligned_at=self.box_aligned_at))
                return self._start_push_skill(plan, permission, recognition)
        if self.now - self.box_aligned_at >= PushAsideConfig.max_alignment_seconds:
            # One other reachable viewpoint on this face may expose the lid.
            # Keep the stopped-scan requirement at the new station as well.
            if self.auto_face and not self.rejected_stages:
                return self._stop_to_change_stage('no_fresh_box_face_after_turn')
            return self._reject_push_face('no_fresh_box_face_after_turn')
        return self._brake()

    # -- interaction.direct_push: turn, centre at most a few times, push ---------------

    def _direct_output(self, command):
        command = checked_velocity(np.asarray(command, float), self.velocity_limits)
        if self.direct_push['ignore_collision']:
            self.limiter.accept(command, self.now)
            return command
        return self._output(command)

    def _direct_box(self, box_id):
        """Newest measured pose: this scan's registered fit, else the mapped location."""
        box = self.current_proposals.get(box_id)
        return box if box is not None else self.layers.detected_boxes.get(box_id)

    def _direct_turn_step(self, plan):
        if self.tilt >= self.contact_profile.max_tilt_degrees:
            return self._finish(False, 'push_aside:robot_unstable')
        heading = math.atan2(plan.direction[1], plan.direction[0])
        if self.box_turn is None:
            self.box_turn = DirectTurn(heading, self.direct_push, self.contact_profile, self.now)
        command, status, detail = self.box_turn.update(self.heading, float(self.angular[2]), self.position,
                                                       self.linear, self.angular, self.tilt, self.now)
        self.layers.decision.update(target_heading_rad=heading, heading_error_rad=detail['heading_error_rad'],
                                    turn_mode='direct', turn_clear=True, requested_yaw_rps=float(command[2]),
                                    measured_yaw_rps=float(self.angular[2]))
        if status == 'timeout':
            self.events.append(dict(event='box_turn_retry', time_s=self.now, box_id=plan.box_id, reason='direct_turn_timeout',
                                    target_heading_deg=math.degrees(heading), measured_heading_deg=math.degrees(self.heading),
                                    error_deg=math.degrees(detail['heading_error_rad'])))
            return self._reject_push_face('direct_turn_timeout')
        if status == 'done':
            self.events.append(dict(event='box_face_aligned', time_s=self.now, box_id=plan.box_id, mode='direct',
                                    heading_error_rad=detail['heading_error_rad'], turn_cycles=detail['turn_cycles']))
            self.box_turn = None
            self.box_aligned_at = self.now
            self.phase = 'direct_align'
            self.layers.decision.update(skill_state=self.phase)
            return self._direct_output(np.zeros(3))
        return self._direct_output(command)

    def _direct_align_step(self, plan, recognition):
        """Aligned: centre the nose on the face if needed, then push. Never re-select the face."""
        settings = self.direct_push
        if self.direct_sidestep is not None:
            command, done, detail = self.direct_sidestep.update(self.position, self.heading, self.linear,
                                                                self.angular, self.tilt, self.now)
            self.layers.decision.update(direct_sidestep=detail)
            if not done:
                # Pure lateral strides go to the writer unramped and are held briefly.
                self.field_sidestep = bool(np.any(command))
                return self._direct_output(command)
            self.events.append(dict(event='direct_sidestep_finished', time_s=self.now, box_id=plan.box_id,
                                    moved_m=detail['sidestep_moved_m'], target_m=detail['sidestep_target_m']))
            self.direct_sidestep = None
        box = self._direct_box(plan.box_id)
        if box is None or box.orientation is None or box.local_dimensions is None:
            return self._reject_push_face('direct_push_box_unavailable')
        gap, landing, half_width, across = nose_landing(box, plan.direction, self.position, self.heading,
                                                        self.contact_profile.nose_offset_m)
        limit = max(.02, half_width - settings['landing_margin_m'])
        heading_error = angle_error(math.atan2(plan.direction[1], plan.direction[0]), self.heading)
        self.layers.decision.update(nose_gap_m=gap, landing_offset_m=landing, landing_limit_m=limit)
        if not math.isfinite(gap):
            return self._reject_push_face('direct_push_not_facing_box')
        corrections_left = self.direct_corrections < settings['max_lateral_corrections']
        if abs(heading_error) > math.radians(settings['settled_yaw_tolerance_deg']) and corrections_left:
            # A sidestep twisted the body; turn back before the next stride or the push.
            self.phase, self.box_turn, self.box_turn_started = 'box_turn', None, self.now
            self.layers.decision.update(skill_state=self.phase)
            return self._direct_output(np.zeros(3))
        if abs(landing) > limit and corrections_left:
            shift = -landing
            if not settings['ignore_collision'] and not body_translation_recovery_clear(
                    self.planner, self.layers.current_boxes, self.position, self.heading,
                    self.position[:2] + shift * across):
                corrections_left = False
            else:
                self.events.append(dict(event='box_landing_outside_face', time_s=self.now, box_id=plan.box_id,
                                        landing_offset_m=landing, allowed_offset_m=limit, will_recenter=True,
                                        completed_corrections=self.direct_corrections, mode='direct'))
                self.direct_corrections += 1
                self.direct_sidestep = DirectSidestep(shift, across, self.position, self.heading, settings,
                                                      self.contact_profile, self.now)
                return self._direct_align_step(plan, recognition)
        body_half_width = self.contact_profile.foot_half_width_m
        if abs(landing) > half_width + body_half_width:
            # The body would walk past the box: this face cannot be pushed from here.
            return self._reject_push_face('direct_push_misses_face')
        if abs(landing) > limit:
            self.events.append(dict(event='direct_push_off_centre', time_s=self.now, box_id=plan.box_id,
                                    landing_offset_m=landing, allowed_offset_m=limit))
        return self._start_direct_push(plan, recognition, box)

    def _start_direct_push(self, plan, recognition, box):
        from deploy.perception.registered_boxes import registry_digest
        reference = self.interaction['registry_reference']
        digest = registry_digest(self.interaction['boxes'], reference)
        location = self._stationary_box(plan.box_id)
        mapped_at = None
        if location is not None:
            permission, mapped_at = location.push_permission(reference, digest), location.captured_at
        else:
            permission = self._permission(plan.box_id, recognition, plan.direction)
            if permission is None:
                # The planner selected this registered box from the map; push on that provenance.
                mapped_at = self.now
                permission = InteractionPermission(plan.box_id, 'box', 'push_aside', (f'box_map:{plan.box_id}:{mapped_at}',),
                                                   (), mapped_at, 'registered_box_map', reference, digest)
        self.skill = create_push_skill(permission, plan, self.task_start, self.goal[:2], self.contact_profile,
                                       config=self._push_skill_config(), timed_face_push=True)
        self.skill.stop_displacement = plan.push_distance
        self.skill.mapped_box_at = mapped_at
        self._use_contact_motion(self.contact_profile)
        self.box_approach = self.box_turn = self.direct_sidestep = None
        self.layers.approach_reference = None
        self.tracker = None
        self._reset_subnavigation()
        self.phase = 'skill'
        self.layers.decision.update(skill_state='direct_push')
        context = SkillContext(
            self.now, self.position, self.heading, self.linear, float(self.angular[2]), self.tilt, True, box,
            self.layers.current_boxes, self.planner, self.layers, self.limiter,
            body_angular_velocity=self.angular, orientation=self.orientation, box_observed_at=mapped_at)
        self.events.append(dict(event='direct_push_start', time_s=self.now, box_id=plan.box_id,
                                corrections=self.direct_corrections, push_direction=list(plan.direction),
                                permission_source=permission.source))
        return self._start_timed_push(context)

    def _skill_step(self, recognition):
        object_id = self.skill.plan.box_id
        if self.timed_face_push:
            self.limiter.linear_acceleration = (self.config['linear_acceleration']
                if self.skill.state == 'align_lateral' else self.contact_profile.linear_acceleration_mps2)
        preparing = self.first_push and self.skill.contact_started is None
        alignment_box = self.skill.alignment_box if self.timed_face_push else None
        location = self._stationary_box(object_id) if preparing and alignment_box is None else None
        mapped_box = alignment_box if location is None else location.box
        permission = None if mapped_box is not None else self._skill_permission(recognition)
        if permission is None and not preparing:
            if self.first_push and self.execution.active:
                # A zero request may use the unexpired old lease, never extend it.
                lease = self.interaction_command
                if lease and min(lease['source_expires_at'], lease['deadline'])-self.now > .10:
                    return self._output(np.zeros(3))
                if self.wait_for_contact_scan():
                    return self._output(np.zeros(3))
                self.skill.stop_trial(self.now, self.position, 'waiting_for_new_face_scan')
                return self._stop_first_push()
            return self._finish(False, 'push_aside:live_geometry_or_recognition_lost')
        target = mapped_box if mapped_box is not None else (
            self.current_proposals[object_id] if permission else self.layers.detected_boxes.get(object_id))
        if target is None:
            return self._finish(False, 'push_aside:box_location_unavailable')
        current_boxes = [target if box.id == object_id else box for box in self.layers.current_boxes]
        source = recognition.snapshot(self.now).get(object_id, {}) if permission else {}
        if self.timed_face_push and alignment_box is None:
            self.skill.mapped_box_at = location.captured_at if location is not None else None
        box_observed_at = (self.skill.mapped_box_at if self.timed_face_push and mapped_box is not None
                           else source.get('latest_at'))
        context = SkillContext(
            self.now, self.position, self.heading, self.linear, float(self.angular[2]), self.tilt,
            self._stable_for_motion,
            target, current_boxes, self._sidestep_planner or self.planner, self.layers, self.limiter, self.sub_reached,
            body_angular_velocity=self.angular, orientation=self.orientation, policy_command=None,
            contact_motion_check=self._check_contact_motion if self.contact_profile is not None else None,
            box_observed_at=box_observed_at,
            box_top_observed=source.get('observed_top', False),
            box_observation_id=permission.evidence_frames[-1] if permission and permission.evidence_frames else None,
            map_observed_at=self.map_observed_at, map_observation_id=self.map_observation_id)
        self._contact_context = context
        if self.timed_face_push and preparing:
            guide = self.guidance_poses.get(object_id)
            self.skill.guidance_box = guide.recent(self.now) if guide is not None and permission else None
        command = self.skill.step(context)
        if self.first_push and self.skill.contact_started is not None and not self.execution.active:
            if (permission is None and mapped_box is None) or self.stroke_dispatched:
                return self._finish(False, 'push_aside:first_push_requires_current_face')
            if self.timed_face_push and command.state == 'engage' and command.status == 'running':
                # Both settled-face paths hand off before the generic contact controller requests motion.
                self.events.extend(command.events)
                return self._start_timed_push(context)
            self.execution.start(object_id, self.now)
        if command.status == 'checking':
            return self._stop_first_push()
        self._interaction_lease(recognition)
        self.events.extend(command.events)
        if self.timed_face_push and self.skill.precontact_wait == 'box_edge_needs_new_scan':
            self.wait_for_contact_scan(self.contact_collision.diagnostic)
            return self._output(np.zeros(3))
        self.layers.decision = {**(self.layers.decision or {}), 'skill': 'push_aside',
                                'skill_state': command.state,
                                'interaction_allowed': not self.first_push or self.execution.active,
                                'execution_state': command.state}
        if self.first_push:
            self.layers.decision['precontact_wait'] = self.skill.precontact_wait
            if self.timed_face_push and self.skill.backend.centering_detail:
                self.layers.decision['lid_centering'] = self.skill.backend.centering_detail
        self.sub_reached = False
        if command.status != 'running':
            if (self.auto_face and preparing and not self.execution.active and not self.stroke_dispatched
                    and command.reason in ('stopped_head_wide_of_face',
                                           'stopped_head_misses_short_face', 'stopped_pose_outside_standoff_or_heading')):
                return self._reject_push_face(command.reason)
            if (self.timed_face_push and preparing and not self.execution.active and not self.stroke_dispatched
                    and command.reason in ('confirmed_landing_outside_face', 'sdk_alignment_stalled')):
                self.box_approach = self.skill.plan
                self.layers.approach_reference = target
                self.skill = None
                return self._stop_to_change_stage(command.reason)
            report = self.skill.report()
            if report.get('object_pose_feedback') != 'registered_box_map':
                report['object_pose_feedback'] = self.interaction_source
            if not self.first_push or command.status == 'succeeded':
                self.skill_reports.append(report)
            if command.status != 'succeeded':
                return self._finish(False, 'push_aside:'+command.reason)
            if command.certificate is None:
                return self._finish(False, 'push_aside:missing_passage_certificate')
            self.passage = PassageEntryGuide(command.certificate, self.goal[:2])
            self.layers.refresh_global(reason='skill_success_replan_through_passage')
            self.execution.completed()
            self.skill = None
            self.tracker = None
            self._reset_subnavigation()
            self.phase = 'decide'
            return self._output(np.zeros(3))
        if command.navigation_goal is not None:
            velocity, self.sub_reached, failed = self._subnavigation(command.navigation_goal)
            return self._finish(False, 'push_aside:'+failed) if failed else velocity
        self._reset_subnavigation()
        if (preparing and self.timed_face_push and self.skill.backend.centering_detail.get('braking')
                and not any(command.velocity)):
            return self._output(np.zeros(3))
        action = checked_skill_action(command, context, forward_stop_feedback=False,
                                      recovery_from_contact=self.skill.recovery_from_contact)
        self.field_sidestep = (preparing and self.timed_face_push
                               and self.skill.backend.centering_detail.get('field_sidestep', False))
        return self._output(action['move_by_speed'])

    def _degrade_to_auto_face(self, reason):
        """Keep pushing when the configured upper short end proves unreachable."""
        if not self.upper_short_end:
            return
        self.upper_short_end = False
        self.auto_face = True
        # Automatic selection can park a measured carton across the boundary
        # while it opens the route; grid sweeps still bound every stroke.
        self.planner.box_may_cross_boundary = self.world_boundary is not None
        self.events.append(dict(event='upper_short_end_fallback', time_s=self.now, reason=reason))

    def _reject_push_face(self, reason):
        if not self.auto_face:
            return self._finish(False, 'push_aside:'+reason)
        plan = self.box_approach if self.skill is None else self.skill.plan
        self.rejected_push_faces.setdefault(plan.box_id, []).append(tuple(plan.direction))
        self.events.append(dict(event='push_face_rejected', time_s=self.now, box_id=plan.box_id,
                                reason=reason, push_direction=list(plan.direction)))
        self.skill = None
        self.box_approach = self.box_turn = self.layers.approach_reference = None
        self._contact_context = None
        self.stage_sidestep = None
        self._restore_after_contact()
        self._reset_subnavigation()
        self.layers.global_path = self.layers.local_path = ()
        self.layers.decision = dict(kind='wait', reason='reselect_push_face', interaction_allowed=False)
        self.phase, self.next_decision = 'decide', self.now
        return self._output(np.zeros(3))

    def _start_timed_push(self, context):
        skill = self.skill
        forward = np.array([math.cos(self.heading), math.sin(self.heading)])
        gap, _, _ = skill._box_frame(context, travel_direction=forward)
        direct = self.direct_push
        if direct is not None:
            # A nose already touching (or slightly inside the fitted face) just pushes.
            if not math.isfinite(gap) or gap > direct['max_standoff_m']:
                return self._reject_push_face('invalid_timed_push_gap')
            gap = max(0., gap)
        elif not math.isfinite(gap) or not 0. <= gap <= skill.config.max_engage_standoff:
            return self._reject_push_face('invalid_timed_push_gap')
        profile = self.contact_profile
        speed = min(self.interaction.get('timed_push_speed_mps') or skill.config.push_max_speed,
                    self.config['max_forward_speed'])
        if direct is not None:
            distance = skill.plan.push_distance
            if direct.get('distance_mode') != 'box_depth':
                distance = max(distance, direct['min_push_seconds'] * speed)
            budget = direct['approach_budget_mps']
        else:
            distance, budget = timed_stroke_distance(skill.plan.push_distance, speed), TIMED_PUSH_APPROACH_BUDGET_MPS
        push = TimedFacePush(context.box, self.position[:2].copy(), gap, distance, speed,
                             self.now, forward, max_duration=profile.max_contact_seconds, approach_budget_mps=budget)
        if push.stroke_seconds > profile.max_contact_seconds or (gap > 0. and push.approach_timeout <= 0.):
            return self._reject_push_face('timed_push_duration_exceeds_limit')
        if direct is not None and direct['ignore_collision']:
            pass  # The push is meant to bump: no boundary or sweep veto.
        elif self.auto_face and self.world_boundary is not None:
            if not self.world_boundary.contains_motion(self.position[:2], self.heading, (1., 0., 0.),
                                                       gap + push.distance, self.body_corners):
                return self._reject_push_face('robot_push_outside_world_boundary')
        elif self.world_boundary is not None:
            box = RegisteredFacePlanner.oriented_box(push.box)
            end = np.asarray(box.xy) + forward * push.distance
            if not all(self.world_boundary.contains_box(xy, box.dimensions, math.radians(box.yaw),
                                                        margin=profile.release_margin_m) for xy in (box.xy, end)):
                return self._reject_push_face('box_outside_world_boundary')
        self.execution.start(context.box.id, self.now)
        skill.timed_push = push
        budget = push.duration + profile.stall_seconds + profile.settle_seconds
        self.execution.deadline = min(self.execution.deadline, self.now + budget)
        self.phase = 'timed_push'
        self.events.append(dict(event='timed_push_planned', time_s=self.now, box_id=context.box.id,
                                route_push_m=skill.plan.push_distance,
                                **skill.report()['timed_push']))
        return self._timed_push_step()

    def _timed_push_step(self):
        push = self.skill.timed_push
        if self.tilt >= self.contact_profile.max_tilt_degrees:
            return self._finish(False, 'push_aside:robot_unstable')
        if self.now >= self.execution.deadline:
            return self._finish(False, 'push_aside:timed_push_settle_timeout')
        if self.phase == 'timed_push' and push.sdk_started_at is not None:
            elapsed = self.now - push.sdk_started_at
            travel = float((self.position[:2] - push.origin) @ push.forward)
            if push.face_reached_at is None:
                if push.gap == 0. or (travel >= push.gap and elapsed <= push.approach_timeout):
                    push.face_reached_at = push.sdk_started_at if push.gap == 0. else self.now
                    self.events.append(dict(event='timed_push_stroke_started', time_s=self.now,
                                            forward_travel_m=travel, nose_gap_m=push.gap,
                                            stroke_seconds=push.stroke_seconds))
                elif elapsed >= push.approach_timeout:
                    self.events.append(dict(event='timed_push_approach_timeout', time_s=self.now,
                                            forward_travel_m=travel, nose_gap_m=push.gap,
                                            approach_timeout_s=push.approach_timeout))
                    if self.direct_push is None:
                        return self._finish(False, 'push_aside:timed_push_gap_not_reached')
                    # Slower than planned usually means the nose is already on the
                    # box. Keep pushing for the whole stroke instead of giving up.
                    # (Capped so the writer's forward duration never grows.)
                    push.face_reached_at = push.sdk_started_at + push.approach_timeout
            if push.face_reached_at is not None and elapsed >= push.duration:
                self.phase = 'push_settle'
                self.push_stop = MeasuredStopGate(self.contact_profile.settle_seconds)
                self.events.append(dict(event='timed_push_elapsed', time_s=self.now, duration_s=elapsed,
                                        stroke_elapsed_s=self.now-push.face_reached_at,
                                        forward_travel_m=travel, reason='stroke_timer'))
        self.layers.decision.update(skill_state=self.phase, execution_state=self.phase)
        self.interaction_command = self.execution.metadata(self.phase, self.now, self.execution.deadline)
        if self.phase == 'timed_push':
            self.interaction_command['forward_duration_s'] = push.duration
            self.interaction_command['limits']['max_vx'] = push.speed
            command = np.array([push.speed, 0., 0.])
            if self.direct_push is not None and self.direct_push['ignore_collision']:
                # Full speed for the whole stroke: no boundary scaling, which
                # used to shrink the push near the field fence.
                self.limiter.accept(command, self.now)
                return command
            return self._output_within_boundary(command)
        if not np.any(self.limiter.command) and self.push_stop.update(
                self.position, self.linear, self.angular, self.tilt, self.now):
            self.skill.stop_trial(self.now, self.position, 'timed_push_settled')
            self.phase = 'post_push_reobserve'
            self.layers.decision = dict(kind='wait', reason='waiting_for_post_push_scan')
            self.execution.completed()
            self.events.append(dict(event='first_push_stop_requested', reason=self.skill.reason, time_s=self.now))
        return self._output(np.zeros(3))

    def _invalidate_push_map(self, push, cutoff, search_timeout):
        self.layers.has_mapped_floor = False
        self.layers.map_invalidated_at = cutoff
        key = push.box.id
        self.failed_candidate_views.pop(key, None)
        self.box_viewpoints_tried.pop(key, None)
        self.box_memory.reset_after_push(key, push.box.xy, np.asarray(push.box.xy) + push.forward * push.distance,
                                         cutoff, search_timeout)
        swept = (box_stroke_mask(self.planner, push.box, push.forward, push.distance, self.contact_profile.stop_margin_m)
                 if self.auto_face else None)
        self._retire_object_tracks({key}, 'post_push_box_unknown', after_push=True, swept_area=swept)
        self.trial_targets -= {key}
        self.rejected_push_faces.pop(key, None)
        self.guidance_poses[key] = BoxGuidancePose()
        self._failed_push_probe = None

    def _release_timed_push(self, stopped_at):
        skill = self.skill
        self._invalidate_push_map(skill.timed_push, stopped_at, skill.review_timeout_s)
        if self.direct_push is not None:
            self.post_push_retreat = PostPushRetreat(skill.timed_push, stopped_at, self.contact_profile,
                                                     self.config.get('command_ttl_s', .35))
        self.trial_report = dict(skill.report(), status='succeeded', reason='timed_push_released',
                                 actual_push_distance_m=None, first_push={
                                     'stopped_at': stopped_at, 'box_position': 'unknown', 'displacement_m': None})
        self.skill_reports.append(self.trial_report)
        self.events.append(dict(event='first_push_result', time_s=stopped_at, report=self.trial_report))
        self.skill = self.tracker = self.layers.approach_reference = None
        self.layers.global_path = self.layers.local_path = ()
        self.next_decision = stopped_at
        self._reset_subnavigation()

    def _post_push_in_buffer(self):
        boxes = self.layers.current_boxes
        if (self._tracker_route_start_blocked(boxes)
                or decision_recovery_required(self.planner, boxes, self.position[:2], self.heading)):
            return True
        with self.layers.global_planning() as boxes:
            return self._tracker_route_start_blocked(boxes)

    def _post_push_scan_cutoff(self):
        if self.post_push_retreat is not None:
            return self.post_push_retreat.scan_after
        return self.layers.map_invalidated_at

    def _post_push_rescan(self):
        retreat = self.post_push_retreat
        if self.map_observed_at is None or self.map_observed_at <= self._post_push_scan_cutoff():
            return
        self.layers.refresh_global(reason='post_push_scan')
        if retreat is not None:
            if not self._post_push_in_buffer():
                self.post_push_retreat = None
            elif retreat.allow_step and retreat.begin_step(self.position[:2], self.now):
                self.phase = 'post_push_retreat'
                self.layers.decision = dict(kind='recover', reason='post_push_retreat')
                self.events.append(dict(event='post_push_retreat_planned', time_s=self.now,
                                        origin_xy=retreat.origin.tolist(), target_xy=retreat.target.tolist(),
                                        distance_m=float(np.linalg.norm(retreat.target - self.position[:2]))))
                return
        self.phase = 'decide'
        self.events.append(dict(event='post_push_navigation_resumed', time_s=self.now,
                                map_observed_at=self.map_observed_at, position=self.position[:2].tolist(),
                                goal=self.goal[:2]))

    def _post_push_retreat_step(self):
        retreat = self.post_push_retreat
        if self.phase == 'post_push_retreat':
            reason = 'rear_scan_unavailable'
            if (self.full_motion_feedback and self.map_observed_at is not None
                    and self.map_observation_id == self.observation['sensors']['lidar'].get('physics_step')
                    and self.map_observed_at == self.observation.get('lidar_captured_at')):
                command, reason = retreat.command(self.position[:2], self.heading, self.planner,
                                                  self.layers.current_boxes, self.limiter, self.now,
                                                  self.layers.measured_hit, self.layers.measured_free)
                if command is not None:
                    return self._output(command)
            retreat.allow_step = reason in ('at_target', 'rear_scan_unavailable')
            self.phase = 'post_push_retreat_settle'
            self.push_stop = MeasuredStopGate(self.contact_profile.settle_seconds)
            self.layers.decision = dict(kind='recover', reason='post_push_retreat_settle')
            self.events.append(dict(event='post_push_retreat_braking', time_s=self.now, reason=reason,
                                    position_xy=self.position[:2].tolist()))
        elif self.full_motion_feedback and self.push_stop.update(
                self.position, self.linear, self.angular, self.tilt, self.now):
            retreat.scan_after = self.now
            self.phase = 'post_push_reobserve'
            self.layers.decision = dict(kind='wait', reason='waiting_for_post_push_scan')
        return self._output(np.zeros(3))

    def _advance_first_push(self, recognition):
        if self.phase == 'first_push_review':
            return self._review_first_push(recognition)
        if self.phase != 'first_push_wait_scan':
            return self._approach_box_face(recognition)
        if self.now >= self.execution.deadline:
            return self._finish(False, 'push_aside:first_push_approach_time_limit')
        key = self.skill.plan.box_id
        if not self.contact_scan_ready(recognition):
            return self._output(np.zeros(3))
        self.phase = 'skill'
        self.events.append(dict(event='first_push_scan_resumed', box_id=key, time_s=self.now,
                                scan_at=recognition.snapshot(self.now)[key]['latest_at']))
        return self._skill_step(recognition)

    def contact_scan_ready(self, recognition):
        key = self.skill.plan.box_id
        if self.skill.resume_after is None or self._skill_permission(recognition) is None:
            return False
        stamp = recognition.snapshot(self.now)[key]['latest_at']
        return stamp is not None and stamp > self.skill.resume_after

    def _stop_first_push(self):
        self.phase = 'first_push_review'
        self.layers.decision = dict(kind='push', skill_state='first_push_stop', reason=self.skill.reason)
        self.events.append(dict(event='first_push_stop_requested', reason=self.skill.reason, time_s=self.now))
        self.execution.completed()
        return self._output(np.zeros(3))

    def _review_first_push(self, recognition):
        key = self.skill.plan.box_id
        permission = self._permission(key, recognition)
        quiet = np.linalg.norm(self.linear) < .04 and np.max(np.abs(self.angular)) < .06
        box = self.current_proposals.get(key) if permission and quiet else None
        stamp = recognition.snapshot(self.now)[key]['latest_at'] if permission else None
        result = self.skill.check_stopped_box(self.now, self.position, box, stamp,
            permission.evidence_frames[-1] if permission else None, self.map_observed_at)
        if result is None:
            return self._output(np.zeros(3))
        self.trial_report = self.skill.report()
        self.skill_reports.append(self.trial_report)
        self.events.append(dict(event='first_push_result', time_s=self.now, report=self.trial_report))
        reason = self.skill.reason
        self.skill = None
        self._restore_after_contact()
        if not result:
            return self._finish(False, 'push_aside:'+reason)
        self.layers.refresh_global(reason='first_push_reobserve_route')
        self._reset_subnavigation()
        self.tracker, self.phase = None, 'decide'
        return self._output(np.zeros(3))

    def _try_narrow_passage(self):
        start, goal = self.position[:2], self.goal[:2]
        key = (self.layers.global_revision, self.layers.local_revision, self.planner.cell(start),
               round(self.heading, 1))
        if (self.narrow_attempt == key or not self.planner.valid_cell(self.planner.cell(start))
                or not self._inside_bounds(goal) or not self.layers.global_observed[self.planner.cell(goal)]):
            return False
        with self.layers.global_planning() as boxes:
            blocked = self.planner.blocked(boxes)
            regions, _ = label(~blocked)
            here, there = regions[self.planner.cell(start)], regions[self.planner.cell(goal)]
            if here and here == there:
                self.narrow_attempt = key
                return False
            if not here and not self._between_obstacles(start):
                # A single nearby wall belongs to ordinary buffer recovery. Its
                # cached exit must be allowed to run without another planning hold.
                self.narrow_attempt = key
                return False
            self._planning_boundary('narrow_passage_search')
            free = self.planner.free & self.layers.observed & ~self.layers.local_occupied & ~self.layers.global_tracked
            plan = find_passage(self.planner, PassageGrid(self.planner, free), blocked, start, self.heading, goal)
        self.narrow_attempt = key
        if plan is None:
            return False
        self.narrow = plan
        self.narrow_stop.reset()
        self.phase = 'cross_passage'
        self.goal_kind = 'narrow_entry'
        self.narrow_stage = 'arrive'
        self.tracker = None
        if plan.approach and np.linalg.norm(start-plan.entry) > .13:
            self.phase = 'navigate'
            self.endpoint = tuple(plan.entry)
            self.tracker = self._tracker(plan.approach, short_goal=True)
        self.layers.global_path = plan.approach if self.tracker else (tuple(plan.entry), tuple(plan.exit))
        self.layers.local_path = ()
        self.layers.decision = dict(kind='navigate', reason='oriented_narrow_passage',
            entry=plan.entry.tolist(), exit=plan.exit.tolist(), heading_rad=plan.heading)
        self.events.append(dict(event='narrow_passage_selected', time_s=self.now, **self.layers.decision))
        return True

    def _between_obstacles(self, point):
        occupied = self.layers.global_occupied | self.layers.local_occupied
        planner = self.planner
        radius = planner.navigation_route_radius + planner.resolution
        distances = np.arange(planner.resolution / 2, radius, planner.resolution / 2)
        for theta in np.arange(8) * math.pi / 8:
            offset = np.array([math.cos(theta), math.sin(theta)])
            sides = [[planner.cell(point + sign*d*offset) for d in distances] for sign in (-1, 1)]
            if all(any(planner.valid_cell(cell) and occupied[cell] for cell in side) for side in sides):
                return True
        return False

    def _leave_narrow(self, reason):
        self.events.append(dict(event=reason, time_s=self.now))
        self.narrow = self.tracker = self.endpoint = None
        self.goal_kind = None
        self.phase = 'decide'
        self.layers.global_path = self.layers.local_path = ()
        self.layers.decision = dict(kind='replan', reason=reason)
        return self._output(np.zeros(3))

    def _cross_narrow(self):
        plan = self.narrow
        grid = PassageGrid(self.planner, self.layers.observed & ~self.layers.local_occupied)
        pos = self.position[:2]
        error = angle_error(plan.heading, self.heading)
        target = plan.entry if self.narrow_stage != 'cross' else plan.exit
        delta = target-pos
        distance = np.linalg.norm(delta)
        request = np.zeros(3)
        aligned = abs(error) <= .035
        axes = np.array([[math.cos(self.heading), math.sin(self.heading)],
                         [-math.sin(self.heading), math.cos(self.heading)]])
        if not grid.clear(plan.entry if self.narrow_stage != 'cross' else pos, plan.exit, plan.heading):
            return self._leave_narrow('narrow_passage_changed')
        # At arrival, keep a zero request until measured approach motion settles.
        if self.narrow_stage == 'align':
            if not grid.can_turn(pos, self.heading, plan.heading):
                return self._leave_narrow('narrow_turn_blocked')
            if not aligned:
                request[2] = np.clip(1.8*error, -.4, .4)
        elif self.narrow_stage in ('center', 'cross'):
            if not grid.clear(pos, target, self.heading) or not grid.can_turn(pos, self.heading, plan.heading):
                return self._leave_narrow('narrow_sweep_blocked')
            if distance > .025:
                request[:2] = axes @ delta * min(1.2, .18/distance)
            request[2] = np.clip(1.5*error, -.22, .22)
            if aligned and distance <= .025:
                request[:] = 0.
        command, safe = checked_contact_turn_command(request, self.position, self.heading, self.planner,
            self.layers.current_boxes, self.limiter, self.now)
        if not safe:
            return self._leave_narrow('narrow_command_blocked')
        if np.any(request) or np.linalg.norm(command) > .02:
            self.narrow_stop.reset()
        elif self.narrow_stop.update(self.position, self.linear, self.angular, self.tilt, self.now):
            self.narrow_stop.reset()
            if self.narrow_stage == 'cross':
                self.narrow_attempt = None
                return self._leave_narrow('narrow_passage_crossed')
            self.narrow_stage = {'arrive': 'align', 'align': 'center', 'center': 'cross'}[self.narrow_stage]
        self.layers.decision['stage'] = self.narrow_stage
        self.last_tracking = dict(controller='narrow_passage', stage=self.narrow_stage,
                                  heading_error_rad=error, distance_m=float(distance))
        return self._output(command)

    def _auto_push_options(self, *, inspect_blocker=False):
        free = self.planner.free
        with self.layers.global_planning() as boxes:
            routes = ExplorationPushRoutes(self.layers, self.selector, self.position[:2], self.goal[:2], boxes)
            plan = self.planner.first_contact_plan(
                self.position[:2], boxes, self.trial_targets, self.planner.box_free & free, self.contact_profile,
                auto_push_speed=self.interaction['timed_push_speed_mps'], goal=self.goal[:2], exploration=routes,
                rejected_faces=self.rejected_push_faces,
                guidance_boxes={key: pose.recent(self.now) for key, pose in self.guidance_poses.items()})
            blockers = routes.blocking_boxes(self.trial_targets) if inspect_blocker else []
            view = None
            if plan is None and blockers:
                view = routes.box_viewpoint(blockers, self.box_viewpoints_tried, self.contact_profile)
            return plan, [box.id for box in blockers], view

    def _look_at_blocking_box(self, recognition):
        box = self.layers.detected_boxes.get(self.layers.decision['box_id'])
        window = self.interaction['tracking']['stationary_window_s']
        if self.box_view_started is None:
            self.box_view_started = self.now
            self.box_view_aligned = None
        yaw_speed = min(.5, self.velocity_limits['max_wz'])
        if box is not None and self.now-self.box_view_started < math.pi/yaw_speed + 2*window:
            delta = np.asarray(box.xy) - self.position[:2]
            error = angle_error(math.atan2(delta[1], delta[0]), self.heading)
            if abs(error) > math.radians(10):
                self.box_view_aligned = None
                if np.linalg.norm(self.linear[:2]) > .05:
                    return self._brake()
                command, safe = checked_contact_turn_command(
                    (0., 0., np.clip(1.5*error, -yaw_speed, yaw_speed)), self.position, self.heading,
                    self.planner, self.layers.current_boxes, self.limiter, self.now)
                if safe:
                    return self._output(command)
            else:
                if np.linalg.norm(self.linear[:2]) > .05 or abs(self.angular[2]) > math.radians(5):
                    self.box_view_aligned = None
                    return self._brake()
                if self.box_view_aligned is None:
                    self.box_view_aligned = self.now
                if self.map_observed_at is None or self.map_observed_at-self.box_view_aligned < window:
                    return self._brake()
        self.phase = 'decide'
        self.next_decision = self.now
        self.tracker = None
        return self._decide(recognition)

    def _auto_decision(self, recognition):
        start, goal = self.position[:2], self.goal[:2]
        if self._inside_bounds(goal) and self.layers.global_observed[self.planner.cell(goal)]:
            path = self._route(goal)
            if path:
                reason = 'post_push_route_observed' if self._push_finished() else 'observed_goal_route'
                return self._apply_decision(BoxDecision('navigate', reason), goal, recognition, planned_path=path)
        if not self.full_motion_feedback:
            return self._apply_decision(BoxDecision('wait', 'waiting_for_motion_feedback'), None, recognition)
        exhausted = self.trial_targets and all(len(self.rejected_push_faces.get(key, ())) >= 4 for key in self.trial_targets)
        plan, blockers, view = self._auto_push_options(inspect_blocker=True) if self.trial_targets else (None, [], None)
        if view is not None:
            _, key, xy, path = view
            detail = dict(box_id=key, frontier_goal=xy.tolist(), push_check='no_executable_face')
            return self._apply_decision(BoxDecision('explore', 'inspect_blocking_box', explanation=detail),
                                        xy, recognition, planned_path=path)
        # For a proven blocker, an alternative frontier must make progress
        # toward the goal. A cheaper trip down the opposite corridor cannot win.
        if plan is None or (plan.continuation.frontier_xy is not None and plan.box_id not in blockers):
            walk, endpoint = self.selector.frontier_decision(self.layers, start, goal, max_goal_distance=(
                np.linalg.norm(start-goal) if blockers else None))
            if plan is not None and walk.kind == 'explore' and walk.explanation['frontier_cost'] <= plan.score:
                return self._apply_decision(walk, endpoint, recognition)
        if plan is not None:
            frontier = plan.continuation.frontier_xy
            reason = 'push_to_open_frontier' if frontier is not None else 'automatic_face_approach'
            detail = dict(box_id=plan.box_id, push_distance_m=plan.push_distance, push_sweep_clear_at_selection=True,
                          initial_xy=list(plan.initial_xy), destination_xy=list(plan.destination_xy),
                          approach_xy=list(plan.approach_xy), push_direction=list(plan.direction))
            if frontier is not None:
                detail.update(frontier_xy=frontier, unknown_xy=plan.continuation.unknown_xy)
            return self._apply_decision(BoxDecision('push', reason, push=plan, explanation=detail), None, recognition)
        if walk.kind == 'explore':
            return self._apply_decision(walk, endpoint, recognition)
        reason = ('waiting_for_blocking_box_scan' if blockers else 'all_push_faces_rejected' if exhausted else
                  'no_reachable_push_face' if self.trial_targets else 'waiting_for_exploration_scan')
        return self._apply_decision(BoxDecision('wait', reason), None, recognition)

    def _post_push_turn_clearance(self, boxes):
        # A short stroke can finish with the feet clear but the nose too
        # close to the newly measured carton to start the next turn.
        tracking = self.last_tracking or {}
        if not (self.auto_face and self._push_finished() and (
                tracking.get('sharp_turn_space_unavailable') or tracking.get('reason') == 'post_push_turn_clearance')):
            return None
        box = self.layers.detected_boxes.get(self.trial_report.get('object_id'))
        xy = self.position[:2]
        if box is None or np.linalg.norm(xy - box.xy) > self.layers.local_radius:
            return None
        if measured_pivot_clear(self.planner, [box], xy, self.heading, self.heading):
            return None
        retreat = body_axis_recovery_target(self.planner, boxes, xy, self.heading, away_direction=xy - box.xy)
        if retreat is not None:
            return {'move_by_speed': retreat['command']}, {
                'target': retreat['target'].tolist(), 'reason': 'post_push_turn_clearance'}
        return None

    def _bounded_post_push_exit(self, recovery, boxes):
        """Keep ordinary buffer recovery on the push side of the original station."""
        retreat = self.post_push_retreat
        action, detail = recovery
        xy = self.position[:2]

        def fits(command, target):
            if target is not None:
                delta = np.asarray(target)[:2] - xy
                # A rejected rear segment must not restart as a longer generic exit.
                if delta @ retreat.forward < -.7 * np.linalg.norm(delta):
                    return False
                if (xy + delta - retreat.origin) @ retreat.forward < -1e-8:
                    return False
            return retreat.within_origin(xy, self.heading, command)

        if fits(action['move_by_speed'], detail.get('target')):
            return recovery
        self.recovery_tracker = self.planner._global_buffer_exit = None
        excluded = {'backward', 'push_axis'}
        for _ in range(2):
            side = body_axis_recovery_target(self.planner, boxes, xy, self.heading, excluded=excluded)
            if side is None:
                break
            if fits(side['command'], side['target']):
                return {'move_by_speed': side['command']}, {'target': side['target'].tolist()}
            excluded.add(side['axis'])
        return None

    def _decide(self, recognition):
        if self.now < self.next_decision:
            return self._brake()
        if (self.layers.decision or {}).get('reason') == 'reselect_push_face':
            self._planning_boundary('reselect_push_face')
        self.layers.refresh_global(reason='decision')
        if self.timed_face_push and self.stroke_dispatched and not self._push_finished():
            return self._finish(False, 'push_aside:first_push_displacement_unconfirmed')
        if self.upper_short_end and not self.stroke_dispatched and not self.trial_targets:
            box_wait = BoxDecision('wait', 'waiting_for_registered_box' if self.full_motion_feedback
                                   else 'waiting_for_motion_feedback')
            return self._apply_decision(box_wait, None, recognition)
        # A straight throat can put the robot inside both circular wall buffers.
        # Check for an oriented way through before trying to back out of it.
        narrow_candidate = (self.auto_face or not self.trial_targets) and self.passage is None
        after_push = self._push_finished()
        if not after_push and narrow_candidate and not self.recovery_pending_settle and self._try_narrow_passage():
            return self._brake()
        current = self.layers.current_boxes
        recovery = None
        if decision_recovery_required(self.planner, current, self.position[:2], self.heading, self.recovery_tracker):
            if self.recovery_tracker is None:
                self.recovery_tracker = ForwardExplorationPathTracker(
                    self.position[:2], [self.goal[:2]], guard_motion=False)
            recovery = self.recovery_tracker.action(self.position[:2], self.heading, self.planner, current)
        else:
            self.recovery_tracker = None
        if recovery is not None and recovery[1].get('needs_replan'):
            recovery = None
        if recovery is None:
            # Yield only before a new exit-target search. The target selected
            # while stopped is reused and rechecked while moving; an
            # unconditional boundary here stopped again on every resume.
            local_free = self.planner.free.copy()
            cached_exit = getattr(self.planner, '_global_buffer_exit', None)
            with self.layers.global_planning() as global_boxes:
                recovery = decision_buffer_recovery(
                    self.position[:2], self.heading, self.planner, global_boxes, self.goal[:2], self.heading,
                    local_free=local_free, local_boxes=current, require_goal_connection=False,
                    before_search=lambda: self._planning_boundary('decision_buffer_recovery'))
            if recovery is None and self._tracker_route_start_blocked(current):
                # The global view saw no buffer and dropped the cached exit.
                # Restore it: the tracker view rechecks it with the body
                # sweep before reuse, and a fresh search would stop again.
                self.planner._global_buffer_exit = cached_exit
                recovery = self._tracker_view_buffer_exit(current, local_free)
        if recovery is None:
            recovery = self._post_push_turn_clearance(current)
        if self.post_push_retreat is not None and recovery is not None:
            recovery = self._bounded_post_push_exit(recovery, current)
        if recovery is not None:
            if self.recovery_started is None:
                self.recovery_started = self.now
                if self.timed_face_push and self._push_finished():
                    self.events.append(dict(event='post_push_buffer_recovery', time_s=self.now,
                                            position=self.position[:2].tolist(), target=recovery[1].get('target')))
            if self.now-self.recovery_started > float(self.config.get('recovery_timeout_s', 20.)):
                return self._finish(False, 'decision_buffer_recovery_timeout')
            action, self.last_tracking = recovery
            self.recovery_pending_settle = True
            action = smooth_recovery_action(action, self.position[:2], self.heading, self.planner,
                                            current, self.limiter, self.now)
            if self.post_push_retreat is not None and not self.post_push_retreat.within_origin(
                    self.position[:2], self.heading, action['move_by_speed']):
                return self._output(np.zeros(3))
            self.layers.decision = {'kind': 'recover', 'reason': 'observed_body_buffer_recovery'}
            return self._output(action['move_by_speed'])
        self.recovery_started = None
        if self.recovery_pending_settle:
            if not self.limiter.recovery_gate.leave_recovery(self.limiter.measured, self.now,
                                                           body_state=self.limiter.body_state, command=self.limiter.command):
                return self._output(np.zeros(3))
            self.recovery_pending_settle = False
            self.limiter.clear_guidance(self.position, self.now)
        if self.post_push_retreat is not None:
            if self._post_push_in_buffer():
                return self._apply_decision(BoxDecision('wait', 'waiting_for_post_push_exit'), None, recognition)
            self.post_push_retreat = None
        if after_push and narrow_candidate and self._try_narrow_passage():
            return self._brake()
        if self.passage is not None:
            if not self.passage.entry_reached:
                arrived = self.passage.observe_entry(self.position, self.linear, self.angular, self.tilt,
                                                     self.now, heading=self.heading, command=self.limiter.command)
                if arrived['subgoal_braking'] and not arrived['entry_advanced']:
                    return self._brake()
            self._planning_boundary('passage_route')
            with self.layers.global_planning() as boxes:
                path = self.passage.path(self.planner, self.position[:2], boxes)
            if path:
                self.endpoint = tuple(self.passage.target)
                self.goal_kind = 'task' if self.passage.entry_reached else 'passage_entry'
                self.layers.global_path = path
                self.tracker = self._tracker(path, short_goal=self.goal_kind != 'task')
                self.phase = 'navigate'
                return self._brake()
            # A changed map invalidates execution of the old certificate.
            self.passage = None
        self._planning_boundary('global_decision')
        if self.trial_targets:
            # Include a newly recognized box even between periodic global map updates.
            self.layers.refresh_global(reason='registered_first_contact')
        if self.auto_face:
            if self._push_finished() and self._tracker_route_start_blocked(current):
                return self._apply_decision(BoxDecision('wait', 'waiting_for_post_push_exit'), None, recognition)
            return self._auto_decision(recognition)
        if self.trial_targets:
            free = self.planner.free
            with self.layers.global_planning():
                push_free = self.planner.box_free & free
                plan = self.planner.first_contact_plan(self.position[:2], current, self.trial_targets,
                                                       push_free, self.contact_profile,
                                                       upper_end_goal=self.goal[:2] if self.upper_short_end else None,
                                                       goal=self.goal[:2],
                                                       rejected_faces=self.rejected_push_faces,
                                                       guidance_boxes={key: pose.recent(self.now)
                                                                       for key, pose in self.guidance_poses.items()})
            if plan is not None:
                self.upper_plan_failures = 0
                box = self.layers.detected_boxes[plan.box_id]
                sweep_clear = (None if self.timed_face_push else trial_push_speed(
                    self.planner, box, plan.direction, current, push_free, self.contact_profile, plan.push_distance) is not None)
                reason = 'upper_short_end_approach' if self.upper_short_end else 'registered_first_contact'
                decision = BoxDecision('push', reason, push=plan, explanation={
                    'box_id': plan.box_id, 'push_distance_m': plan.push_distance,
                    'push_sweep_clear_at_selection': sweep_clear,
                    'initial_xy': list(plan.initial_xy), 'destination_xy': list(plan.destination_xy),
                    'push_direction': list(plan.direction), 'approach_xy': list(plan.approach_xy)})
                return self._apply_decision(decision, None, recognition)
            if self.upper_short_end:
                # Stay patient for a few decision cycles: fresh scans can
                # still reveal an end-face stance. After that, no reachable
                # end exists in this scene and automatic face selection
                # takes over instead of waiting forever.
                self.upper_plan_failures += 1
                if self.upper_plan_failures >= UPPER_SHORT_END_FALLBACK_DECISIONS:
                    self._degrade_to_auto_face('no_reachable_upper_short_end')
                    return self._auto_decision(recognition)
                return self._apply_decision(BoxDecision('wait', 'no_reachable_upper_short_end'), None, recognition)
            if self.passage is None and self._try_narrow_passage():
                return self._brake()
        if self.timed_face_push and self._push_finished():
            if self._tracker_route_start_blocked(current):
                return self._apply_decision(BoxDecision('wait', 'waiting_for_post_push_exit'), None, recognition)
            with self.layers.global_planning() as boxes:
                path = self.planner.path(self.position[:2], self.goal[:2], boxes)
            if path:
                return self._apply_decision(BoxDecision('navigate', 'post_push_route_observed', path), self.goal[:2], recognition)
            return self._apply_decision(BoxDecision('wait', 'waiting_for_post_push_route'), None, recognition)
        decision, endpoint = self.selector.decide(self.layers, self.position[:2], self.goal[:2])
        return self._apply_decision(decision, endpoint, recognition)

    def _push_finished(self):
        return bool(self.stroke_dispatched and self.trial_report and self.trial_report.get('reason') in (
            'first_push_observed', 'timed_push_released'))

    def _push_skill_config(self):
        speed = min(float(self.config.get('push_max_speed', .30)), float(self.config.get('max_forward_speed', .5)))
        return PushAsideConfig(
            push_start_speed=min(float(self.config.get('push_start_speed', .15)), speed), push_max_speed=speed,
            lateral_speed=min(.35, float(self.config.get('max_lateral_speed', .18))),
            forward_speed=min(.25, float(self.config.get('max_forward_speed', .5))), reverse_speed=.35,
            max_skill_seconds=float(self.interaction.get('max_skill_seconds', 180.)))

    def _start_push_skill(self, plan, permission, recognition, *, box=None):
        self.skill = create_push_skill(permission, plan, self.task_start, self.goal[:2], self.contact_profile,
                                       config=self._push_skill_config(), timed_face_push=self.timed_face_push)
        if self.timed_face_push:
            self.skill.stop_displacement = plan.push_distance
            if self.phase == 'box_confirm':
                self.skill.start_at_confirmed_face(self.position, self.current_proposals[plan.box_id] if box is None else box, self.now)
        self._use_contact_motion(self.contact_profile)
        if not self.first_push:
            self.execution.start(plan.box_id, self.now)
            self._interaction_lease(recognition)
        self.box_approach = self.box_turn = None
        self.layers.approach_reference = None
        self.tracker = None
        self.phase = 'skill'
        self.layers.decision.update(skill_state=self.skill.state)
        self._reset_subnavigation()
        return self._output(np.zeros(3))

    def _apply_decision(self, decision, endpoint, recognition, *, planned_path=None):
        self.layers.decision = {**(decision.explanation or {}), 'kind': decision.kind,
                                'reason': decision.reason, 'decision_time_s': self.now}
        event = {'event': 'decision', 'time_s': self.now, 'kind': decision.kind, 'reason': decision.reason}
        if decision.reason == 'inspect_blocking_box':
            event.update(box_id=decision.explanation['box_id'], viewpoint_xy=list(endpoint),
                         push_check=decision.explanation['push_check'])
        if decision.kind == 'push':
            event.update(box_id=decision.push.box_id, approach_xy=list(decision.push.approach_xy),
                         push_direction=list(decision.push.direction), push_distance_m=decision.push.push_distance)
            if self.auto_face:
                event.update(goal_xy=list(self.goal[:2]), predicted_box_xy=list(decision.push.destination_xy),
                             remaining_route_m=decision.push.remaining_route_m, total_push_cost=decision.push.score)
                if decision.reason == 'push_to_open_frontier':
                    event.update(frontier_xy=decision.explanation['frontier_xy'], unknown_xy=decision.explanation['unknown_xy'])
        self.events.append(event)
        if decision.kind == 'failed':
            return self._finish(False, decision.reason)
        if decision.kind == 'wait':
            self.tracker = self.endpoint = None
            self.layers.global_path = self.layers.local_path = ()
            self.next_decision = self.now+self.layers.global_period
            return self._brake()
        if decision.kind == 'push':
            if self.first_push:
                if decision.push.box_id in self.trial_targets:
                    self.stroke_dispatched = False
                    self.trial_report = None
                    self.box_approach = decision.push
                    self.stage_sidestep = None
                    self.rejected_stages.clear()
                    self.stage_retry_reason = None
                    self.layers.approach_reference = self.layers.detected_boxes[decision.push.box_id]
                    self.box_turn_backoff = 0.
                    self.tracker = None
                    self.layers.global_path = decision.push.approach_path
                    self.layers.local_path = ()
                    self._reset_subnavigation()
                    self.phase = 'box_approach'
                    self.layers.decision.update(skill_state='approach_known_box', interaction_allowed=False,
                                                approach_xy=list(decision.push.approach_xy),
                                                push_direction=list(decision.push.direction))
            else:
                permission = self._permission(decision.push.box_id, recognition)
                if permission is not None:
                    return self._start_push_skill(decision.push, permission, recognition)
            self.next_decision = self.now + self.layers.global_period
            return self._brake()
        self.endpoint = tuple(endpoint)
        self.goal_kind = 'frontier' if decision.kind == 'explore' else 'task'
        if decision.reason == 'inspect_blocking_box':
            self.goal_kind = 'box_view'
            self.box_view_started = None
            self.box_viewpoints_tried.setdefault(decision.explanation['box_id'], []).append(np.asarray(endpoint).copy())
        path = self._route(endpoint) if planned_path is None else planned_path
        if planned_path is not None:
            self.layers.global_path, self.layers.local_path = path, ()
        if not path:
            if self.goal_kind == 'frontier':
                self.selector.defer_frontier(endpoint, self.now)
                self.phase = 'replan_frontier'
                self.next_decision = self.now
            else:
                self.next_decision = self.now+self.layers.global_period
            return self._brake()
        self.goal_route_start = tuple(self.position[:2]) if self.goal_kind == 'task' else None
        self.tracker = self._tracker(path, short_goal=self.goal_kind != 'task')
        self.phase = 'navigate'
        self.last_replan = self.now
        self.next_reconsider = self.now+1.
        return self._brake()

    def update(self, observation, now, boxes=(), recognition=None):
        self.field_sidestep = False
        self.observe(observation, now, boxes, recognition, sidestep_only=self.box_sidestep_control)
        if self.phase in TIMED_PUSH_PHASES:
            if not self._stable_for_motion:
                return self._finish(False, 'robot_unstable')
            return self._timed_push_step()
        self.planner.interactable_ids = frozenset(
            box.id for box in self.layers.current_boxes if self._permission(box.id, recognition) is not None)
        self.layers.interactable_ids = self.planner.interactable_ids
        if self.first_push:
            previous_targets = self.trial_targets
            # A confirmed stationary position is usable until a push invalidates it.
            self.trial_targets = (self.pushable_ids.intersection(self.layers.detected_boxes)
                                  if self.config.get('interaction_enabled') and self.full_motion_feedback
                                  and (not self.stroke_dispatched or (self.auto_face and self._push_finished()))
                                  else frozenset())
            self.planner.interactable_ids = frozenset(self.trial_targets)
            if (self.phase == 'navigate' and self.trial_targets - previous_targets
                    and self.goal_kind != 'narrow_entry'):
                self.tracker = None
                self.phase = 'decide'
                self.next_decision = self.now
        self.layers.recognized_objects = {} if recognition is None else recognition.snapshot(self.now)
        if self.status != 'running':
            return None
        if self.task_start is None:
            self.task_start = tuple(self.position[:2])
        if not self._inside_bounds(self.position) or not self.planner.valid_cell(self.planner.cell(self.position[:2])):
            return self._finish(False, 'robot_outside_map_bounds')
        if not self._stable_for_motion:
            return self._finish(False, 'robot_unstable')
        if self.execution.awaiting_stop:
            # A new decision must wait for the writer's stop confirmation.
            return self._output(np.zeros(3))
        if self.world_boundary is not None:
            lidar = self.observation['sensors'].get('lidar', {})
            points = lidar.get('pointcloud', ())
            interior_ray = self.layers.measured_inside and self.layers.last_scan == lidar.get('physics_step')
            if not self.mapped_route_control and (not len(points) or not (
                    interior_ray or self.world_boundary.point_mask(points).any())):
                if self.execution.active:
                    return self._finish(False, 'no_lidar_returns_in_world_boundary')
                if not self.waiting_for_field_scan:
                    self.events.append(dict(event='field_scan_wait', time_s=self.now, position_xy=self.position[:2].tolist()))
                self.waiting_for_field_scan = True
                # Odom still measures settling between sparse scans. A valid
                # field scan must confirm the usual goal conditions to finish.
                if self.phase in ('navigate', 'decide') and self._within_goal_tolerance():
                    self.goal_stop.update(self.position, self.linear, self.angular, self.tilt, self.now)
                else:
                    self.goal_stop.reset()
                return self._output(np.zeros(3))
            if self.waiting_for_field_scan:
                self.events.append(dict(event='field_scan_resumed', time_s=self.now, position_xy=self.position[:2].tolist()))
                self.waiting_for_field_scan = False
        if self.phase == 'post_push_reobserve':
            self._post_push_rescan()
            if self.phase != 'decide':
                return self._output(np.zeros(3))
        if self.box_approach is not None or self.phase in ('first_push_review', 'first_push_wait_scan'):
            return self._advance_first_push(recognition)
        if self.phase == 'skill' and not self.first_push and self._permission(self.skill.plan.box_id, recognition) is None:
            return self._finish(False, 'push_aside:live_geometry_or_recognition_lost')
        if self.phase == 'skill' and not self.first_push:
            self._interaction_lease(recognition)
        if self.phase == 'replan_frontier':
            self.phase = 'decide'
        attitude = self.attitude.update(
            self.position, self.orientation,
            enabled=self.observation_hold is not None or self.phase in (
                'inspect_blocking_box', 'post_push_retreat', 'post_push_retreat_settle') or
                    navigation_recovery_enabled(self.phase, None if self.skill is None else self.skill.state))
        if attitude['state'] == 'failed':
            return self._finish(False, 'attitude_recovery_timeout')
        if attitude['state'] == 'hold':
            self.layers.decision = {**(self.layers.decision or {}), 'execution_state': 'attitude_recovery_hold'}
            return self._output(np.zeros(3))
        if attitude['state'] == 'released':
            self.limiter.clear_guidance(self.position, self.now)
            self.tracker = None
            self._reset_subnavigation()
            if self.phase == 'navigate':
                self.phase = 'decide'
        if self.phase == 'skill':
            return self._skill_step(recognition)
        if self.phase in ('post_push_retreat', 'post_push_retreat_settle'):
            return self._post_push_retreat_step()
        if self.phase == 'navigate' and self.goal_kind == 'narrow_entry' and np.linalg.norm(
                self.position[:2]-self.narrow.entry) < .13:
            self.phase = 'cross_passage'
            self.tracker = None
            self.layers.global_path = (tuple(self.narrow.entry), tuple(self.narrow.exit))
            self.layers.local_path = ()
            return self._output(np.zeros(3))
        if self.phase == 'cross_passage':
            return self._cross_narrow()
        if (self._within_goal_tolerance() and (not self.timed_face_push or (self.auto_face and not self.stroke_dispatched) or
                (self._push_finished() and not self.recovery_pending_settle
                 and not self._tracker_route_start_blocked(self.layers.current_boxes)))):
            if self.goal_stop.update(self.position, self.linear, self.angular, self.tilt, self.now):
                return self._finish(True, 'goal_reached_and_stopped')
            return self._brake()
        self.goal_stop.reset()
        if self._observe_box_candidate():
            return self._brake()
        if self.phase == 'decide':
            return self._decide(recognition)
        if self.phase == 'inspect_blocking_box' or (
                self.goal_kind == 'box_view' and np.linalg.norm(self.position[:2]-self.endpoint) < .25):
            self.phase = 'inspect_blocking_box'
            return self._look_at_blocking_box(recognition)
        if self.goal_kind == 'passage_entry' and self.passage is not None:
            arrived = self.passage.observe_entry(self.position, self.linear, self.angular, self.tilt, self.now,
                                                 heading=self.heading, command=self.limiter.command)
            if arrived['entry_advanced']:
                self.tracker = None
                self.limiter.clear_guidance(self.position, self.now)
                self.phase = 'decide'
                return self._brake()
            if arrived['subgoal_braking']:
                return self._brake()
        if self.goal_kind == 'frontier':
            close = np.linalg.norm(self.position[:2]-np.asarray(self.endpoint)) < .35
            reconsider = close
            if not close and self.now >= self.next_reconsider and not self.tracker.staging_active:
                reconsider = self._task_route_available()
                self.next_reconsider = self.now+1.
            if reconsider:
                if close:
                    self.selector.reached_frontier(self.endpoint, self.layers.observed.sum())
                self.phase = 'decide'
                self.tracker = None
                return self._brake()
        action, detail = self.tracker.action(self.position[:2], self.heading, self.planner, self.layers.current_boxes)
        self.last_tracking = detail
        if self._reject_failed_frontier(detail):
            return self._brake()
        if detail.get('needs_replan') and self.now-self.last_replan >= self.layers.global_period:
            if self.goal_kind == 'narrow_entry':
                return self._leave_narrow('narrow_approach_blocked')
            self.tracker = None
            self.phase = 'decide'
            self.last_replan = self.now
            return self._brake()
        if self.now-self.last_replan >= self.layers.global_period and not self.tracker.staging_active:
            path, details = self._local_navigation_path()
            self.layers.local_path = details.get('local_prefix', ())
            # An identical local path must keep its measured blockage history.
            # Restarting it every second prevents the frontier rejection from firing.
            blocked_on_same_path = (detail.get('blocked_ticks', 0) > 0 and
                                    self.tracker._planned_path == tuple(tuple(p[:2]) for p in path))
            if path and not blocked_on_same_path:
                self.tracker = self._tracker(path, short_goal=self.goal_kind != 'task')
                self.layers.local_replans += 1
            self.last_replan = self.now
        return self._output(action['move_by_speed'])
