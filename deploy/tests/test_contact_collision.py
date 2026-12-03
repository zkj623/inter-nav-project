"""Actual callback calls, raw obstacle ownership and unknown-space preservation."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

from deploy.tests.scene_fixtures import SURVEYED_ROOM, fixed_box_config, legacy_config
from deploy.app.navigation import NavigationEngine
from deploy.tests.test_online_navigation import config, observation
from deploy.tests.test_interaction_execution import profile
from deploy.tests.test_registered_boxes import cloud
from grutopia_extension.interactive_navigation.box_push_navigation import BoxState


def fixture(navigation=None):
    p = profile()
    engine = NavigationEngine(navigation or config(), interaction={'contact_profile': p.to_dict()})
    checker = engine.contact_collision
    # Synthetic independently observed empty room, then measured target returns.
    checker.evidence.observed[:] = True
    checker.evidence.log_odds[:] = -4.
    dims = (.4, .3, .5)
    box = BoxState('B1', (1., .0), dims, local_dimensions=dims,
                   orientation=(1., 0., 0., 0.), center_z=.25)
    checker.points = cloud(center=box.xy, yaw=0., noise=0.)
    checker.last_scan = 1
    ctx = SimpleNamespace(box=box, boxes=[box], position=np.array([.1, 0., .3]),
                          heading=0., body_velocity=np.zeros(3))
    return engine, checker, ctx


def test_checked_clear_contact_path_is_actually_executable_not_typeerror():
    _, checker, ctx = fixture()
    before = checker.evidence.log_odds.copy()
    assert checker([.05, 0., 0.], ctx), checker.diagnostic
    assert checker.diagnostic['reason'] == 'measured_contact_sweep_clear'
    np.testing.assert_array_equal(before, checker.evidence.log_odds)


def test_non_target_return_is_not_hidden_by_whole_box_aabb():
    _, checker, ctx = fixture()
    checker.points = np.vstack([checker.points, [.63, 0., .3]])
    assert not checker([.15, 0., 0.], ctx)
    assert checker.diagnostic['reason'] == 'non_target_body_sweep_blocked'


def test_all_rejected_faces_wait_and_persist_only_for_current_task():
    from deploy.app.config import load
    from deploy.app.tasks import Tasks
    from deploy.tests.test_online_navigation import observation

    cfg = load()
    tasks = Tasks(cfg['navigation'], interaction=cfg['interaction'])
    goal = (4., 0., .31)
    tasks.start('navigate', goal, 1.)
    engine = tasks.engine
    box_id, = engine.pushable_ids
    directions = [(1., 0.), (0., 1.), (-1., 0.), (0., -1.)]
    engine.rejected_push_faces[box_id] = directions.copy()
    tasks.pause()
    tasks.resume(2.)
    assert engine.rejected_push_faces[box_id] == directions
    engine.observe(observation(), 2.)
    engine.trial_targets = {box_id}
    for now in (2., 4.):
        engine.now = now
        np.testing.assert_array_equal(engine._decide(None), np.zeros(3))
        assert engine.decision['reason'] == 'all_push_faces_rejected'
        assert engine.status == 'running' and not engine.execution.active and not engine.stroke_dispatched
    tasks.start('navigate', goal, 5.)
    assert not engine.rejected_push_faces


@pytest.mark.parametrize('face_mode', ['upper_short_end', 'auto'])
@pytest.mark.parametrize('motion', ['slip', 'early_arrival'])
def test_aligned_field_push_runs_until_sdk_timer_expires(motion, face_mode):
    from deploy.app.config import load
    from deploy.interaction.first_push import SHORT_END_PUSH_DISTANCE_M
    from deploy.interaction.skill_backend import create_push_skill
    from deploy.tests.test_sdk_contact_profile import permission

    cfg = legacy_config() if face_mode == 'auto' else fixed_box_config()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    speed = cfg['interaction']['timed_push_speed_mps']
    # Launch pose, face range, and time of the braking-grid veto in run 534084f4.
    box = BoxState('box-1', (1.295, -.825), (.30, .80, .30), local_dimensions=(.30, .80, .30),
                   orientation=(1., 0., 0., 0.), center_z=.15)
    plan = SimpleNamespace(box_id=box.id, direction=(0., -1.), push_distance=SHORT_END_PUSH_DISTANCE_M)
    engine.skill = create_push_skill(permission(object_id=box.id), plan, (0., 0.), (4., 0.),
                                     engine.contact_profile, upper_short_end=face_mode == 'upper_short_end',
                                     timed_face_push=True)
    engine.skill.contact_started = engine.now = 10.
    engine.position = np.array([1.295, .278, .32])
    engine.heading = -np.pi/2
    engine.linear = engine.angular = np.zeros(3)
    engine.tilt = 0.
    engine.layers.decision = {}
    ctx = SimpleNamespace(box=box, boxes=[box], position=engine.position, heading=engine.heading,
                          orientation=(np.sqrt(.5), 0., 0., -np.sqrt(.5)))
    engine.observation = {'lidar_captured_at': engine.now}
    if face_mode == 'auto':
        engine._include_map_bounds((-2., -4.), (4., 2.))
        engine.layers.observed[:] = engine.layers.global_observed[:] = True
        engine.layers._bind_local()
    else:
        engine.planner.free[:] = engine.planner.box_free[:] = False
        engine.contact_collision.evidence.static_occupied[:] = True
        engine.contact_collision.points = np.array([[1.30, -.24, .17]])
    np.testing.assert_allclose(engine._start_timed_push(ctx), [speed, 0., 0.])
    push = engine.skill.timed_push
    assert push.stroke_seconds == pytest.approx(2.0)
    assert not engine.stroke_dispatched
    engine.push_speed_sent(box.id, interaction_id=engine.interaction_command['id'], worker_at=10.03)

    def step(elapsed, forward):
        engine.now = push.sdk_started_at + elapsed
        # The timed command uses odometry. Its duration is independent of LiDAR.
        engine.observation['lidar_captured_at'] = engine.now - .60
        engine.position[:2] = push.origin + forward * push.forward
        return engine._timed_push_step()

    initial_duration = push.duration
    face_elapsed = push.approach_seconds + .30
    np.testing.assert_allclose(step(face_elapsed-.01, 0.), [speed, 0., 0.])
    assert push.face_reached_at is None
    velocity = step(face_elapsed, push.gap + .001)
    np.testing.assert_allclose(velocity, [speed, 0., 0.])
    assert push.face_reached_at == pytest.approx(push.sdk_started_at + face_elapsed)
    duration = engine.interaction_command['forward_duration_s']
    assert duration == pytest.approx(face_elapsed + push.stroke_seconds)
    assert duration < initial_duration
    travel = push.gap + (.001 if motion == 'slip' else push.distance + .01)
    np.testing.assert_allclose(step(duration-.005, travel), [speed, 0., 0.])
    np.testing.assert_allclose(step(duration+.001, travel), 0.)
    assert engine.phase == 'push_settle'
    done, = [event for event in engine.events if event.get('event') == 'timed_push_elapsed']
    assert done['reason'] == 'stroke_timer' and done['forward_travel_m'] == pytest.approx(travel)



@pytest.mark.parametrize('same_cell_obstacle', [False, True])
@pytest.mark.parametrize('window_only', [False, True])
def test_box_edge_cell_belongs_to_the_push_target_only_with_exclusive_returns(same_cell_obstacle, window_only):
    from deploy.interaction.first_push import trial_sweep_clear
    from deploy.perception.box_memory import BoxMapMemory
    from deploy.tests.test_online_navigation import observation
    field = fixed_box_config()['interaction']
    memory = BoxMapMemory()
    engine = NavigationEngine(config(), field, box_memory=memory)
    layers, planner = engine.layers, engine.planner
    box = BoxState('box-1', (1.02, .11), (.30, .80, .30), local_dimensions=(.30, .80, .30),
                   orientation=(1., 0., 0., 0.), center_z=.15)
    points = [[.87, .01, z] for z in (.13, .17, .21)]
    cell = planner.cell(points[0])
    assert not planner.box_mask(box)[cell]  # Centre is outside; measured face crosses this cell.
    if same_cell_obstacle:
        points.append([.815, .01, .17])
        assert planner.cell(points[-1]) == cell
    layers.observed[:] = True
    layers.evidence.log_odds[:] = -4.
    layers.evidence.log_odds[cell] = 3.  # Box edge previously mapped without identity.
    layers.local_hits[cell] = True
    if window_only:
        row = dict(object_id=box.id, track_id='0:box-1:1', valid=True, captured_at=.95, expires_at=1.15,
                   center=[*box.xy, box.center_z], dimensions_m=box.local_dimensions, long_axis_rad=np.pi/2)
        memory.observe(dict(geometry_source='window_two_faces', detections=[row]), 1.)
    engine.observe(observation(1, points=points), 1., [] if window_only else [box])
    assert engine._fresh_object(box.id) == (not window_only)
    assert bool(layers.tracked_occupied[cell]) == (not same_cell_obstacle)
    assert bool(layers.local_occupied[cell])  # The target remains a navigation obstacle.
    clear = trial_sweep_clear(planner, box, [1., 0.], [box], planner.free & planner.box_free, engine.contact_profile)
    assert clear == (not same_cell_obstacle)
    engine.observe(observation(2, points=points), 1.2, [])
    assert not planner.measured_box_cells and not planner.mixed_box_cells


def test_unknown_box_destination_is_not_cleared_by_target_motion():
    _, checker, ctx = fixture()
    # Cell ahead of the box (not behind the robot) has no free-ray evidence.
    region = checker.xy[..., 0] > 1.22
    checker.evidence.observed[region] = False
    before = checker.evidence.observed.copy()
    assert not checker([.20, 0., 0.], ctx)
    assert checker.diagnostic['reason'] == 'box_sweep_blocked_or_unknown'
    np.testing.assert_array_equal(before, checker.evidence.observed)


def test_field_map_holds_lid_jitter_after_first_command_and_tracks_cumulative_motion():
    from deploy.tests.test_online_navigation import observation

    field = fixed_box_config()['interaction']
    engine = NavigationEngine(config(), field)
    engine.push_speed_sent('box-1')
    box = BoxState('box-1', (1., .052), (.30, .80, .30), local_dimensions=(.30, .80, .30),
                   orientation=(1., 0., 0., 0.), center_z=.15)
    recognition = SimpleNamespace(top_returns=lambda scan, now: {box.id: np.array([[1., 0., .3]])})
    for i, offset in enumerate((0., .015, -.020, .025, .04, .06), start=1):
        measured = replace(box, xy=(1., box.xy[1]-offset))
        engine.observe(observation(i, points=[[1.8, 1.2, .2]]), i*.2, [measured], recognition)
        assert engine.current_proposals[box.id].xy == measured.xy
        if i == 1:
            original = engine.layers.tracked_occupied.copy()
        if i == 2:
            assert (original ^ engine.planner.box_mask(measured)).any()
        if abs(offset) <= .05:
            assert engine.layers.detected_boxes[box.id].xy == box.xy
            np.testing.assert_array_equal(engine.layers.tracked_occupied, original)
        else:
            assert engine.layers.detected_boxes[box.id].xy == measured.xy
            assert (original ^ engine.layers.tracked_occupied).any()


def test_confirmed_field_box_releases_its_old_floor_and_ring_for_navigation():
    from deploy.tests.test_online_navigation import observation

    field = fixed_box_config()['interaction']
    engine = NavigationEngine(config(), field)
    layers, checker, planner = engine.layers, engine.contact_collision, engine.planner
    box = BoxState('box-1', (1.02, .11), (.30, .80, .30), local_dimensions=(.30, .80, .30),
                   orientation=(1., 0., 0., 0.), center_z=.15)
    edge = planner.cell((1.05, .55))
    old = planner.cell(box.xy)
    far = planner.cell((1.05, .85))
    for grid in (layers.evidence, checker.evidence):
        grid.log_odds[edge] = 4.
    layers.static_occupied[edge] = layers.local_hits[edge] = True

    def observe(i, measured, points):
        tops = {} if measured is None else {box.id: np.array([[measured.xy[0]+dx, measured.xy[1], .30]
                                                               for dx in (-.02, 0., .02)])}
        recognition = SimpleNamespace(top_returns=lambda scan, now: tops,
                                      snapshot=lambda now: {box.id: {'latest_at': now}})
        engine.observe(observation(i, points=points), i*.12, [measured] if measured else [], recognition)

    background = [[-.8, -1., .15]]
    observe(1, box, background)
    assert layers.observed[edge] and checker.evidence.observed[edge]
    assert planner.free[edge] and not layers.local_occupied[edge] and not checker.evidence.occupied_mask()[edge]
    assert not layers.observed[far]
    assert planner.blocked(layers.current_boxes)[old] and layers.global_occupied[old]
    engine.push_speed_sent(box.id)
    observe(2, None, background)
    assert layers.global_occupied[old]
    moved = replace(box, xy=(1.02, -.99))
    observe(3, moved, background)
    new = planner.cell(moved.xy)
    assert layers.global_occupied[new] and layers.local_occupied[new]
    for cell in (old, edge):
        assert layers.global_observed[cell] and layers.observed[cell] and checker.evidence.observed[cell]
        assert not layers.global_occupied[cell] and not layers.local_occupied[cell]
        assert planner.free[cell] and not checker.evidence.occupied_mask()[cell]
    # Complete the surrounding room survey so clearance tests the old box alone.
    layers.observed[:] = True
    layers.refresh_global()
    with layers.global_planning() as boxes:
        assert planner.path((.25, .15), (1.85, .15), boxes)
        assert not planner.blocked(boxes)[old] and planner.blocked(boxes)[new]
    observe(4, None, [[1.05, .15, .15]])
    assert layers.local_occupied[old]  # New measurements can still change the old floor.


def test_missing_current_target_surface_blocks_contact():
    _, checker, ctx = fixture()
    checker.points = np.array([[2., -1., .4], [2., -1.1, .4], [2., -1.2, .4]])
    assert not checker([.05, 0., 0.], ctx)
    assert checker.diagnostic['reason'] == 'target_surface_not_measured'


@pytest.mark.parametrize('auto_face', [False, True])
def test_post_push_reset_keeps_confirmed_floor_and_ring_without_new_rays(auto_face):
    from deploy.app.config import load
    from deploy.tests.test_online_navigation import observation
    field = (load() if auto_face else fixed_box_config())['interaction']
    engine = NavigationEngine(config(), field)
    layers, planner = engine.layers, engine.planner
    box = BoxState('box-1', (1., .10), (.30, .80, .30), local_dimensions=(.30, .80, .30),
                   orientation=(1., 0., 0., 0.), center_z=.15)
    mixed = planner.cell((1.05, .35))
    outside = planner.cell((1.05, .85))
    mask = np.zeros_like(layers.observed)
    mask[mixed] = True
    engine.observe(observation(1, points=[[.87, .01, z] for z in (.13, .17, .21)]), 1., [box])
    area = layers.box_floor_areas[box.id].copy()
    clear = area & ~mask
    assert layers.tracked_occupied[planner.cell(box.xy)] and area[planner.cell((1.05, .55))]
    assert not area[outside] and not layers.observed[outside]
    planner.mixed_box_cells[box.id] = mask
    engine.map_observed_at = .95
    engine._retire_object_tracks({box.id}, 'post_push_box_unknown', after_push=True)
    assert not layers.current_boxes and not layers.global_boxes
    assert layers.observed[area].all() and layers.global_observed[area].all()
    assert planner.free[clear].all() and not layers.global_occupied[clear].any()
    assert layers.local_occupied[mixed] and not planner.free[mixed]
    assert not layers.observed[outside]
    assert layers.events[-1]['cells_reset_to_unknown'] == 0
    # Neither an unrelated scan nor a goal change should erase the known floor.
    engine.observe(observation(2, points=[[-.8, -1., .15]]), 1.2)
    engine.set_goal((2., 0.), 1.3)
    assert planner.free[clear].all() and layers.global_observed[area].all()
    # New, independent returns on the old floor still participate in avoidance.
    engine.observe(observation(3, points=[[1.05, .15, .15]]), 1.5)
    assert layers.local_occupied[planner.cell((1.05, .15))]


def test_field_box_pose_update_between_scans_preserves_earlier_floor():
    from deploy.app.config import load
    from deploy.tests.test_online_navigation import observation

    field = load()['interaction']
    engine = NavigationEngine(config(), field)
    layers = engine.layers
    box = BoxState('box-1', (1., .10), (.30, .80, .30), local_dimensions=(.30, .80, .30),
                   orientation=(1., 0., 0., 0.), center_z=.15)
    packet = observation(1, points=[[.87, .01, z] for z in (.13, .17, .21)])
    engine.observe(packet, 1., [box])
    covered = layers.box_floor_areas[box.id].copy()
    old = layers.tracked_occupied.copy()
    obstacle = engine.planner.cell((1.05, .35))
    assert old[obstacle]
    layers.local_hits[obstacle] = True
    layers.hit_time[obstacle] = 1.
    engine.push_speed_sent(box.id)
    # BoxMapMemory can publish a new fitted pose between admitted LiDAR scans.
    moved = replace(box, xy=(1., -.95))
    layers.detected_boxes[box.id] = moved
    layers.update(1.2, packet, (), force=True)
    assert layers.scan_count == 1 and not layers.tracked_occupied[old].any()
    assert layers.observed[covered].all() and layers.global_observed[covered].all()
    assert not engine.planner.free[obstacle] and layers.local_occupied[obstacle]
    old[obstacle] = False
    assert engine.planner.free[old].all()
    assert layers.global_occupied[engine.planner.cell(moved.xy)]


def test_trailing_short_edge_waits_for_a_new_scan_while_an_obstacle_ahead_blocks():
    from deploy.interaction.skill_backend import create_push_skill
    from deploy.tests.test_sdk_contact_profile import permission

    field = fixed_box_config()['interaction']
    engine = NavigationEngine(config(), field)
    checker = engine.contact_collision
    checker.evidence.observed[:] = True
    dims = (.8, .30, .30)
    box = BoxState('B1', (1., 0.), dims, local_dimensions=dims, orientation=(1., 0., 0., 0.), center_z=.15)
    checker.top_returns = {box.id: np.array([[1., y, .30] for y in (-.05, 0., .05)])}
    plan = SimpleNamespace(box_id=box.id, direction=(1., 0.), push_distance=.1)
    skill = create_push_skill(permission(), plan, (0., 0.), (2., 0.), engine.contact_profile, upper_short_end=True)
    ctx = SimpleNamespace(box=box, boxes=[box], position=np.array([-.35, 0., .32]), heading=0.,
                          body_velocity=np.zeros(3), layers=engine.layers, now=1.)
    skill.state, skill.contact_started = 'engage', .9
    cmd = [.12, 0., 0.]
    checker.points = np.array([[.54, .08, .15]])
    assert not checker(cmd, ctx)
    assert checker.diagnostic['reason'] == 'box_edge_needs_new_scan'
    wait = skill._fail(ctx, 'contact_motion_blocked')
    assert wait.status == 'running' and not any(wait.velocity) and skill.state == 'engage'
    checker.points = np.vstack([checker.points, [1.46, .08, .15]])
    assert not checker(cmd, ctx) and checker.diagnostic['reason'] == 'box_sweep_obstacle'
    checker.points = np.array([[2.5, .8, .15]])
    assert checker(cmd, ctx)


def test_throttled_map_keeps_contact_rays_and_lid_on_the_same_scan():
    from deploy.tests.test_online_navigation import observation

    engine, checker, ctx = fixture()
    layers, box = engine.layers, ctx.box
    first = observation(10, points=[[2., -1., .2]])
    lid = np.array([[1., y, .5] for y in (-.05, 0., .05)])
    layers.top_returns = {box.id: lid}
    layers.update(1., first, (box,), force=True)
    checker.update(first, layers)
    assert checker.target_measured(box, 10)
    next_scan = observation(11, points=[[2., 1., .2]])
    layers.top_returns = {}
    assert not layers.update(1.0996, next_scan, (box,))
    checker.update(next_scan, layers)
    assert checker.target_measured(box, 10) and not checker.target_measured(box, 11)
    last_global = layers.last_global
    assert layers.update(1.0996, next_scan, (box,), force_local=True)
    assert layers.last_global == last_global
    checker.update(next_scan, layers)
    assert checker.last_scan == 11
    assert not checker.target_measured(box, 10) and not checker.target_measured(box, 11)
    # A later delivery of the matching lid may fill the gap without fusing its rays twice.
    before = checker.evidence.log_odds.copy()
    layers.top_returns = {box.id: lid}
    checker.update(next_scan, layers)
    assert checker.target_measured(box, 11)
    np.testing.assert_array_equal(checker.evidence.log_odds, before)


def test_box_corners_must_remain_inside_map_even_if_center_is_inside():
    _, checker, ctx = fixture()
    ctx.box = replace(ctx.box, xy=(2.85, 0.))
    ctx.boxes = [ctx.box]
    checker.points = cloud(center=ctx.box.xy, yaw=0., noise=0.)
    assert not checker([.05, 0., 0.], ctx)
    assert checker.diagnostic['reason'] == 'box_sweep_outside_map'


def test_box_cannot_be_pushed_over_field_wall_even_with_measured_free_cells():
    nav = config(world_boundary=True)
    nav['mapping']['x_limits'] = [-3., 1.24]
    _, checker, ctx = fixture(nav)
    assert checker.world_boundary.contains(ctx.box.xy)
    assert not checker([.15, 0., 0.], ctx)
    assert checker.diagnostic['reason'] == 'box_sweep_outside_world_boundary'


def test_auto_face_can_park_over_virtual_line_but_checks_real_exterior_returns():
    from deploy.app.config import ROOT, load
    from deploy.interaction.first_push import SHORT_END_PUSH_DISTANCE_M, trial_sweep_clear
    cfg = load(SURVEYED_ROOM, interaction_path=ROOT/'configs/interaction.yaml')
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    planner, layers = engine.planner, engine.layers
    fence = engine.world_boundary.y[0]
    dims = (.30, .80, .30)
    box = BoxState('box-1', (1.5, fence+.46), dims, local_dimensions=dims, orientation=(1., 0., 0., 0.))
    direction = np.array([0., -1.])
    destination = np.asarray(box.xy) + direction*SHORT_END_PUSH_DISTANCE_M
    assert not engine.world_boundary.contains(destination)
    exterior = planner.cell((1.5, fence-.5))
    assert not planner.free[exterior]

    def clear():
        return trial_sweep_clear(planner, box, direction, [box], planner.free, engine.contact_profile,
                                 SHORT_END_PUSH_DISTANCE_M, speed=.50)

    assert clear()
    layers.scan_masks(np.array([1.5, fence+.8, .18]), np.array([[1.5, fence-.5, .18]]),
                      max_range=5., min_range=.05)
    assert layers.field_survey.measured_obstacles[exterior]
    assert not clear()


@pytest.mark.parametrize('depth, center_clearance, robot_fits', [(.80, .86, True), (.80, .46, False), (.30, .19, False)])
def test_auto_push_preflight_applies_field_line_to_robot_at_end_of_stroke(depth, center_clearance, robot_fits):
    from deploy.app.config import ROOT, load
    from deploy.interaction.first_push import SHORT_END_PUSH_DISTANCE_M, timed_stroke_distance
    from deploy.interaction.skill_backend import create_push_skill
    from deploy.tests.test_sdk_contact_profile import permission

    cfg = legacy_config(SURVEYED_ROOM, interaction_path=ROOT/'configs/interaction.yaml')
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    engine.layers.observed[engine.layers.interior] = True
    engine.layers._bind_local()
    dims = (1.1-depth, depth, .30)
    speed = cfg['interaction']['timed_push_speed_mps']
    stroke = timed_stroke_distance(SHORT_END_PUSH_DISTANCE_M, speed)
    # Clearances are for a 1.0 m stroke; a faster push travels further in the same time.
    box = BoxState('box-1', (1.5, engine.world_boundary.y[0]+center_clearance+stroke-1.), dims,
                   local_dimensions=dims, orientation=(1., 0., 0., 0.), center_z=.15)
    plan = SimpleNamespace(box_id=box.id, direction=(0., -1.), push_distance=SHORT_END_PUSH_DISTANCE_M)
    engine.skill = create_push_skill(permission(object_id=box.id), plan, (0., 0.), (4., 0.),
                                     engine.contact_profile, timed_face_push=True)
    engine.skill.contact_started = engine.now = 10.
    engine.heading, engine.tilt = -np.pi/2, 0.
    engine.position = np.array([1.5, box.xy[1]+depth/2+engine.contact_profile.nose_offset_m+.30, .32])
    engine.linear = engine.angular = np.zeros(3)
    engine.layers.decision = {}
    engine.observation = {'lidar_captured_at': engine.now}
    ctx = SimpleNamespace(box=box, boxes=[box], position=engine.position, heading=engine.heading,
                          orientation=(np.sqrt(.5), 0., 0., -np.sqrt(.5)))
    velocity = engine._start_timed_push(ctx)
    if robot_fits:
        assert engine.phase == 'timed_push' and velocity[0] > 0.
        assert engine.skill.timed_push.stroke_seconds == pytest.approx(2.0)
        assert engine.skill.timed_push.distance == pytest.approx(stroke)
    else:
        np.testing.assert_array_equal(velocity, np.zeros(3))
        assert not engine.execution.active and engine.events[-1]['reason'] == 'robot_push_outside_world_boundary'


@pytest.mark.parametrize('reaches_face', [True, False])
@pytest.mark.parametrize('gap,route_push,speed', [(.402, .25, .5), (.469, .10, .5), (.402, .10, .25)])
def test_field_push_waits_for_the_odometry_gap_and_ignores_clouds(monkeypatch, reaches_face, gap, route_push, speed):
    from deploy.app.config import load
    from deploy.interaction.skill_backend import create_push_skill
    from deploy.tests.test_sdk_contact_profile import permission

    cfg = legacy_config()
    cfg['interaction']['timed_push_speed_mps'] = speed
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    engine._include_map_bounds((-2., -2.), (4., 2.))
    engine.layers.observed[:] = engine.layers.global_observed[:] = True
    engine.layers._bind_local()
    dims = (.80, .30, .30)
    # Runs c7f57eec and d1f95e4f cover a short approach and a half-second stroke.
    center_x = gap + engine.contact_profile.nose_offset_m + dims[0]/2
    box = BoxState('box-1', (center_x, 0.), dims, local_dimensions=dims, orientation=(1., 0., 0., 0.), center_z=.15)
    plan = SimpleNamespace(box_id=box.id, direction=(1., 0.), push_distance=route_push)
    engine.skill = create_push_skill(permission(object_id=box.id), plan, (0., 0.), (4., 0.),
                                     engine.contact_profile, timed_face_push=True)
    engine.skill.contact_started = engine.now = 10.
    engine.position = np.array([0., .0965, .3696])
    engine.heading = engine.tilt = 0.
    engine.linear = engine.angular = np.zeros(3)
    engine.layers.decision = {}
    engine.observation = {'lidar_captured_at': engine.now}
    ctx = SimpleNamespace(box=box, boxes=[box], position=engine.position, heading=0., orientation=box.orientation)
    engine.status = 'running'
    engine.planner.free[:] = False
    cloud_points = [[.52, .20, .17], [.52, .20, .25]]
    engine.contact_collision.points = np.array(cloud_points)
    velocity = engine._start_timed_push(ctx)
    push = engine.skill.timed_push
    forward = [speed, 0., 0.]
    np.testing.assert_allclose(velocity, forward)
    assert push.speed == engine.interaction_command['limits']['max_vx'] == speed
    assert push.approach_timeout == pytest.approx(gap/.05)
    minimum_stroke = 2.0
    assert push.stroke_seconds == pytest.approx(minimum_stroke)
    assert push.distance == pytest.approx(push.speed*minimum_stroke)
    engine.push_speed_sent(box.id, interaction_id=engine.interaction_command['id'], worker_at=engine.now)

    def unexpected_mapping(*args, **kwargs):
        pytest.fail('The timed stroke must not wait for mapping or collision checks')

    monkeypatch.setattr(engine.layers, 'update', unexpected_mapping)
    monkeypatch.setattr(engine.contact_collision, 'update', unexpected_mapping)
    def step(i, elapsed, travel, points=()):
        now = push.sdk_started_at + elapsed
        position = np.r_[push.origin + travel * push.forward, .3696]
        obs = observation(step=i, position=position, points=points)
        obs['lidar_captured_at'] = now - .60
        return engine.update(obs, now)

    np.testing.assert_allclose(step(1, 2.01, .14, cloud_points), forward)
    np.testing.assert_allclose(step(2, 3.26, .18), forward)
    assert push.face_reached_at is None
    if reaches_face:
        face_elapsed = 7.50
        np.testing.assert_allclose(step(3, face_elapsed, gap+.001, cloud_points), forward)
        assert push.face_reached_at == pytest.approx(push.sdk_started_at + face_elapsed)
        cutoff = face_elapsed + minimum_stroke
        assert engine.interaction_command['forward_duration_s'] == pytest.approx(cutoff)
        assert engine.interaction_command['limits']['max_vx'] == speed
        np.testing.assert_allclose(step(4, face_elapsed+.51, gap+route_push), forward)
        np.testing.assert_allclose(step(5, cutoff-.01, gap+push.distance+.01), forward)
        np.testing.assert_array_equal(step(6, cutoff+.01, gap+push.distance+.01, cloud_points), np.zeros(3))
        assert engine.phase == 'push_settle'
        elapsed, = [event for event in engine.events if event['event'] == 'timed_push_elapsed']
        assert elapsed['stroke_elapsed_s'] == pytest.approx(minimum_stroke+.01)
    else:
        assert step(3, push.approach_timeout+.01, .18, cloud_points) is None
        assert engine.result['reason'] == 'push_aside:timed_push_gap_not_reached'
        assert push.face_reached_at is None
        timeout, = [event for event in engine.events if event['event'] == 'timed_push_approach_timeout']
        assert timeout['forward_travel_m'] == pytest.approx(.18)


def test_retreat_uses_translation_stopping_response(monkeypatch):
    from deploy.interaction import collision
    _, checker, ctx = fixture()
    checker.profile = replace(checker.profile, translation_stop_seconds=1.5, push_stop_seconds=.2)
    horizons = []
    monkeypatch.setattr(collision, 'body_motion_clear', lambda *args, **kw: horizons.append(kw['horizon']) or True)
    ctx.body_velocity = np.array([.1, 0., 0.])
    assert checker([-.05, 0., 0.], ctx, pushing=False)
    retreat = horizons[-1]
    assert checker([.05, 0., 0.], ctx, pushing=True)
    assert retreat > horizons[-1]


def test_measured_lateral_drift_is_checked_against_raw_non_target_returns():
    _, checker, ctx = fixture()
    ctx.body_velocity = np.array([0., .2, 0.])
    checker.points = np.vstack([checker.points, [.3, .42, .3]])
    assert not checker([.05, 0., 0.], ctx)
    assert checker.diagnostic['reason'] == 'measured_body_stop_sweep_blocked'


@pytest.mark.parametrize('obstacle', ['return', 'contact_map', 'navigation_map', 'mixed', 'other_box'])
def test_field_box_can_slide_into_unknown_but_stops_for_obstacles(obstacle):
    from deploy.interaction.first_push import trial_sweep_clear
    from deploy.interaction.skill_backend import create_push_skill
    from deploy.tests.test_sdk_contact_profile import permission
    field = fixed_box_config()['interaction']
    engine = NavigationEngine(config(), field)
    checker = engine.contact_collision
    checker.evidence.observed[:] = True
    checker.evidence.log_odds[:] = -4.
    box = BoxState('B1', (1., 0.), (.4, .3, .5), local_dimensions=(.4, .3, .5),
                   orientation=(1, 0, 0, 0), center_z=.25)
    checker.points = cloud(center=box.xy, yaw=0., noise=0.)
    # Unobserved space just beyond the far end of the box.
    checker.evidence.observed[checker.xy[..., 0] > 1.22] = False
    checker.last_scan = 1
    plan = SimpleNamespace(box_id=box.id, direction=(1., 0.), push_distance=.2)
    skill = engine.skill = create_push_skill(permission(), plan, (0., 0.), (2., 0.),
                                             engine.contact_profile, upper_short_end=True)
    skill.state = 'engage'
    ctx = SimpleNamespace(box=box, boxes=[box], position=np.array([-.1, 0., .32]),
                          heading=0., body_velocity=np.zeros(3), limiter=engine.limiter)
    command = np.array([.12, 0., 0.])
    assert engine._check_contact_motion(command, ctx)
    points = checker.points
    checker.points = np.vstack([points, [.45, 0., .2]])
    assert not engine._check_contact_motion(command, ctx)
    assert checker.diagnostic['reason'] == 'non_target_body_sweep_blocked'
    checker.points = points
    ctx.position[0] = .23
    unseen = checker.xy[..., 0] > 1.22
    layers, planner = engine.layers, engine.planner
    ctx.planner = planner
    layers.observed[:] = layers.global_observed[:] = ~unseen
    layers._bind_local()
    before = layers.observed.copy()
    assert skill.box_within_stopping_reach(ctx, command)
    assert engine._check_contact_motion(command, ctx)
    assert trial_sweep_clear(planner, box, plan.direction, ctx.boxes, planner.free & planner.box_free, engine.contact_profile)
    assert skill.backend.motion_clear(skill, ctx, command, contact=True)
    np.testing.assert_array_equal(layers.observed, before)
    assert not planner.free[unseen].any() and not checker.evidence.observed[unseen].any()
    # A single return in the otherwise unobserved box path must still win.
    xy = (1.25, .05)
    cell = planner.cell(xy)
    if obstacle == 'return':
        checker.points = np.vstack([points, [*xy, .17]])
    elif obstacle == 'contact_map':
        checker.evidence.log_odds[cell] = 4.
        checker.evidence.observed[cell] = True
    elif obstacle == 'navigation_map':
        layers.static_occupied[cell] = True
    elif obstacle == 'mixed':
        mixed = np.zeros_like(before)
        mixed[cell] = True
        planner.mixed_box_cells = {box.id: mixed}
    else:
        ctx.boxes.append(BoxState('neighbor', xy, (.12, .12, .24)))
    if obstacle in ('navigation_map', 'mixed', 'other_box'):
        assert not trial_sweep_clear(planner, box, plan.direction, ctx.boxes, planner.free & planner.box_free, engine.contact_profile)
        assert not skill.backend.motion_clear(skill, ctx, command, contact=True)
    assert not engine._check_contact_motion(command, ctx)
    assert checker.diagnostic['reason'] == 'box_sweep_obstacle'
    assert tuple(checker.diagnostic['cell_rc']) == planner.cell(checker.diagnostic['cell_xy_m'])


def test_auto_face_treats_unknown_as_a_possible_continuation_only():
    from deploy.app.config import ROOT, load

    cfg = legacy_config(SURVEYED_ROOM, interaction_path=ROOT/'configs/interaction.yaml')
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    layers, planner = engine.layers, engine.planner
    dims = (.30, .80, .30)
    box = BoxState('B1', (1.3, -.65), dims, local_dimensions=dims, orientation=(1., 0., 0., 0.))
    start, goal = (0., 0.), (4., 0.)
    stripe = planner.cell((2.2, 0.))[1]
    layers.observed[:] |= layers.interior
    layers.observed[:, stripe:] = False
    layers.global_observed[:] = layers.observed
    layers._bind_local()
    local = planner.free.copy()
    with layers.global_planning():
        def select():
            return planner.first_contact_plan(start, [box], {box.id}, planner.box_free & local, engine.contact_profile,
                                              goal=goal, auto_push_speed=.25, prediction=layers.predicted_route_planner())

        known = planner.planning_observed.copy()
        assert not planner.path(start, goal, [])
        plan = select()
        assert plan is not None and plan.direction[1] < -.99
        assert all(known[planner.cell(xy)] for xy in plan.approach_path)
        np.testing.assert_array_equal(planner.planning_observed, known)
        assert not planner.path(start, goal, [])
        # A measured wall filling the field still disconnects the goal.
        layers.static_occupied[:, stripe] = True
        assert select() is None


def test_auto_face_explores_observed_floor_after_push_until_goal_route_opens():
    from deploy.app.config import ROOT, load
    from deploy.tests.test_online_navigation import observation

    cfg = load(SURVEYED_ROOM, interaction_path=ROOT/'configs/interaction.yaml')
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    goal = (4., 0., .32)
    engine.set_goal(goal, 1.)
    engine.observe(observation(points=[[.3, 0., .04]]), 1.)
    engine.stroke_dispatched = True
    engine.trial_report = {'reason': 'timed_push_released'}
    layers, planner = engine.layers, engine.planner
    interior = layers.interior.copy()
    interior[:, planner.cell((2.2, 0.))[1]:] = False
    layers.observed[:] |= interior
    layers.refresh_global(reason='partial_survey')
    layers._bind_local()
    engine._decide(None)
    assert engine.decision['kind'] == 'explore' and engine.goal_kind == 'frontier'
    assert layers.observed[planner.cell(engine.endpoint)] and engine.goal == goal

    layers.observed[:] |= layers.interior
    layers.refresh_global(reason='survey_extended')
    layers._bind_local()
    engine._decide(None)
    assert engine.decision['reason'] == 'post_push_route_observed' and engine.endpoint == goal[:2]
