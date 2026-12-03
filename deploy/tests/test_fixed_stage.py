"""A pinned side stage near a wall must be reached with measured body motion."""
import math
from dataclasses import replace

import numpy as np
import pytest

from deploy.tests.scene_fixtures import fixed_box_config
from deploy.app.navigation import NavigationEngine
from grutopia_extension.interactive_navigation.box_push_navigation import BoxState, PushPlan


@pytest.mark.parametrize('lateral_response,blocked', [(1., False), (.5, False), (0., False), (1., True)])
def test_stalled_final_leg_keeps_its_target_and_requires_settled_arrival(lateral_response, blocked, monkeypatch):
    cfg = fixed_box_config()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    engine.set_goal((4., 0., .32), 0.)
    engine.full_motion_feedback = True
    stage = np.array([1.17, .335])
    direction = np.array([.055, -math.sqrt(1-.055**2)])
    box = BoxState('box-1', (1.43, -.77), (.40, .88, .36), local_dimensions=(.30, .80, .30),
                   orientation=(1., 0., 0., 0.), center_z=.15)
    plan = PushPlan(box.id, box.xy, tuple(box.xy + .30*direction), tuple(direction), tuple(stage), (), .30, 0.)
    engine.box_approach = plan
    engine.layers.current_boxes = [box]
    engine.layers.detected_boxes[box.id] = engine.layers.approach_reference = box
    engine.layers.decision = {}
    engine.phase = 'box_approach'
    engine.layers.observed[:] = True
    engine.layers.global_observed[:] = True
    engine.planner.free[:] = True
    engine.planner.free[:, engine.planner.cell((1.75, .35))[1]] = False
    monkeypatch.setattr(engine, '_route', lambda target: [tuple(target)])
    # A forward request moves the trunk up to 6 cm without advancing the feet.
    # After rotation only the portion above the simulated lateral deadband steps.
    base = np.array([.99, .31])
    pos = base.copy()
    lean = np.zeros(2)
    velocity = np.zeros(2)
    yaw, yaw_rate = .11, 0.
    peak = 0.
    for i in range(1, 530):
        engine.now = engine.planner.control_time = .1*i
        engine.position, engine.heading, engine.tilt = np.r_[pos, .32], yaw, 0.
        engine.linear, engine.angular = np.r_[velocity, 0.], np.array([0., 0., yaw_rate])
        engine.limiter.observe([*velocity, yaw_rate], engine.now, body_state=(engine.position, engine.linear, engine.angular, 0.))
        phase = engine.phase
        if blocked and phase == 'box_stage_brake':
            engine.planner.free[engine.planner.cell((1.17, -.10))] = False
        cmd = engine._approach_box_face(None)
        assert engine.box_approach is plan and engine.interaction_command is None
        if cmd is None or engine.phase == 'box_confirm':
            break
        if phase == 'box_stage_translate':
            peak = max(peak, abs(cmd[1]))
        c, s = math.cos(yaw), math.sin(yaw)
        axes = np.array([[c, -s], [s, c]])
        base += .1 * axes[:, 1] * lateral_response * np.sign(cmd[1]) * max(0., abs(cmd[1])-.25)
        lean += .27 * (axes @ (.06*np.clip(cmd[:2]/[.18, .30], -1., 1.) * [1., 1./3]) - lean)
        new_pos = base+lean
        velocity, pos = axes.T @ (new_pos-pos)/.1, new_pos
        yaw_rate = np.sign(cmd[2]) * np.interp(abs(cmd[2]), [0., .32, .60, .70], [0., .02, .39, .45])
        yaw += .1*yaw_rate
    events = [e['event'] for e in engine.events]
    assert events.count('box_stage_stalled') == 1
    if blocked or not lateral_response:
        reason = 'fixed_stage_turn_blocked' if blocked else 'fixed_stage_no_progress'
        assert engine.result['reason'] == 'push_aside:'+reason
        assert 'box_stage_reached_after_sidestep' not in events
    else:
        assert engine.phase == 'box_confirm' and peak >= .29
        assert np.linalg.norm(pos-stage) < .08 and np.linalg.norm(base-stage) < .08
        assert events.index('box_stage_reached_after_sidestep') < events.index('box_face_aligned')


@pytest.mark.parametrize('responds', [True, False])
def test_turn_rebound_requires_net_angular_progress(responds):
    from deploy.interaction.motion import SdkHeadingTrim, SdkNavigationMotion
    from deploy.tests.test_sdk_contact_profile import fixture
    from deploy.interaction.profile import ContactProfile
    cfg = fixed_box_config()
    profile = ContactProfile.from_dict(cfg['interaction']['contact_profile'])
    _, ctx = fixture()
    SdkNavigationMotion(profile).bind(ctx.planner)
    ctx.limiter.yaw_acceleration = profile.yaw_acceleration_rps2
    turn = SdkHeadingTrim(0., math.radians(6), acceptance_tolerance=math.radians(7),
                          profile=profile, compensate_rebound=True)
    grounded = heading = math.radians(8.6)
    lean = rate = 0.
    peak = 0.
    for i in range(200):
        now = .1*i
        ctx.limiter.observe([0., 0., rate], now)
        cmd, done, detail = turn.update(ctx.position, heading, ctx.planner, [], ctx.limiter, now,
                                        np.zeros(3), np.array([0., 0., rate]), 0.)
        ctx.limiter.accept(cmd, now)
        peak = max(peak, abs(cmd[2]))
        if done or turn.failed:
            break
        if responds:
            grounded += .1*np.sign(cmd[2])*max(0., abs(cmd[2])-.52)
        lean += .3*(math.radians(3.6)*np.clip(cmd[2]/.5, -1., 1.) - lean)
        new_heading = grounded + lean
        rate, heading = (new_heading-heading)/.1, new_heading
    assert detail['measured_rebound_rad'] > 0.
    if responds:
        assert done and abs(grounded) < math.radians(7) and peak > .52
    else:
        assert turn.failed == 'sdk_heading_stalled' and not done


@pytest.mark.parametrize('stepping', [True, False])
def test_lid_centering_tracks_net_motion_through_yaw_jitter(stepping):
    from deploy.interaction.motion import SdkNavigationMotion
    from deploy.interaction.profile import ContactProfile
    from deploy.interaction.skill_backend import create_push_skill
    from deploy.tests.test_sdk_contact_profile import fixture, permission
    cfg = fixed_box_config()
    profile = ContactProfile.from_dict(cfg['interaction']['contact_profile'])
    base, ctx = fixture()
    skill = create_push_skill(permission(), base.plan, (0, 0), (1, 0), profile, upper_short_end=True)
    skill.state = 'align_lateral'
    ctx.box = replace(ctx.box, xy=(1.1, 0.))
    ctx.boxes = [ctx.box]
    SdkNavigationMotion(profile).bind(ctx.planner)
    ctx.limiter.linear_acceleration = cfg['navigation']['linear_acceleration']
    ctx.limiter.accept(np.zeros(3), 0.)
    target = ctx.position[:2] + [0., .18]
    grounded = ctx.position[:2].copy()
    lean = np.zeros(2)
    for i in range(1, 201):
        ctx.now = i*.1
        ctx.heading = math.radians(6.7 if i%2 else 7.2)
        cmd, done = skill.backend.translate(skill, ctx, target, np.array([0., 1.]), profile.lateral_mps, .03)
        assert skill.state == 'align_lateral' and cmd[2] == 0.
        if i == 1:
            assert cmd[1] > .40  # Clear path, including the first gait request.
        result = skill.backend.after_step(skill, ctx, skill._output(cmd))
        if result.state == 'recheck_lid':
            assert not stepping and result.status == 'running' and not any(result.velocity)
            assert result.events[-1]['reason'] == 'lid_centering_no_progress'
            return
        ctx.limiter.accept(cmd, ctx.now)
        if done:
            break
        c, s = math.cos(ctx.heading), math.sin(ctx.heading)
        axes = np.array([[c, -s], [s, c]])
        if stepping:
            # Model a gait that only steps above the previous 0.40 m/s cap.
            grounded += .1 * axes @ (np.sign(cmd[:2])*np.maximum(np.abs(cmd[:2])-.40, 0.))
        lean += .3 * (axes @ (.02*np.clip(cmd[:2]/.3, -1., 1.))-lean)
        pos = grounded+lean
        ctx.body_velocity[:2] = axes.T @ (pos-ctx.position[:2])/.1
        ctx.position[:2] = pos
        ctx.limiter.observe([*ctx.body_velocity[:2], 0.], ctx.now)
    assert stepping and done and abs(grounded[1]-target[1]) < .03


def test_sidestep_updates_only_nearby_obstacles_and_reuses_same_scan(monkeypatch):
    from deploy.app.config import load
    from deploy.tests.test_online_navigation import observation

    cfg = load()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    engine._include_map_bounds((-60., -15.), (60., 15.))
    engine.layers.observed[:] = engine.layers.global_observed[:] = True
    engine.layers.has_mapped_floor = True
    engine.layers._bind_local()
    engine._use_contact_motion(engine.contact_profile)
    initial = engine.layers.scan_count, engine.layers.global_updates
    side_hit = (0., .50)
    first = observation(step=5, points=[[*side_hit, .25], [0., .80, 0.]])
    full_update = engine.layers.update

    def no_full_map(*args, **kwargs):
        pytest.fail('Side alignment must not build the full navigation map')

    monkeypatch.setattr(engine.layers, 'update', no_full_map)
    engine.observe(first, .1, sidestep_only=True)
    view = engine._sidestep_planner
    assert max(view.free.shape) <= 41 and engine.planner.free.shape != view.free.shape
    assert not view.free[view.cell(side_hit)] and engine.planner.free[engine.planner.cell(side_hit)]
    assert view.free[view.cell((0., .80))]  # Floor returns are excluded.
    engine.observe(first, .2, sidestep_only=True)
    assert engine._sidestep_planner is view
    engine.observe(observation(step=6, points=[[0., .50, 0.]]), .3, sidestep_only=True)
    view = engine._sidestep_planner
    assert view.free[view.cell(side_hit)]
    assert (engine.layers.scan_count, engine.layers.global_updates) == initial
    monkeypatch.setattr(engine.layers, 'update', full_update)
    engine.observe(first, .4)
    assert engine._sidestep_planner is None and engine.layers.scan_count == initial[0] + 1


@pytest.mark.parametrize('travel,rotation', [(.12, 0.), (0., 22.)])
def test_stationary_box_guidance_requires_independent_fits_before_replacing_stage(travel, rotation, monkeypatch):
    from deploy.perception.box_memory import BoxMapMemory
    from deploy.tests.test_online_navigation import observation
    cfg = fixed_box_config()
    memory = BoxMapMemory()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'], box_memory=memory)
    engine.set_goal((4., 0., .32), 0.)
    key = 'box-1'
    plan = PushPlan(key, (1.3, -.85), (1.3, -1.15), (0., -1.), (1.3, .25), (), .30, 0.)
    monkeypatch.setattr(engine, '_subnavigation', lambda target: (np.zeros(3), False, None))
    def feed(stamp, x, degrees, *, window=False):
        angle = math.radians(degrees)
        row = dict(object_id=key, valid=True, center=[1.3+x, -.85, .15], captured_at=stamp, expires_at=stamp+.38)
        if window:
            row.update(dimensions_m=(.30, .80, .30), track_id=key, long_axis_rad=angle+math.pi/2)
        else:
            row.update(local_dimensions=(.30, .80, .30), geometry_verified=True, yaw_rad=angle)
        memory.observe(dict(geometry_source='window_two_faces' if window else 'current_lidar_cuboid_surfaces',
                            detections=[row]), stamp)
        box = memory.locations()[key].box
        obs = observation(round(stamp*10), position=(1., .3, .32))
        engine.observe(obs, stamp, [box])
        assert engine.current_proposals[key] is box
        return box

    anchor = feed(.1, 0., 0.)
    engine.layers.approach_reference = anchor
    engine.box_approach, engine.phase = plan, 'box_approach'
    engine.layers.decision = {'kind':'push'}
    for stamp, x, yaw in ((.2, .021, 5.), (.3, .03, 178.), (.4, -.03, -6.),
                          (.5, .16, 19.), (.6, -.008, 1.), (.7, 0., 179.)):
        feed(stamp, x, yaw)
        engine._approach_box_face(None)
        assert engine.box_approach is plan
    # A window and a lid fit of the same physical sweep count once.
    for window in (True, False, False, False):
        feed(.8, travel, rotation, window=window)
        engine._approach_box_face(None)
        assert engine.box_approach is plan
    feed(.9, travel, rotation)
    engine._approach_box_face(None)
    assert engine.box_approach is plan
    feed(1., travel, rotation)
    engine._approach_box_face(None)
    assert engine.box_approach is None and engine.phase == 'decide'
    assert sum(e['event']=='box_approach_geometry_changed' for e in engine.events) == 1
    engine.push_speed_sent(key)
    assert key not in engine.guidance_poses


@pytest.mark.parametrize('reason', ['box_face_turn_timeout', 'no_fresh_box_face_after_turn'])
def test_usable_pose_goes_straight_to_turn_and_blocked_stage_has_alternatives(reason):
    from deploy.app.config import ROOT, load
    from deploy.interaction.motion import SdkSidestep
    from deploy.tests.scene_fixtures import SURVEYED_ROOM, legacy_config
    cfg = legacy_config(SURVEYED_ROOM, interaction_path=ROOT/'configs/interaction.yaml')
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    engine.set_goal((4., 0., .32), 0.)
    box = BoxState('box-1', (1.34, -.86), (.30, .80, .30), local_dimensions=(.30, .80, .30),
                   orientation=(1., 0., 0., 0.), center_z=.15)
    plan = PushPlan(box.id, box.xy, (1.34, -1.16), (0., -1.), (1.44, .23), (), .30, 0.)
    engine.layers.decision = {'kind':'push'}
    engine.box_approach, engine.phase = plan, 'box_stage_brake'
    engine.full_motion_feedback = True
    engine.position = np.array([1.15, .32, .32])
    engine.heading = engine.tilt = 0.
    engine.linear = engine.angular = np.zeros(3)
    engine.layers.current_boxes = [box]
    engine.layers.detected_boxes[box.id] = engine.layers.approach_reference = box
    engine.planner.free[:] = engine.planner.box_free[:] = engine.planner.static_clear[:] = True
    engine.layers.observed[:] = True
    engine.planner.robot_heading = engine.heading
    engine.stage_sidestep = SdkSidestep(plan.approach_xy, .08, 0., engine.contact_profile)
    for i in range(1,12):
        engine.now = engine.planner.control_time = i/10
        engine.limiter.observe(np.zeros(3), engine.now)
        engine._approach_box_face(None)
        if engine.phase == 'box_turn':
            break
    assert engine.phase == 'box_turn' and engine.stage_sidestep is None
    handoff = next(e for e in engine.events if e['event']=='box_turn_from_nearby_stage')
    assert handoff['stage_error_m'] > .29
    started = engine.box_turn_started
    engine.phase = 'box_confirm'
    if reason == 'box_face_turn_timeout':
        # A settled scan wait must not consume the remaining turn budget.
        engine.box_aligned_at, engine.now = started + 30., started + 41.
        engine.box_heading_outside_since = engine.now - .5
        engine._approach_box_face(None)
        assert engine.phase == 'box_turn' and engine.now - engine.box_turn_started == pytest.approx(30.)
        engine.now = engine.box_turn_started + 40.
    else:
        engine.heading = -math.pi/2
        engine.box_aligned_at, engine.now = started, started + 20.
    engine._approach_box_face(None)
    assert engine.phase == 'box_stage_brake' and not engine.rejected_stages
    assert engine.stage_retry_reason == reason and not engine.stroke_dispatched
    for _ in range(10):
        engine.now += .1
        engine.limiter.observe(np.zeros(3), engine.now)
        engine._approach_box_face(None)
        if engine.phase == 'box_approach':
            break
    assert engine.phase == 'box_approach' and engine.box_approach.direction == plan.direction
    assert engine.box_approach.initial_xy == plan.initial_xy
    stage = np.asarray(engine.box_approach.approach_xy)
    assert all(np.linalg.norm(stage-xy) > .08 for xy in engine.rejected_stages)
    assert engine.box_approach.approach_path
    if reason == 'no_fresh_box_face_after_turn':
        engine.phase, engine.box_aligned_at = 'box_confirm', engine.now
        engine.now += 20.
        engine._approach_box_face(None)
        assert engine.phase == 'decide' and not engine.stroke_dispatched
        assert engine.rejected_push_faces[box.id] == [plan.direction]


def test_stopped_short_end_uses_measured_face_even_when_approach_grid_is_occupied():
    from deploy.interaction.motion import SdkNavigationMotion
    from deploy.interaction.skill_backend import create_push_skill
    from deploy.tests.test_sdk_contact_profile import fixture, permission

    cfg = fixed_box_config()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    base, ctx = fixture()
    skill = create_push_skill(permission(), base.plan, (0., 0.), (4., 0.), engine.contact_profile, upper_short_end=True)
    ctx.planner = engine.planner
    SdkNavigationMotion(engine.contact_profile).bind(ctx.planner)
    ctx.planner.free = np.ones_like(ctx.planner.free)
    ctx.box = replace(ctx.box, xy=(1.12, 0.), dimensions=(1.04, .54, .30),
                      local_dimensions=(.80, .30, .30), center_z=.15)
    ctx.boxes = [ctx.box]
    ctx.position = np.array([0., .05, .32])
    cell = ctx.planner.cell((.64, .05))
    ctx.planner.free[cell] = False
    ctx.boxes.append(BoxState('B2', (.64, .05), (.12, .12, .30)))
    ctx.planner.mixed_box_cells = {ctx.box.id: ~ctx.planner.free}
    assert skill._contact_ready(ctx)
    ctx.box_observation_id = None
    assert not skill._contact_ready(ctx)


def test_lid_sidestep_without_progress_holds_its_station_until_a_new_lid():
    from deploy.interaction.motion import SdkSidestep
    from deploy.tests.test_sdk_contact_profile import permission

    cfg = fixed_box_config()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    engine.set_goal((4., 0., .32), 0.)
    box = BoxState('box-1', (1.34, -.86), (.30, .80, .30), local_dimensions=(.30, .80, .30),
                   orientation=(1., 0., 0., 0.), center_z=.15)
    plan = PushPlan(box.id, box.xy, (1.34, -1.16), (0., -1.), (1.44, .23), (), .30, 0.)
    engine.task_start = (0., 0.)
    engine.layers.decision = {'kind': 'push'}
    engine.full_motion_feedback = True
    engine.position = np.array([1.17, .32, .32])
    engine.heading = engine.planner.robot_heading = -math.pi/2
    engine.orientation = (math.sqrt(.5), 0., 0., -math.sqrt(.5))
    engine.tilt = 0.
    engine.linear = engine.angular = np.zeros(3)
    engine.layers.current_boxes = [box]
    engine.layers.detected_boxes[box.id] = box
    engine.planner.free[:] = engine.planner.box_free[:] = engine.planner.static_clear[:] = True
    engine.layers.observed[:] = True
    engine._start_push_skill(plan, permission(object_id=box.id), None)
    skill = engine.skill
    skill.state = 'align_lateral'
    skill.backend.centering = SdkSidestep(plan.approach_xy, .03, 0., engine.contact_profile)
    skill.backend.centering.progress_at = 0.
    engine.now = engine.contact_profile.stall_seconds + .1
    engine._skill_step(None)
    assert engine.phase == 'skill' and engine.skill is skill and skill.state == 'recheck_lid'
    assert not engine.rejected_stages and engine.box_approach is None
    for _ in range(12):
        engine.now += .1
        engine.limiter.observe(np.zeros(3), engine.now)
        np.testing.assert_array_equal(engine._skill_step(None), np.zeros(3))
    assert skill.precontact_wait == 'waiting_for_stopped_lid' and skill.plan is plan
    assert engine.result is None and engine.interaction_command is None and not engine.stroke_dispatched
    assert all(e.get('event') != 'box_stage_reposition' for e in engine.events)


@pytest.mark.parametrize('case, expected_steps', [
    ('clear', 2), ('partial_first_step', 2), ('stall', 1), ('box_refit', 1), ('already_aligned', 0),
])
def test_mapped_landing_rechecks_after_each_correction(case, expected_steps, monkeypatch):
    from types import SimpleNamespace
    from deploy.app.config import load
    from deploy.tests.test_sdk_contact_profile import permission

    cfg = load()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    engine.set_goal((4., 0., .32), 0.)
    engine._include_map_bounds((-2., -2.), (4., 2.))
    engine.layers.observed[:] = engine.layers.global_observed[:] = True
    engine.layers._bind_local()
    dims = (.80, .30, .30)
    box = BoxState('box-1', (1.10, 0.), dims, local_dimensions=dims,
                   orientation=(1., 0., 0., 0.), center_z=.15)
    plan = PushPlan(box.id, box.xy, (1.4, 0.), (1., 0.), (0., 0.), (), .30, 0.)
    engine.task_start = (0., 0.)
    engine.layers.decision = {'kind': 'push'}
    engine.layers.current_boxes = [box]
    engine.layers.detected_boxes[box.id] = box
    engine.full_motion_feedback = True
    engine.heading = math.radians(-6.)
    engine.orientation = (math.cos(engine.heading/2), 0., 0., math.sin(engine.heading/2))
    # The field run reduced its stopped error from 12.2 cm to 9.4 cm on
    # the first correction. Recreate that partial first step.
    initial_offset = {'partial_first_step': .1224, 'box_refit': .0833, 'already_aligned': .04}.get(case, .103)
    engine.position = np.array([0., initial_offset - .70*math.tan(engine.heading), .32])
    engine.linear = engine.angular = np.zeros(3)
    engine.tilt = 0.
    location = SimpleNamespace(box=box, captured_at=0.)
    monkeypatch.setattr(engine, '_stationary_box', lambda key: location)
    engine.phase = 'box_confirm'
    engine._start_push_skill(plan, permission(object_id=box.id), None, box=box)
    skill = engine.skill
    skill.state = 'align_lateral' if case == 'already_aligned' else 'recheck_lid'
    skill.started = skill.state_since = 0.
    skill.initial_box = np.array(box.xy)
    first_stop_y = engine.position[1] - .0286
    check = engine.planner.motion_backend.checked_contact_command

    def check_side_motion(request, *args, **kwargs):
        if (case == 'partial_first_step' and skill.landing_corrections == 1
                and engine.position[1] <= first_stop_y + 1e-9 and np.any(np.asarray(request)[:2])):
            return np.zeros(3), False
        return check(request, *args, **kwargs)

    monkeypatch.setattr(engine.planner.motion_backend, 'checked_contact_command', check_side_motion)
    peak = 0.
    for i in range(1, 150):
        engine.now = i * .10
        velocity = engine._skill_step(None)
        if engine.phase != 'skill':
            break
        if case == 'box_refit' and skill.landing_corrections == 1:
            # A new fit would move the projected face far enough to reject the correction.
            refit = replace(box, xy=(1.10, -.055))
            location = SimpleNamespace(box=refit, captured_at=engine.now)
            engine.layers.current_boxes = [refit]
        if case == 'already_aligned':
            # No newer scan or map arrives while the robot finishes braking.
            location = None
        assert engine.skill is skill and not engine.rejected_stages
        peak = max(peak, -velocity[1])
        # A command below the gait deadband can lean the robot without stepping.
        deadband = .15 if case == 'partial_first_step' and skill.landing_corrections == 1 else .25
        step_speed = max(0., -velocity[1]-deadband) if case != 'stall' else 0.
        if case == 'partial_first_step' and skill.landing_corrections == 1:
            step_speed = min(step_speed, max(0., (engine.position[1] - first_stop_y) / .10))
        engine.position[1] -= step_speed * .10
        engine.linear = np.array([0., -step_speed, 0.])
        engine.limiter.observe([*engine.linear[:2], 0.], engine.now)
    attempts = [e for e in engine.events if e.get('reason') == 'correct_stopped_landing']
    assert [e['correction'] for e in attempts] == list(range(1, expected_steps+1))
    outside = [e for e in engine.events if e.get('event') == 'box_landing_outside_face']
    if expected_steps:
        assert peak >= .29
        assert outside[0]['will_recenter'] and outside[0]['landing_offset_m'] == pytest.approx(initial_offset)
    else:
        assert not outside and peak == 0.
    if case == 'partial_first_step':
        assert outside[1]['will_recenter'] and outside[1]['landing_offset_m'] == pytest.approx(.0938)
        assert outside[1]['settled_lateral_travel_m'] == pytest.approx(.0286)
    if case != 'stall':
        assert engine.phase == 'timed_push' and velocity[0] > 0.
        accepted = next(e for e in engine.events if e.get('to') == 'engage')
        assert abs(accepted['landing_offset_m']) <= skill.config.preparation_face_offset_max
        assert accepted['box_observed_at'] == 0. and skill.timed_push.box is box
    else:
        assert engine.phase == 'box_stage_brake' and not engine.execution.active
        assert engine.stage_retry_reason == 'confirmed_landing_outside_face'
        assert not outside[-1]['will_recenter']


@pytest.mark.parametrize('landing,z,blocked,heading_deg,ready', [
    (.0965, .3696, None, -6., False), (-.08, .3455, None, -6., True), (.08, .3455, None, -6., True),
    (.081, .3455, None, -6., False), (-.15, .3455, None, -6., False), (0., .3455, None, 8., False),
    (.04, .40, None, -6., False), (.07, .3455, 'scan', -6., True), (.07, .3455, 'map', -6., True),
])
def test_blocked_sidestep_hands_a_confirmed_short_face_to_the_timed_controller(landing, z, blocked, heading_deg, ready, monkeypatch):
    from deploy.interaction.motion import SdkNavigationMotion
    from deploy.interaction.profile import ContactProfile
    from deploy.interaction.skill_backend import create_push_skill
    from deploy.tests.test_sdk_contact_profile import fixture, permission

    cfg = fixed_box_config()
    profile = ContactProfile.from_dict(cfg['interaction']['contact_profile'])
    original, ctx = fixture()
    skill = create_push_skill(permission(), original.plan, (0., 0.), (1., 0.), profile, upper_short_end=True)
    skill.state = 'align_lateral'
    skill.started = skill.state_since = 0.
    ctx.box = replace(ctx.box, xy=(1.10, 0.), dimensions=(.86, .36, .36), local_dimensions=(.80, .30, .30), center_z=.15)
    ctx.boxes = [ctx.box]
    skill.initial_box = np.array(ctx.box.xy)
    # Place the projected landing at the requested offset despite residual yaw.
    ctx.heading = math.radians(heading_deg)
    ctx.orientation = (math.cos(ctx.heading/2), 0., 0., math.sin(ctx.heading/2))
    ctx.position = np.array([0., landing - .70*math.tan(ctx.heading), z])
    SdkNavigationMotion(profile).bind(ctx.planner)
    actual_sweep = skill.backend.motion_clear
    monkeypatch.setattr(skill.backend, 'motion_clear',
                        lambda skill, ctx, v, *, contact: contact and actual_sweep(skill, ctx, v, contact=True))
    ctx.limiter.accept([0., .12, 0.], .1)
    result = skill.backend.after_step(skill, ctx, skill._output([0., .12, 0.]))
    assert result.state == 'recheck_lid' and not any(result.velocity)
    assert result.events[-1]['reason'] == 'sdk_body_or_box_sweep_blocked'
    ctx.contact_motion_check = lambda velocity, ctx: blocked != 'scan'
    if blocked == 'map':
        ctx.planner.free[ctx.planner.cell((.52, 0.))] = False
    ctx.body_velocity[1] = .14
    for i in range(3, 18):
        ctx.now = ctx.box_observed_at = ctx.map_observed_at = i/10
        ctx.box_observation_id = f'scan:{i}'
        ctx.box_top_observed = i < 7
        if i >= 7:
            ctx.body_velocity[:] = 0.
            ctx.limiter.accept(np.zeros(3), ctx.now)
        assert not any(skill.step(ctx).velocity)
        assert skill.contact_started is None
    stopped = skill.recheck_stopped_at
    assert stopped >= 1.0 and skill.precontact_wait == 'waiting_for_stopped_lid'
    ctx.box_top_observed = True
    ctx.box_observed_at = stopped
    assert not any(skill.step(ctx).velocity) and skill.contact_started is None
    ctx.box_observed_at, ctx.map_observed_at = ctx.now, stopped
    assert not any(skill.step(ctx).velocity) and skill.precontact_wait == 'waiting_for_push_map'
    ctx.now = ctx.map_observed_at = ctx.box_observed_at = 1.8
    ctx.box_observation_id = 'scan:18'
    result = skill.step(ctx)
    if not ready:
        expected = 'refine_heading' if abs(ctx.heading) > skill.config.yaw_tolerance else 'recheck_lid'
        assert not any(result.velocity) and result.state == expected and skill.contact_started is None
        return
    # The engine owns the timed command and hands it to the writer on this same tick.
    assert result.state == 'engage' and result.events[-1]['scan_at'] > stopped
    assert result.events[-1]['landing_offset_m'] == pytest.approx(landing)
    assert skill.contact_started == ctx.now


def test_sweep_limited_lateral_ramp_and_reentry_after_heading_refinement():
    from deploy.interaction.motion import SdkNavigationMotion
    from deploy.interaction.profile import ContactProfile
    from deploy.interaction.skill_backend import create_push_skill
    from deploy.tests.test_sdk_contact_profile import fixture, permission

    cfg = fixed_box_config()
    profile = ContactProfile.from_dict(cfg['interaction']['contact_profile'])
    base, ctx = fixture()
    SdkNavigationMotion(profile).bind(ctx.planner)
    ctx.position[0] = -.5
    skill = create_push_skill(permission(), base.plan, (0., 0.), (1., 0.), profile, upper_short_end=True)
    skill.state = 'align_lateral'
    skill.backend.centering_detail = dict(limited_by_sweep=True, braking=False, measured_closing_mps=0.)
    # A safe first increment is below the nominal walking speed.
    command = skill.backend.after_step(skill, ctx, skill._output((-.00046, .04811, 0.)))
    assert command.state == 'align_lateral' and command.velocity[1] > 0.
    command = skill.backend.after_step(skill, ctx, skill._output((0., 0., 0.)))
    assert command.state == 'recheck_lid' and not any(command.velocity)
    assert command.events[-1]['reason'] == 'sdk_body_or_box_sweep_blocked'
    assert command.events[-1]['sidestep']['limited_by_sweep']
    # The heading controller's transition tick requests zero. It has not run
    # the side sweep yet and cannot reject the next lateral attempt.
    skill.state = 'refine_heading'
    assert skill.backend.before_step(skill, ctx) is None
    skill.state = 'align_lateral'
    command = skill.backend.after_step(skill, ctx, skill._output((0., 0., 0.)))
    assert command.state == 'align_lateral'
