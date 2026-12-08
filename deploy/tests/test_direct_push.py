"""Align-then-push ("对齐即直推"): config, controllers, geometry and the engine hand-off."""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from deploy.app.config import load
from deploy.app.navigation import NavigationEngine
from deploy.interaction.config import DIRECT_PUSH_DEFAULTS, direct_push_settings
from deploy.interaction.direct_push import DIRECT_SIDESTEP_SECONDS, DirectSidestep, DirectTurn, nose_landing
from deploy.interaction.execution import FIELD_SIDESTEP_SECONDS
from deploy.interaction.exploration import PushContinuation
from deploy.interaction.first_push import RegisteredFacePlanner, timed_stroke_distance
from deploy.interaction.profile import ContactProfile
from deploy.robot.pivot import measured_pivot_clear
from deploy.robot.safety import CommandGuard
from deploy.tests.test_interaction_execution import profile
from deploy.tests.test_online_navigation import observation
from grutopia_extension.interactive_navigation.box_push_navigation import BoxState

SETTINGS = {**DIRECT_PUSH_DEFAULTS, 'enabled': True}


def field_profile():
    """The measured Go2 contact profile from configs/go2_first_push.yaml."""
    return ContactProfile.from_dict(load()['interaction']['contact_profile'])


def box(xy=(1.2, 0.), yaw=0., dims=(.80, .30, .30)):
    return BoxState('box-1', xy, dims, local_dimensions=dims,
                    orientation=(math.cos(yaw/2), 0., 0., math.sin(yaw/2)), center_z=dims[2]/2)


# -- configuration -----------------------------------------------------------------

def test_release_config_enables_direct_push_with_a_stronger_timed_push():
    cfg = load()
    assert cfg['interaction']['direct_push']['enabled']
    assert cfg['interaction']['direct_push']['ignore_collision']
    assert cfg['interaction']['timed_push_speed_mps'] >= .5
    assert cfg['runtime']['control']['timed_push_speeds']['box-1'] == cfg['interaction']['timed_push_speed_mps']


@pytest.mark.parametrize('payload', [None, {'enabled': False}])
def test_absent_or_disabled_direct_push_keeps_the_legacy_pipeline(payload):
    assert direct_push_settings(payload, 'auto') is None


@pytest.mark.parametrize('payload,face,match', [
    ({'enabled': True, 'typo': 1}, 'auto', 'Unknown'),
    ({'enabled': True}, None, 'first_push_face'),
    ({'enabled': True, 'distance_mode': 'height'}, 'auto', 'distance_mode'),
    ({'enabled': True, 'extra_push_m': -.05}, 'auto', 'extra_push_m'),
    ({'enabled': True, 'push_distance_m': 5.}, 'auto', 'push_distance_m'),
    ({'enabled': True, 'min_push_distance_m': 1., 'push_distance_m': .5}, 'auto', 'exceeds'),
    ({'enabled': True, 'yaw_tolerance_deg': 15., 'settled_yaw_tolerance_deg': 10.}, 'auto', 'contain'),
    ({'enabled': 'yes'}, 'auto', 'boolean'),
])
def test_direct_push_settings_are_validated(payload, face, match):
    with pytest.raises(ValueError, match=match):
        direct_push_settings(payload, face)


def test_engine_reads_direct_push_only_in_timed_face_mode():
    cfg = load()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    assert engine.direct_push['enabled'] and engine.planner.direct_push is engine.direct_push
    legacy = dict(cfg['interaction'], direct_push=None)
    assert NavigationEngine(cfg['navigation'], legacy).direct_push is None


# -- geometry ----------------------------------------------------------------------

@pytest.mark.parametrize('offset', [0., .07, -.12])
def test_nose_landing_measures_gap_and_signed_offset_on_the_selected_face(offset):
    target = box()
    nose = .34
    position = np.array([1.2 - .40 - .50 - nose, offset, .3])
    gap, landing, half_width, across = nose_landing(target, (1., 0.), position, 0., nose)
    assert gap == pytest.approx(.50)
    assert half_width == pytest.approx(.15)  # the 0.30 m end face
    # Moving the robot by -landing along `across` centres the nose on the face.
    shifted = position[:2] - landing * across
    _, centred, _, _ = nose_landing(target, (1., 0.), np.r_[shifted, .3], 0., nose)
    assert landing == pytest.approx(offset)
    assert centred == pytest.approx(0., abs=1e-9)


def test_nose_landing_reports_no_gap_when_facing_away():
    gap, landing, *_ = nose_landing(box(), (1., 0.), np.array([0., 0., .3]), math.pi, .34)
    assert gap == math.inf and landing == math.inf


# -- controllers -------------------------------------------------------------------

def simulate_turn(start, goal, settings=SETTINGS, lag=.25, steps=400, p=None):
    """First-order Go2 yaw response with a writer ramp; returns the final status and heading."""
    p = p or field_profile()
    turn = DirectTurn(goal, settings, p, 0.)
    heading, rate, dt = start, 0., .1
    for i in range(steps):
        now = i * dt
        command, status, _ = turn.update(heading, rate, np.zeros(3), np.zeros(3), np.array([0., 0., rate]), 0., now)
        if status is not None:
            return status, heading, now
        rate += (command[2] - rate) * min(1., dt / lag)
        if abs(rate) < .02 and not command[2]:
            rate = 0.
        heading += rate * dt
    return None, heading, now


@pytest.mark.parametrize('start,slow_profile', [
    (-1.4, False), (.2, False), (-.3, True), (2.8, True),
])
def test_direct_turn_settles_inside_the_accepted_band(start, slow_profile):
    status, heading, _ = simulate_turn(start, 0., p=profile() if slow_profile else None)
    assert status == 'done'
    assert abs(heading) <= math.radians(SETTINGS['settled_yaw_tolerance_deg'])


@pytest.mark.parametrize('error', [-.4, -.18, .2, 1.5])
def test_direct_turn_requests_at_least_the_gait_effective_rate(error):
    p = field_profile()
    turn = DirectTurn(0., SETTINGS, p, 0.)
    command, status, _ = turn.update(error, 0., np.zeros(3), np.zeros(3), np.zeros(3), 0., 0.)
    assert status is None and command[:2].tolist() == [0., 0.]
    assert SETTINGS['min_yaw_rps'] - 1e-9 <= abs(command[2]) <= p.max_yaw_rps + 1e-9
    assert np.sign(command[2]) == -np.sign(error)
    # A profile slower than the floor is never exceeded.
    slow = DirectTurn(0., SETTINGS, profile(), 0.)
    assert abs(slow.update(error, 0., np.zeros(3), np.zeros(3), np.zeros(3), 0., 0.)[0][2]) <= profile().max_yaw_rps


def test_direct_turn_times_out_only_when_far_from_the_face():
    turn = DirectTurn(0., SETTINGS, field_profile(), 0.)
    late = SETTINGS['turn_timeout_s'] + .1
    assert turn.update(math.radians(15.), 0., np.zeros(3), np.zeros(3), np.zeros(3), 0., late)[1] == 'done'
    assert turn.update(math.radians(60.), 0., np.zeros(3), np.zeros(3), np.zeros(3), 0., late)[1] == 'timeout'


@pytest.mark.parametrize('shift', [.12, -.20, .35])
def test_direct_sidestep_is_a_pure_fixed_speed_stride_until_the_distance_is_covered(shift):
    p = field_profile()
    across = np.array([0., 1.])
    step = DirectSidestep(shift, across, np.zeros(3), 0., SETTINGS, p, 0.)
    position, velocity, dt, done = np.zeros(3), np.zeros(3), .05, False
    for i in range(400):
        command, done, _ = step.update(position, 0., velocity, np.zeros(3), 0., i * dt)
        if done:
            break
        if np.any(command):
            # Never a slowed, sway-only request: always the configured stride.
            assert command[0] == 0. and command[2] == 0.
            assert abs(command[1]) == pytest.approx(SETTINGS['lateral_speed_mps'])
        velocity += (command - velocity) * min(1., dt / .15)  # gait lag and coast
        if not np.any(command) and np.linalg.norm(velocity) < .01:
            velocity[:] = 0.
        position[:2] += velocity[:2] * dt
    assert done
    assert np.sign(position[1]) == np.sign(shift)
    assert position[1] == pytest.approx(shift, abs=.07)


# -- planner -----------------------------------------------------------------------

def test_direct_strokes_plan_only_the_box_travel_longest_first():
    p = profile()
    planner = RegisteredFacePlanner(np.ones((40, 40), bool), [[-1, 1], [-1, 1]], resolution=.1)
    legacy, braking = planner.stroke_requests(.6, p, .47)
    assert legacy[0] == pytest.approx(timed_stroke_distance(.40*4/3, .6)) and braking > .5
    planner.direct_push = SETTINGS
    strokes, reserve = planner.stroke_requests(.6, p, .47)
    assert strokes[0] == SETTINGS['push_distance_m'] and strokes == sorted(strokes, reverse=True)
    assert min(strokes) >= SETTINGS['min_push_distance_m'] - 1e-9
    assert reserve == p.stop_margin_m


@pytest.mark.parametrize('face, preferred, expected', [
    (0, .42, .42), (1, .42, .42), (2, .52, .52), (3, .52, .52), (2, .52, .47),
])
def test_field_route_moves_one_registered_depth_plus_margin_when_possible(face, preferred, expected):
    cfg = load()['interaction']
    planner = RegisteredFacePlanner(np.ones((80, 80), bool), [[-4, 4], [-4, 4]], resolution=.1)
    planner.direct_push = cfg['direct_push']
    # A rotated fit with an inflated footprint still has the registered physical depth.
    target = replace(box((0., 0.), yaw=.4, dims=(.37, .47, .45)), dimensions=(.63, .68, .45))
    directions = planner.push_directions(planner.oriented_box(target))
    direction = directions[face]
    considered = []

    def after_push(box, destination, normal, extent, profile):
        stroke = np.linalg.norm(destination - box.xy)
        considered.append(stroke)
        if stroke <= expected + 1e-9:
            return PushContinuation(1., 1.)

    plan = planner.first_contact_plan(-1.8 * direction, [target], {target.id}, planner.free, field_profile(),
                                      exploration=SimpleNamespace(goal_observed=True, after_push=after_push),
                                      auto_push_speed=cfg['timed_push_speed_mps'],
                                      rejected_faces={target.id: [d for i, d in enumerate(directions) if i != face]})
    assert plan.push_distance == pytest.approx(expected)
    assert considered == pytest.approx([preferred] if preferred == expected else [preferred, expected])
    np.testing.assert_allclose(plan.destination_xy, np.asarray(target.xy) + direction * expected)


# -- SDK writer --------------------------------------------------------------------

def guard():
    cfg = load()
    control = dict(cfg['runtime']['control'])
    g = CommandGuard(control)
    g.arm(10.)
    return g


def test_direct_sidestep_lease_survives_one_late_control_cycle():
    g = guard()
    assert g.submit((0., .30, 0.), 10., 10.35, 10., field_sidestep=True, sidestep_lease_s=DIRECT_SIDESTEP_SECONDS)
    assert g.sidestep_until == pytest.approx(10. + DIRECT_SIDESTEP_SECONDS)
    # 0.18 s later the legacy 0.16 s lease would already have zeroed the stride.
    np.testing.assert_allclose(g.tick(10.18), [0., .30, 0.])
    assert g.submit((0., .30, 0.), 10.2, 10.55, 10.2, field_sidestep=True)
    assert g.sidestep_until == pytest.approx(10.2 + FIELD_SIDESTEP_SECONDS)


@pytest.mark.parametrize('lease', [0., -1., float('nan'), True])
def test_invalid_sidestep_lease_latches_the_writer_off(lease):
    g = guard()
    assert not g.submit((0., .30, 0.), 10., 10.35, 10., field_sidestep=True, sidestep_lease_s=lease)
    assert g.reason == 'invalid_field_sidestep' and not g.armed


# -- perception --------------------------------------------------------------------

def test_late_window_scan_is_skipped_without_clearing_the_stationary_window():
    from deploy.perception.registered_boxes import StaleScan
    from deploy.perception.window_stream import WindowScanBuffer

    class Reader:
        def capture(self, snapshot, now, epoch):
            raise StaleScan('LiDAR capture is stale')

    buffer = WindowScanBuffer({'max_age_s': .35, 'stationary_window_s': 2.})
    buffer.frames.append(('kept', 0.))
    epoch = buffer.epoch
    buffer.reader = Reader()
    snapshot = SimpleNamespace(observation={'orientation': np.array([1., 0., 0., 0.])})
    assert buffer.append(snapshot, 5.) is None
    assert buffer.epoch == epoch and list(buffer.frames) == [('kept', 0.)]
    assert buffer.max_gap >= .6


# -- engine: turn -> align -> timed push --------------------------------------------

def engine_at_face(offset=0., heading=0., gap=.45):
    cfg = load()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    engine._include_map_bounds((-2., -2.), (4., 2.))
    target = box(xy=(gap + engine.contact_profile.nose_offset_m + .40, 0.))
    plan = SimpleNamespace(box_id='box-1', direction=(1., 0.), push_distance=.80, approach_xy=(0., 0.),
                           initial_xy=target.xy)
    engine.layers.detected_boxes = {'box-1': target}
    engine.box_approach = plan
    engine.status, engine.goal, engine.task_start = 'running', (4., 0., .3), (0., 0.)
    engine.layers.decision = {}
    engine.now = 10.
    engine.position = np.array([0., offset, .3])
    engine.heading = heading
    engine.orientation = np.array([math.cos(heading/2), 0., 0., math.sin(heading/2)])
    engine.tilt = 0.
    engine.linear = engine.angular = np.zeros(3)
    engine.full_motion_feedback = True
    engine.observation = {'sensors': {}}
    engine.phase, engine.box_turn_started = 'box_turn', 10.
    return engine, plan


def test_turn_then_push_without_any_face_review():
    engine, plan = engine_at_face(heading=math.radians(4.))
    # Settled inside the band: the turn finishes on the measured stop.
    for i in range(20):
        engine.now = 10. + .1 * i
        np.testing.assert_array_equal(engine._approach_box_face(None), np.zeros(3))
        if engine.phase != 'box_turn':
            break
    assert engine.phase == 'direct_align'
    engine.now += .1
    velocity = engine._approach_box_face(None)
    assert engine.phase == 'timed_push'
    push = engine.skill.timed_push
    speed = engine.interaction['timed_push_speed_mps']
    np.testing.assert_allclose(velocity, [speed, 0., 0.])
    assert push.distance == pytest.approx(plan.push_distance)
    assert push.approach_timeout == pytest.approx(push.gap / SETTINGS['approach_budget_mps'])
    events = [event['event'] for event in engine.events]
    assert 'direct_push_start' in events and 'push_face_rejected' not in events


@pytest.mark.parametrize('distance', [.42, .52])
def test_field_stroke_ends_on_time_regardless_of_measured_travel(distance):
    engine, plan = engine_at_face()
    plan.push_distance = distance
    engine.phase = 'direct_align'
    engine._approach_box_face(None)
    push = engine.skill.timed_push
    engine.push_speed_sent(plan.box_id, interaction_id=engine.interaction_command['id'], worker_at=engine.now)
    engine.now += push.approach_seconds
    engine.position[:2] = push.origin + push.forward * (push.gap + .001)
    engine._timed_push_step()
    assert push.face_reached_at == engine.now
    cutoff = push.face_reached_at + distance / push.speed
    assert engine.interaction_command['forward_duration_s'] == pytest.approx(cutoff - push.sdk_started_at)
    engine.now = cutoff - .01
    engine.position[:2] += push.forward * (distance + .10)
    np.testing.assert_allclose(engine._timed_push_step(), [push.speed, 0., 0.])
    engine.now = cutoff + .01
    np.testing.assert_allclose(engine._timed_push_step(), 0.)
    assert engine.phase == 'push_settle'


def test_off_centre_nose_takes_one_fixed_speed_sidestep_then_pushes():
    engine, plan = engine_at_face(offset=.13)  # 0.30 m face: nose must land within 0.12 m
    engine.phase = 'direct_align'
    command = engine._approach_box_face(None)
    assert engine.direct_sidestep is not None and engine.field_sidestep
    assert command[0] == 0. and command[2] == 0. and abs(command[1]) == pytest.approx(SETTINGS['lateral_speed_mps'])
    # Pretend the stride centred the robot and it stopped.
    engine.direct_sidestep = None
    engine.position = np.array([0., .0, .3])
    engine._approach_box_face(None)
    assert engine.phase == 'timed_push'
    assert engine.direct_corrections == 1


def test_push_never_rejects_the_face_when_corrections_run_out():
    engine, plan = engine_at_face(offset=.14)
    engine.phase = 'direct_align'
    engine.direct_corrections = SETTINGS['max_lateral_corrections']
    engine._approach_box_face(None)
    assert engine.phase == 'timed_push'
    assert any(event['event'] == 'direct_push_off_centre' for event in engine.events)


def test_direct_timed_push_keeps_pushing_after_the_approach_budget():
    engine, plan = engine_at_face(heading=0.)
    engine.phase = 'direct_align'
    engine._approach_box_face(None)
    push = engine.skill.timed_push
    engine.push_speed_sent('box-1', interaction_id=engine.interaction_command['id'], worker_at=engine.now)
    initial = push.duration
    engine.now = push.sdk_started_at + push.approach_timeout + .05
    engine.position = np.array([.05, 0., .3])  # pressing on the box: little odometry travel
    command = engine._timed_push_step()
    np.testing.assert_allclose(command, [push.speed, 0., 0.])
    assert engine.status == 'running' and engine.phase == 'timed_push'
    assert push.face_reached_at == pytest.approx(push.sdk_started_at + push.approach_timeout)
    assert engine.interaction_command['forward_duration_s'] <= initial + 1e-9


def released_field_push(travel):
    engine, plan = engine_at_face(gap=0.)
    engine.observe(observation(points=[(1.5, -1., .01)], position=engine.position), engine.now,
                   [engine.layers.detected_boxes[plan.box_id]])
    engine.phase = 'direct_align'
    engine._approach_box_face(None)
    push = engine.skill.timed_push
    engine.push_speed_sent(plan.box_id, interaction_id=engine.interaction_command['id'], worker_at=engine.now)
    engine.position[0] += travel
    for _ in range(40):
        engine.now += .1
        engine._timed_push_step()
        if engine.execution.awaiting_stop:
            break
    assert engine.execution.awaiting_stop
    engine.interaction_stopped(engine.now)
    assert engine.phase == 'post_push_reobserve'
    return engine


def survey_exit_floor(engine, *, front_wall=False, rear=None):
    layers = engine.layers
    layers.observed[:] = True
    layers.evidence.log_odds[:] = -4.
    if front_wall:
        # A mapped wall across the nose leaves the surveyed floor behind free.
        column = engine.planner.cell((engine.position[0]+.45, 0.))[1]
        layers.evidence.static_occupied[:, column] = True
    if rear is not None:
        column = engine.planner.cell((engine.position[0]-.45, 0.))[1]
        if rear == 'unknown':
            layers.observed[:, :column+1] = False
        else:
            layers.evidence.static_occupied[:, column] = True
    layers._latest_static = layers.evidence.occupied_mask()
    layers.refresh_global()
    layers._bind_local()


def forward_scan_tick(engine, step, xy, velocity, *, heading=0., stamp=None):
    now = engine.now + .1
    point = xy + .25 * np.array([math.cos(heading), math.sin(heading)])
    packet = observation(step, (*xy, .3), velocity, points=[(*point, .01)])
    packet['orientation'] = np.array([math.cos(heading/2), 0., 0., math.sin(heading/2)])
    packet['sensors']['lidar']['position'] = np.array([*xy, .4])
    packet['lidar_captured_at'] = now if stamp is None else stamp
    return engine.update(packet, now)


def test_released_push_on_clear_floor_resumes_with_first_post_stop_scan(monkeypatch):
    engine = released_field_push(.32)
    survey_exit_floor(engine)
    monkeypatch.setattr(engine, '_decide', lambda recognition: np.zeros(3))
    xy, stopped = engine.position[:2].copy(), np.zeros(3)
    forward_scan_tick(engine, 1, xy, stopped, stamp=engine.layers.map_invalidated_at)
    assert engine.phase == 'post_push_reobserve'
    forward_scan_tick(engine, 2, xy, stopped)
    assert engine.phase == 'decide'


def test_released_push_leaves_front_wall_buffer_and_turns_without_rear_returns():
    engine = released_field_push(.32)
    survey_exit_floor(engine, front_wall=True)
    xy = engine.position[:2].copy()
    engine.goal = (xy[0]-.8, .8, .3)
    velocity = np.zeros(3)
    heading = 0.
    turn_started = False
    for step in range(1, 120):
        velocity = forward_scan_tick(engine, step, xy, velocity, heading=heading)
        if engine.result:
            break
        assert engine.phase in ('decide', 'navigate')
        if not turn_started and abs(velocity[2]) > .05:
            assert xy[0] < .32-.05
            turn_started = True
        c, s = math.cos(heading), math.sin(heading)
        xy += .1 * (np.array([[c, -s], [s, c]]) @ velocity[:2])
        heading += .1 * velocity[2]
    assert any(event['event'] == 'post_push_buffer_recovery' for event in engine.events)
    assert turn_started
    assert engine.result and engine.result['reason'] == 'goal_reached_and_stopped'


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('interrupted', [True, False], ids=['interrupted-yaw', 'continuous-yaw-no-response'])
def test_post_push_turn_recovers_when_yaw_commands_do_not_move_the_body(side, interrupted):
    engine = released_field_push(.32)
    survey_exit_floor(engine, front_wall=True)
    xy = np.array([.10, 0.])  # Already partly withdrawn from the front wall.
    engine.goal = (.10, side * 1.1, .3)
    heading, command = 0., np.zeros(3)
    assert measured_pivot_clear(engine.planner, [], xy, heading, side * math.pi/2)
    assert not measured_pivot_clear(engine.planner, [], xy, heading, side * math.pi/2, .05)
    withdrew = turned = advanced = None
    for step in range(1, 130):
        velocity = command.copy()
        if xy[0] > .06 and abs(xy[1]) < .1:
            if interrupted:
                velocity[1] += (.16, 0., -.16, 0.)[step % 4]
            if not interrupted or abs(velocity[2]) < .65:
                velocity[2] = 0.
        c, s = math.cos(heading), math.sin(heading)
        xy += .1 * (np.array([[c, -s], [s, c]]) @ velocity[:2])
        heading += .1 * velocity[2]
        if withdrew is None and .10 - xy[0] >= .05 - 1e-8:
            withdrew = step
        if turned is None and side * heading >= math.radians(5):
            turned = step
        if advanced is None and side * xy[1] >= .15:
            advanced = step
        command = forward_scan_tick(engine, step, xy, velocity, heading=heading)
        if engine.result:
            break
    # Start the clock at the partially withdrawn pose, including pauses and
    # replans until the body moves away and resumes progress along the route.
    assert withdrew is not None and withdrew <= (22 if interrupted else 38)
    assert turned is not None and advanced is not None and withdrew < turned < advanced <= 70
    reason = 'measured_pivot_stalled' if interrupted else 'measured_pivot_no_response'
    assert any(event.get('turn_failure') == reason for event in engine.events)
    assert side * heading > .8
    assert engine.result and engine.result['reason'] == 'goal_reached_and_stopped'


def test_post_push_pivot_keeps_turning_when_measured_heading_advances():
    engine = released_field_push(.32)
    stage = engine.limiter.staging = object()
    engine.angular[2] = .12
    for tick in range(25):
        engine.now += .1
        engine.heading += .012
        allowed = tick % 2 == 0
        detail = dict(measured_pose_pivot=True, staging_phase='staging_turn', body_motion_safe=allowed,
                      applied_command=[0., 0., .9 if allowed else 0.], target_heading_rad=math.pi/2)
        engine._check_pivot_progress(detail)
        assert engine.limiter.staging is stage and not detail.get('needs_replan')


def test_delayed_yaw_on_clear_floor_does_not_trigger_post_push_withdrawal():
    engine = released_field_push(.32)
    survey_exit_floor(engine)
    xy = engine.position[:2].copy()
    engine.goal = (xy[0], xy[1] + 1.1, .3)
    peak_yaw = 0.
    for step in range(1, 41):
        command = forward_scan_tick(engine, step, xy, np.zeros(3))
        peak_yaw = max(peak_yaw, abs(command[2]))
        assert not np.any(command[:2])
    assert peak_yaw > .35
    assert not any(event['event'] == 'post_push_buffer_recovery' for event in engine.events)


@pytest.mark.parametrize('rear', ['unknown', 'occupied'])
def test_released_push_respects_mapped_rear_obstacle_or_unknown_floor(rear):
    engine = released_field_push(.32)
    survey_exit_floor(engine, front_wall=True, rear=rear)
    xy, velocity = engine.position[:2].copy(), np.zeros(3)
    for step in range(1, 12):
        velocity = forward_scan_tick(engine, step, xy, velocity)
        assert velocity[0] >= -1e-6
        xy += .1 * velocity[:2]


@pytest.mark.parametrize('rear_observed', [True, False])
def test_post_push_pivot_failure_keeps_frontier_only_when_a_local_exit_fits(rear_observed):
    engine = released_field_push(.32)
    survey_exit_floor(engine, front_wall=True)
    engine.now += .1
    engine.position = np.array([.10, 0., .3])
    engine.goal = (.10, 1.1, .3)
    frontier = engine.endpoint = (.10, .9)
    engine.goal_kind, engine.phase = 'frontier', 'navigate'
    if not rear_observed:
        col = engine.planner.cell((-.5, 0.))[1]
        engine.layers.observed[:, :col+1] = False
        engine.layers.refresh_global()
        engine.layers._bind_local()
    engine.last_tracking = dict(controller='measured_pose_pivot', measured_pose_pivot=True, needs_replan=True,
                                target_heading_rad=math.pi/2, staging_phase='staging_failed',
                                staging_failure_reason='measured_pivot_blocked')
    assert engine._reject_failed_frontier(engine.last_tracking)
    engine.prepare_tracking()
    assert (engine.selector.key(frontier) in engine.selector.visited) == (not rear_observed)
    if rear_observed:
        target = engine.last_tracking['target']
        assert target[0] < engine.position[0] and engine.last_tracking['reason'] == 'post_push_turn_clearance'
        # Rechecking the next stride must not interrupt movement to search again.
        engine.before_planning = lambda reason: pytest.fail(f'unexpected planning hold: {reason}')
        engine.position[0] -= .01
        engine.now += .1
        engine._decide(None)
        assert engine.last_tracking['target'] == target
