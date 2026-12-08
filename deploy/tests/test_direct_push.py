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


@pytest.mark.parametrize('obstruction', [None, 'occupied', 'unknown'])
def test_stand_off_rechecks_the_path_after_the_body_springs_back(obstruction):
    engine, plan = engine_at_face()
    plan.approach_path = [plan.approach_xy]
    engine.phase = 'box_approach'
    engine.layers.current_boxes = [engine.layers.detected_boxes[plan.box_id]]
    engine.layers.observed[:] = True
    engine.layers._bind_local()
    engine.limiter.accept([.35, 0., 0.], engine.now)
    last_motion = engine.now
    engine.position[0] = -.21
    for i in range(1, 26):
        engine.now = engine.planner.control_time = 10. + .1 * i
        if i == 3:
            engine.position[0] = -.31
            cell = engine.planner.cell((.45, .05))
            if obstruction == 'occupied':
                engine.layers._latest_static[cell] = True
            if obstruction == 'unknown':
                engine.layers.observed[cell] = False
            engine.layers._bind_local()
            assert bool(engine.planner.free[cell]) == (obstruction is None)
        command = engine._approach_box_face(None)
        if engine.phase == 'box_turn':
            np.testing.assert_array_equal(command, np.zeros(3))
            assert engine.now - last_motion >= engine.sub_arrival.stop.hold_seconds
            break
        if np.any(command):
            last_motion = engine.now
    assert (engine.phase == 'box_turn') == (obstruction is None)
    if obstruction:
        assert engine.sub_arrival.tolerance == engine.direct_push['stage_arrival_m']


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
    assert engine.execution.awaiting_stop and engine.post_push_retreat is None
    engine.interaction_stopped(engine.now)
    assert engine.phase == 'post_push_reobserve'
    np.testing.assert_allclose(engine.post_push_retreat.origin, push.origin)
    return engine


def survey_retreat_floor(engine, *, inflated, rear=None):
    layers = engine.layers
    layers.observed[:] = True
    layers.evidence.log_odds[:] = -4.
    if inflated:
        # The side wall lies outside the feet but within global route clearance.
        engine.planner.navigation_route_radius = .5
        layers.evidence.log_odds[engine.planner.cell((0., .40))[0], :] = 4.
    if rear:
        cell = engine.planner.cell((engine.position[0] - .45, 0.))
        if rear == 'unknown':
            layers.observed[cell] = False
        else:
            layers.evidence.log_odds[cell] = 4.
    layers._latest_static = layers.evidence.occupied_mask()
    layers.refresh_global()
    layers._bind_local()


def retreat_tick(engine, step, x, *, vx=0., stamp=None, see_rear=True):
    now = engine.now + .1
    points = [(1.5, -1., .01)]
    if see_rear:
        points.append((x-1.5, -.18, .25))
    packet = observation(step, (x, 0., .3), (vx, 0., 0.), points=points)
    packet['sensors']['lidar']['position'] = np.array([x, 0., .4])
    packet['lidar_captured_at'] = now if stamp is None else stamp
    return engine.update(packet, now)


def test_field_retreat_skips_clear_floor(monkeypatch):
    engine = released_field_push(.32)
    survey_retreat_floor(engine, inflated=False)
    monkeypatch.setattr(engine, '_decide', lambda recognition: np.zeros(3))
    retreat_tick(engine, 1, .32)
    assert engine.phase == 'decide' and engine.post_push_retreat is None


def test_field_retreat_handles_front_foot_overlap_outside_the_circular_route_buffer():
    engine = released_field_push(.32)
    survey_retreat_floor(engine, inflated=False)
    engine.layers.evidence.log_odds[engine.planner.cell((.77, 0.))] = 4.
    retreat_tick(engine, 1, .32)
    assert not engine._tracker_route_start_blocked(engine.layers.current_boxes)
    assert engine.phase == 'post_push_retreat'
    assert retreat_tick(engine, 2, .32)[0] < 0.


@pytest.mark.parametrize('rear', ['occupied', 'unknown', 'no_current_ray'])
def test_field_retreat_stops_for_a_newly_blocked_rear(rear):
    engine = released_field_push(.32)
    survey_retreat_floor(engine, inflated=True)
    retreat_tick(engine, 1, .32)
    assert engine.phase == 'post_push_retreat'
    assert retreat_tick(engine, 2, .32)[0] < 0.
    survey_retreat_floor(engine, inflated=True, rear=None if rear == 'no_current_ray' else rear)
    np.testing.assert_array_equal(retreat_tick(engine, 3, .32, see_rear=rear != 'no_current_ray'), np.zeros(3))
    assert engine.phase == 'post_push_retreat_settle' and not engine.post_push_retreat.allow_step
    assert engine.events[-1]['reason'] == ('rear_unobserved' if rear == 'no_current_ray' else 'rear_blocked')
    engine.pause()
    assert engine.post_push_retreat is None


@pytest.mark.parametrize('cleared_after_first_step', [False, True])
def test_field_retreat_stops_rescans_and_caps_the_final_step_at_the_actual_push_origin(cleared_after_first_step):
    engine = released_field_push(.30)
    survey_retreat_floor(engine, inflated=True)
    command = np.zeros(3)
    x = .30
    planned = []
    scans_after_stop = []
    start_pose = engine.post_push_retreat.origin.copy()
    for step in range(1, 180):
        previous = engine.phase
        x += .1 * command[0]
        stopped_at = engine.post_push_retreat.scan_after
        # The first scan delivered after settling was captured before it.
        stamp = stopped_at if previous == 'post_push_reobserve' and stopped_at not in scans_after_stop else None
        if stamp is not None:
            scans_after_stop.append(stamp)
            if len(scans_after_stop) == 2 and cleared_after_first_step:
                survey_retreat_floor(engine, inflated=False)
        command = retreat_tick(engine, step, x, vx=command[0], stamp=stamp)
        if stamp is not None:
            assert engine.phase == 'post_push_reobserve'
            np.testing.assert_array_equal(command, np.zeros(3))
        if previous == 'post_push_reobserve' and engine.phase == 'post_push_retreat':
            planned.append((x, engine.post_push_retreat.target[0]))
        if any(event['event'] == 'post_push_navigation_resumed' for event in engine.events):
            break
        assert command[0] <= 0. and command[1] == command[2] == 0. and x >= start_pose[0]
    assert engine.phase not in ('post_push_retreat', 'post_push_retreat_settle', 'post_push_reobserve')
    assert planned[0] == pytest.approx((.30, .10))
    if cleared_after_first_step:
        assert len(planned) == 1 and len(scans_after_stop) == 2
        assert engine.post_push_retreat is None and .10 <= x <= .115
        return
    assert len(planned) == 2 and len(scans_after_stop) == 3
    assert planned[1][1] == pytest.approx(0.)
    assert 0 <= x <= .015
    unsafe_exit = ({'move_by_speed': [-.35, 0., 0.]}, {'target': [-.2, 0.]})
    alternative = engine._bounded_post_push_exit(unsafe_exit, engine.layers.current_boxes)
    assert alternative is None or alternative[1]['target'][0] >= 0.
