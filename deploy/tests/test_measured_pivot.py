"""Field pivot admission, command dispatch and live-map invalidation."""
import math

import numpy as np
import pytest

from deploy.tests.scene_fixtures import SURVEYED_ROOM
from deploy.app.config import load
from deploy.app.navigation import NavigationEngine
from deploy.robot.pivot import measured_pivot_clear, measured_translation_clear
from grutopia_extension.interactive_navigation.box_push_navigation import BoxState
from grutopia_extension.interactive_navigation.go2_voronoi_navigation import body_rotation_clear


@pytest.fixture
def field():
    engine = NavigationEngine(load(SURVEYED_ROOM)['navigation'])
    xy = np.array([3.79, -.185])
    engine.set_goal((4., -1.5), 0.)
    engine.phase = 'navigate'
    engine.position = np.r_[xy, .35]
    engine.heading = math.radians(47.5)
    p = engine.planner
    p.free = engine.layers.interior.copy()
    p.planning_observed = p.free.copy()
    p.free[p.cell((3.95, .45))] = False
    return engine, xy, math.radians(-131.4)


def test_recorded_half_turn_reaches_yaw_dispatch_and_rechecks_each_scan(field):
    engine, xy, end = field
    p, heading = engine.planner, engine.heading
    assert not body_rotation_clear(p, [], xy, heading, end, margin=.025)
    assert measured_pivot_clear(p, [], xy, heading, end)
    target = xy + 1.4*np.array([math.cos(end), math.sin(end)])
    tracker = engine._tracker((tuple(target), tuple(engine.goal[:2])))
    p.before_turn_search = lambda reason: pytest.fail(reason)
    for tick in range(8):
        p.control_time = engine.now = 1. + tick*.1
        action, detail = tracker.action(xy, heading, p, [])
        command = engine._output(action['move_by_speed'])
        assert detail['measured_pose_pivot'] and not np.any(command[:2])
        if command[2] < 0.:
            break
    else:
        pytest.fail('No yaw command after settling')
    p.free[p.cell(xy)] = False
    p.control_time += .1
    action, detail = tracker.action(xy, heading, p, [])
    np.testing.assert_array_equal(action['move_by_speed'], np.zeros(3))
    assert detail['needs_replan'] and not detail['body_motion_safe']


def test_margin_applies_to_whole_cells_boxes_and_map_edges(field):
    engine, xy, _ = field
    p = engine.planner
    p.free[:] = True
    p.free[p.cell((3.95, .45))] = False
    # With the nose pointing +Y the obstacle starts at y=.40.
    assert measured_pivot_clear(p, [], (3.95, -.13), math.pi/2, math.pi/2)
    assert not measured_pivot_clear(p, [], (3.95, -.12), math.pi/2, math.pi/2)
    p.free[:] = True
    box = BoxState('test', tuple(xy + [.3, 0.]), (.30, .80, .30))
    assert not measured_pivot_clear(p, [box], xy, 0., math.pi)
    assert not measured_pivot_clear(p, [], (p.limits[0][0]+.2, 0.), 0., 0.)


def test_obstacle_only_in_middle_of_turn_is_blocking(field):
    engine, xy, _ = field
    p = engine.planner
    p.free[:] = True
    p.free[p.cell(xy + [.05, .46])] = False
    assert all(measured_pivot_clear(p, [], xy, angle, angle) for angle in (0., math.pi))
    assert not measured_pivot_clear(p, [], xy, 0., math.pi)


def test_boundary_turn_uses_clear_clockwise_arc_and_stops_if_it_closes(field):
    from grutopia_extension.interactive_navigation.local_staging_control import LocalStagingControl

    engine, _, _ = field
    planner = engine.planner
    xy, heading = np.array([3.7815, .0353]), .229
    planner.free[:] = engine.layers.interior
    planner.free[planner.cell((3.75, .55))] = False
    sweep = 3.02
    assert not measured_pivot_clear(planner, [], xy, heading, heading+sweep)
    assert measured_pivot_clear(planner, [], xy, heading, heading+sweep-2*math.pi)
    stage = LocalStagingControl(xy, heading, heading+sweep, planner, [], 1.)
    assert stage.direct_pivot
    for tick in range(9):
        command, detail = stage.update(xy, heading, planner, [], engine.limiter, 1.+tick*.1)
        if command[2] < 0:
            break
    assert command[2] < 0
    planner.free[planner.cell(xy)] = False
    command, detail = stage.update(xy, heading-.12, planner, [], engine.limiter, 2.)
    assert not np.any(command) and detail['needs_replan']


@pytest.mark.parametrize('side', [1., -1.], ids=['recorded_wall', 'mirrored_wall'])
def test_shift_then_settle_at_feedback_pose_before_turning(field, side):
    engine, _, _ = field
    p = engine.planner
    xy = np.array([3.817, side * -.018])
    heading, end = side * -.603, side * -2.836
    p.free[:] = engine.layers.interior
    for x in np.arange(3.25, 4.36, .1):
        p.free[p.cell((x, side*.45))] = False
    p.planning_observed = p.free.copy()
    forward = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-forward[1], forward[0]])
    tracker = engine._tracker((tuple(xy + 1.4*np.array([math.cos(end), math.sin(end)])),), short_goal=True)
    previous = np.zeros(3)
    initial = xy.copy()
    phases = []
    for tick in range(50):
        now = 1. + .1*tick
        vel = previous[:2]
        xy = xy + .1*(forward*vel[0] + left*vel[1])
        p.control_time = engine.now = now
        engine.position, engine.heading = np.r_[xy, .35], heading
        engine.limiter.observe(previous, now, body_state=(engine.position, np.r_[vel, 0.], [0., 0., previous[2]], 0.))
        action, detail = tracker.action(xy, heading, p, [])
        previous = engine._output(action['move_by_speed'])
        phases.append(detail.get('staging_phase'))
        if previous[2]:
            break
    assert 'shift_move' in phases and phases.count('shift_final_stop') >= 2
    assert (xy-initial) @ left * side < -.02
    assert previous[2] * side < 0 and not np.any(previous[:2])
    assert measured_pivot_clear(p, [], xy, heading, end)


def test_stopped_shift_rechecks_actual_pose_and_latest_map(field):
    from deploy.robot.pivot import MeasuredPivotShift

    engine, _, _ = field
    p = engine.planner
    xy = np.array([3.817, -.018])
    heading, end = -.603, -2.836
    p.free[:] = engine.layers.interior
    stage = MeasuredPivotShift(xy.copy(), end)
    stage.phase = 'shift_final_stop'
    # The front will pass through this cell halfway through the turn.
    p.free[p.cell(xy + [.0, -.47])] = False
    p.free[p.cell(xy + [.0, .47])] = False
    for now in (1., 1.1, 1.3):
        engine.limiter.observe(np.zeros(3), now, body_state=(np.r_[xy, .35], np.zeros(3), np.zeros(3), 0.))
        command, detail = stage.update(xy, heading, p, [], engine.limiter, now)
        assert not np.any(command) and stage.turn_end is None
    assert detail['needs_replan']


def test_safe_planned_station_does_not_authorize_yaw_at_an_unsafe_landing(field):
    from deploy.robot.pivot import MeasuredPivotShift

    engine, _, _ = field
    p = engine.planner
    p.free[:] = engine.layers.interior
    for x in np.arange(3.25, 4.36, .1):
        p.free[p.cell((x, .45))] = False
    heading, end = -.603, -2.836
    actual = np.array([3.817, -.018])
    right = np.array([math.sin(heading), -math.cos(heading)])
    target = actual + .015*right
    assert measured_pivot_clear(p, [], target, heading, end)
    assert measured_translation_clear(p, [], actual, heading, target)
    stage = MeasuredPivotShift(target, end)
    stage.phase = 'shift_final_stop'
    for now in (1., 1.1, 1.3):
        engine.limiter.observe(np.zeros(3), now, body_state=(np.r_[actual, .35], np.zeros(3), np.zeros(3), 0.))
        command, detail = stage.update(actual, heading, p, [], engine.limiter, now)
        assert not np.any(command) and stage.turn_end is None
    assert detail['needs_replan']


def test_translation_uses_padded_body_between_endpoints(field):
    engine, _, _ = field
    p = engine.planner
    p.free[:] = True
    p.free[p.cell((2.05, -.35))] = False
    start, target = np.array([1.15, -.35]), np.array([2.9, -.35])
    assert all(measured_pivot_clear(p, [], point, 0., 0.) for point in (start, target))
    assert not measured_translation_clear(p, [], start, 0., target)
    # Keep a measured box blocking even when every map cell is free.
    p.free[:] = True
    box = BoxState('other', (2.05, -.35), (.3, .8, .3))
    assert not measured_translation_clear(p, [box], start, 0., target)


def test_return_to_origin_selects_a_stoppable_buffer_stride_before_turning(field):
    from grutopia_extension.interactive_navigation.go2_voronoi_navigation import calibrated_buffer_translation

    engine, _, _ = field
    p = engine.planner
    start = np.array([3.7669, -.1189])
    heading = math.radians(24.89)
    # Local walls from the return run. A 5 cm left shift fits, but a walking
    # stride in that direction has no room to stop.
    p.free[:] = engine.layers.interior
    row, col = p.cell((3.55, .45))
    p.free[row:, col:] = False
    p.free[:, p.cell((4.45, 0.))[1]:] = False
    p.free[:p.cell((0., -.75))[0]+1, :] = False
    p.planning_observed = p.free.copy()
    engine.set_goal((0., 0.), 0.)
    engine.position = np.r_[start, .33]
    engine.heading = heading
    rotation = np.array([[math.cos(heading), -math.sin(heading)], [math.sin(heading), math.cos(heading)]])
    left = start + .05 * rotation[:, 1]
    assert measured_translation_clear(p, [], start, heading, left)
    assert calibrated_buffer_translation(p, [], start, heading, left) is None
    tracker = engine._tracker([(3.45, -.15), (3.15, -.15), (0., 0.)])
    xy = start.copy()
    command = np.zeros(3)
    peak = 0.
    last_translation = None
    for tick in range(45):
        now = engine.now = p.control_time = 1. + tick*.1
        # The failed run received up to 0.139 m/s with no useful displacement.
        velocity = .75*command if np.linalg.norm(command[:2]) > .14 else np.zeros(3)
        xy += .1 * (rotation @ velocity[:2])
        engine.position = np.r_[xy, .33]
        engine.limiter.observe(velocity, now, body_state=(engine.position, np.r_[velocity[:2], 0.], np.zeros(3), 0.))
        action, detail = tracker.action(xy, heading, p, [])
        command = engine._output(action['move_by_speed'])
        if command[2]:
            assert detail['measured_pose_pivot'] and not np.any(command[:2])
            assert last_translation is not None and tick-last_translation >= 3
            break
        if np.any(command[:2]):
            assert detail['measured_turn_shift']
            assert engine.limiter.recovery_diagnostic['reason'] == 'checked_translation'
            last_translation = tick
            peak = max(peak, np.linalg.norm(command[:2]))
    else:
        pytest.fail('Return route did not reach the turn with stalled low-speed feedback')
    assert .14 < peak <= .40
    assert (xy - start) @ rotation[:, 1] > .02


def test_unknown_under_rear_corner_allows_only_withdrawal_then_a_measured_turn(field):
    from deploy.robot.pivot import MeasuredPivotShift

    engine, _, _ = field
    planner, layers = engine.planner, engine.layers
    # The old box footprint in the post-push scan. The base cell is clear,
    # but the two innermost unknown cells clip the right rear corner.
    xy = np.array([1.122725, -1.395344])
    heading = math.radians(-84.68)
    goal_heading = heading + 2.54
    layers.observed[:] = layers.interior
    for y in (-1.45, -1.35, -1.25, -1.15):
        for x in ((.75, 1.55) if y < -1.3 else (.75, .85, 1.45, 1.55)):
            layers.observed[planner.cell((x, y))] = False
    layers.global_observed[:] = layers.observed
    layers._bind_local()
    original = planner.free.copy()
    assert not measured_pivot_clear(planner, [], xy, heading, heading)
    stage = MeasuredPivotShift.find(planner, [], xy, heading, goal_heading, limiter=engine.limiter)
    assert stage is not None and stage.withdrawal is not None
    assert stage.target[1] > xy[1] + .80
    assert measured_pivot_clear(planner, [], stage.target, heading, goal_heading)
    np.testing.assert_array_equal(original, planner.free)
    other = BoxState('other', tuple(xy), (.3, .4, .3))
    assert MeasuredPivotShift.find(planner, [other], xy, heading, goal_heading, limiter=engine.limiter) is None

    # The initial overlap does not grant any new part of these cells.
    assert not stage.withdrawal.permits(xy, heading, xy - np.array([.05, 0.]), 0., False)
    yaw_noise = -.0074
    engine.limiter.observe([-.009, -.018, yaw_noise], 1.1,
                           body_state=(np.r_[xy, .35], [-.009, -.018, 0.], [0., 0., yaw_noise], 0.))
    stage.phase = 'shift_move'
    command, detail = stage.update(xy, heading, planner, [], engine.limiter, 1.1)
    assert command[0] < 0. and not command[2] and not detail['needs_replan']
    # An actual obstacle at the original contact cancels even a cached exit.
    cell = planner.cell((.85, -1.25))
    layers.local_hits[cell] = True
    command, detail = stage.update(xy, heading, planner, [], engine.limiter, 1.2)
    assert not np.any(command) and detail['needs_replan']
    assert MeasuredPivotShift.find(planner, [], xy, heading, goal_heading, limiter=engine.limiter) is None


def test_scene_two_turn_with_static_cell_in_clearance_margin(field):
    from deploy.robot.pivot import MeasuredPivotShift

    engine, _, _ = field
    planner, layers = engine.planner, engine.layers
    xy, heading = np.array([3.69717, -.01769]), -1.17877
    goal = heading - 2.048
    layers.observed[:] = layers.global_observed[:] = layers.interior
    cell = planner.cell((3.95, -.55))
    layers._latest_static[cell] = layers.static_occupied[cell] = True
    layers._bind_local()
    assert not measured_pivot_clear(planner, [], xy, heading, goal)
    shift = MeasuredPivotShift.find(planner, [], xy, heading, goal, limiter=engine.limiter)
    assert shift is not None
    assert np.linalg.norm(shift.target - xy) < .16
    assert measured_pivot_clear(planner, [], shift.target, heading, goal)
    assert not planner.free[cell]
    toward_wall = np.array([math.cos(heading), math.sin(heading)])
    assert not shift.withdrawal.permits(xy, heading, xy + .04*toward_wall, 0., True)
    layers.local_window[cell] = layers.local_hits[cell] = True
    layers.hit_time[cell] = layers.now
    assert not shift.withdrawal.view(planner).free[cell]
    layers.local_hits[cell] = False
    # A measured obstacle under the physical body still prevents the maneuver.
    closer = xy + .04*toward_wall
    assert MeasuredPivotShift.find(planner, [], closer, heading, goal, limiter=engine.limiter) is None


def test_recorded_sidestep_keeps_moving_through_measured_yaw_sway(field):
    from deploy.robot.pivot import _stopping_sweep_clear

    engine, _, _ = field
    planner = engine.planner
    xy, heading = np.array([3.667, -.11836]), -1.27078
    planner.free[:] = True
    for x in (3.25, 3.35, 3.45, 3.55, 3.75, 3.85, 3.95, 4.05):
        planner.free[planner.cell((x, .35))] = False
    velocity = np.array([.01, -.299])
    for yaw_rate in (.064, -.064):
        assert _stopping_sweep_clear(planner, [], xy, heading, velocity, yaw_rate, .5)
    planner.free[planner.cell((3.25, -.15))] = False
    assert not _stopping_sweep_clear(planner, [], xy, heading, velocity, .064, .5)


def test_sidestep_can_slow_and_resume_toward_the_same_turn_position(field):
    from deploy.robot.pivot import MeasuredPivotShift

    engine, _, _ = field
    planner, limiter = engine.planner, engine.limiter
    planner.free[:] = engine.layers.interior
    for x in (3.25, 3.35, 3.45, 3.55, 3.75, 3.85, 3.95, 4.05):
        planner.free[planner.cell((x, .35))] = False
    for x in (2.95, 3.35, 3.75, 3.85, 3.95):
        planner.free[planner.cell((x, -.85))] = False
    origin = np.array([3.67757, -.12243])
    stage = MeasuredPivotShift.find(planner, [], origin, -1.2828, -2.9, limiter=limiter)
    assert stage is not None
    assert measured_pivot_clear(planner, [], stage.target, -1.2828, -2.9, drift_m=.02)
    stage.phase = 'shift_move'
    limiter.recovery_gate.mode = 'translation'
    limiter.accept([.007, -.25, 0.], 1.)
    position = np.array([3.66603, -.12153, .35])
    linear = np.array([-.006, -.04, 0.])
    for now, yaw_rate in [(1.1, .0711), (1.2, .0255), (1.3, .0047)]:
        angular = np.array([0., 0., yaw_rate])
        limiter.observe([*linear[:2], yaw_rate], now, body_state=(position, linear, angular, 0.))
        command, detail = stage.update(position[:2], -1.2697, planner, [], limiter, now)
        assert detail['staging_phase'] == 'shift_move' and command[2] == 0.
        if now == 1.1:
            assert command[1] == pytest.approx(-.20, abs=.005)
        limiter.accept(command, now)
    assert command[1] < -.29


@pytest.mark.parametrize('sign', [-1., 1.])
def test_field_turn_keeps_configured_yaw_rate_after_the_gait_starts(field, sign):
    from grutopia_extension.interactive_navigation.local_staging_control import LocalStagingControl

    engine, xy, _ = field
    planner = engine.planner
    planner.free[:] = True
    stage = LocalStagingControl(xy, 0., sign*1.8, planner, [], 1.)
    assert stage.direct_pivot and stage.pivot_shift is None
    stage.phase = 'staging_turn'
    for tick in range(6):
        now = 1. + .1*tick
        engine.limiter.observe([0., 0., sign*.4], now)
        request, state = stage.update(xy, sign*.04*tick, planner, [], engine.limiter, now)
        assert state['turn_rate_profile'] == 'sdk_configured_yaw'
        assert request[2] == pytest.approx(sign*engine.config['max_yaw_speed'])


@pytest.mark.parametrize('blocked', [False, True])
@pytest.mark.parametrize('route', ['direct', 'detour', 'frontier'])
def test_goal_pivot_resumes_translation_only_with_a_clear_route_leg(field, blocked, route):
    engine, _, _ = field
    xy = np.array([1., -1.])
    waypoint = (3., -1.)
    goal = waypoint if route == 'direct' else (3., .1)
    engine.set_goal(goal, 0.)
    engine.goal_kind = 'frontier' if route == 'frontier' else 'task'
    engine.position = np.r_[xy, .35]
    p = engine.planner
    p.free[:] = True
    p.planning_observed = np.ones_like(p.free)
    if route != 'direct':
        p.free[p.cell((2., -.45))] = False
    tracker = engine._route_tracker([goal] if route == 'direct' else [waypoint, goal])
    handoff = 'direct_route_turn_handoff' if route == 'direct' else 'route_segment_turn_handoff'
    heading = math.pi/2
    for tick in range(50):
        p.control_time = 1. + .1*tick
        if blocked and heading < .62:
            p.free[p.cell((2.35, -1.))] = False
        action, detail = tracker.action(xy, heading, p, [])
        cmd = np.array(action['move_by_speed'])
        if route != 'direct':
            assert not tracker._tracking_segment_clear(xy, goal)
        if detail.get(handoff):
            assert not blocked and cmd[0] > 0. and cmd[2] < 0.
            assert not detail['needs_replan'] and detail['body_motion_safe']
            return
        if blocked and heading < .3:
            assert not np.any(cmd[:2])
            return
        heading += .1*cmd[2]
        engine.limiter.observe(cmd, p.control_time)
    pytest.fail('The pivot did not reach the walking handoff')
