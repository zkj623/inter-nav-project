"""Closed-loop navigation with a carton that only partly moves on the first stroke."""
import numpy as np
import pytest

from deploy.app.config import load
from deploy.tests.scene_fixtures import legacy_config
from deploy.app.tasks import Tasks
from deploy.interaction.config import tracking_config
from deploy.perception.box_memory import BoxMapMemory
from deploy.perception.registered_boxes import RegisteredBoxPerception
from deploy.robot.observation import Snapshot


def carton_scan(origin, center, floor, lid, noise, *, dimensions=(.30, .80, .30), wall_x=None):
    # Rays to the floor must pass outside the carton or over its top.
    tips = floor[:, :2] - origin[:2]
    delta = center - origin[:2]
    half = np.asarray(dimensions[:2]) / 2
    height = dimensions[2]
    with np.errstate(divide='ignore', invalid='ignore'):
        a, b = (delta - half) / tips, (delta + half) / tips
    enter = np.maximum(np.minimum(a, b).max(axis=1), (origin[2] - height) / (origin[2] - .01))
    leave = np.minimum(np.maximum(a, b).min(axis=1), 1.)
    surfaces = [lid]
    for axis in (0, 1):
        if abs(delta[axis]) <= half[axis]:
            continue
        span, z = np.meshgrid(np.linspace(-half[1-axis], half[1-axis], 22), np.linspace(.035, height-.01, 9))
        face = np.column_stack((np.full(z.size, -np.sign(delta[axis])*half[axis]), span.ravel(), z.ravel()))
        surfaces.append(face[:, [axis, 1-axis, 2]])
    carton = np.vstack(surfaces) + np.r_[center, 0.]
    background = floor[enter > leave]
    if wall_x is not None:
        past = background[:, 0] > wall_x
        beams = background[past] - origin
        background[past] = origin + beams * ((wall_x - origin[0]) / beams[:, 0])[:, None]
    return np.vstack((carton + noise.normal(0., .001, carton.shape), background))


@pytest.mark.parametrize('traction,expected_strokes,interrupt', [
    (.12, 2, False), (1., 1, False), (.12, 2, True)
], ids=['still_blocked', 'route_clear', 'operator_pauses_second_stroke'])
def test_pushes_only_as_needed_to_reach_original_goal(traction, expected_strokes, interrupt):
    cfg = legacy_config()
    nav, field = cfg['navigation'], cfg['interaction']
    memory = BoxMapMemory()
    tracker = RegisteredBoxPerception(tracking_config(field), synchronous=True, box_memory=memory)
    tasks = Tasks(nav, tracker, interaction=field, box_memory=memory)
    engine = tasks.engine
    center = np.array([1.1, 0.])
    goal = (.97, .58, .311)
    pose = np.array([.23, .12, .311])
    yaw = np.deg2rad(4.8)
    velocity = np.zeros(3)
    floor_x, floor_y = np.meshgrid(np.arange(-1.85, 3.95, .12), np.arange(-1.85, 2.95, .12))
    floor = np.c_[floor_x.ravel(), floor_y.ravel(), np.full(floor_x.size, .01)]
    x, y = np.meshgrid(np.linspace(-.15, .15, 8), np.linspace(-.40, .40, 8))
    lid = np.c_[x.ravel(), y.ravel(), np.full(x.size, .30)]
    # The floor was previously surveyed. Subsequent changes come only from scans.
    engine._include_map_bounds((-2., -2.), (4., 3.))
    engine.layers.observed[:] = True
    engine.layers.evidence.log_odds[:] = -4.
    engine.layers.refresh_global(reason='surveyed_room')
    engine.contact_collision.evidence.observed[:] = True
    engine.contact_collision.evidence.log_odds[:] = -4.
    mount = np.array(cfg['robot']['lidar_origin_offset_base_m'])
    strokes, stops, displacements = [], [], []
    paused_at = None
    try:
        for i in range(1, 751):
            now = i*.12
            c, s = np.cos(yaw), np.sin(yaw)
            axes = np.array([[c, -s], [s, c]])
            sample_pose = pose.copy()
            if i <= 2:
                sample_pose[1] = -.85
            origin = sample_pose + np.r_[axes @ mount[:2], mount[2]]
            points = carton_scan(origin, center, floor, lid, np.random.default_rng(i))
            obs = dict(position=sample_pose, orientation=[np.cos(yaw/2), 0., 0., np.sin(yaw/2)],
                       velocity=velocity, body_linear_velocity=np.r_[velocity[:2], 0.],
                       body_angular_velocity=[0., 0., velocity[2]], lidar_captured_at=now,
                       sensors={'lidar': dict(pointcloud=points, physics_step=i, max_range=6., min_range=.1,
                                              position=origin)})
            packet = Snapshot(obs, now, now, now, None, tuple(velocity), i, planning_frame='experiment')
            if i <= 2:
                tasks.observe_only(packet, now)
                continue
            if i == 3:
                tasks.check_navigation_goal(goal)
                tasks.start('navigate', goal, now)
            if tasks.state == 'paused':
                tasks.observe_only(packet, now)
                if now - paused_at < .6:
                    continue
                tasks.resume(now)
                assert engine.phase == 'post_push_reobserve'
                assert len(engine.skill_reports) == 1
                assert engine.box_memory.reset_times()['box-1'] == now
                engine.push_speed_sent('box-1', interaction_id=strokes[-1], worker_at=paused_at)
                assert not engine.stroke_dispatched
            velocity = tasks.update(packet, now)
            assert engine.goal == goal
            if engine.result:
                break
            if engine.phase == 'timed_push':
                push = engine.skill.timed_push
                if push.sdk_started_at is None:
                    lease = engine.interaction_command['id']
                    assert lease not in strokes
                    if stops:
                        assert engine.map_observed_at > stops[-1]
                        assert engine._contact_context.box_observed_at > stops[-1]
                        assert engine.skill.plan.box_id == 'box-1'
                        engine.push_speed_sent('box-1', interaction_id=strokes[-1], worker_at=stops[-1])
                        assert push.sdk_started_at is None
                    strokes.append(lease)
                    stroke_center = center.copy()
                    engine.push_speed_sent('box-1', interaction_id=lease, worker_at=now)
                if interrupt and len(strokes) == 2 and push.face_reached_at is not None:
                    # Explicit operator interruption: model a confirmed stationary
                    # robot before issuing resume. The interrupted lease must retire.
                    tasks.pause()
                    paused_at = now
                    velocity = np.zeros(3)
                    continue
                if len(strokes) == 1 and push.face_reached_at is not None:
                    # Limited traction during the first stroke, measured by odometry.
                    velocity = velocity * traction
            pose[:2] += .12 * (axes @ velocity[:2])
            yaw += .12 * velocity[2]
            if engine.phase == 'timed_push':
                travel = max(0., (pose[:2] - push.origin) @ push.forward - push.gap)
                center = stroke_center + travel * push.forward
            if engine.execution.awaiting_stop:
                stops.append(now)
                displacements.append(np.linalg.norm(center - stroke_center))
                engine.interaction_stopped(now)
                np.testing.assert_array_equal(tasks.update(packet, now), np.zeros(3))
                assert engine.phase == 'post_push_reobserve' and 'box-1' not in engine.layers.detected_boxes
        assert engine.result and engine.result['reason'] == 'goal_reached_and_stopped', (
            pose, center, strokes, engine.phase, engine.decision, engine.last_tracking)
        assert tasks.state == 'completed'
        assert len(strokes) == expected_strokes + int(interrupt)
        assert len(stops) == len(tasks.result['skill_reports']) == expected_strokes
        if expected_strokes == 2:
            assert 0.02 < displacements[0] < .2
        assert displacements[-1] > .3
        assert len([e for e in engine.events if e.get('event') == 'post_push_navigation_resumed']) == len(strokes)
    finally:
        tracker.close()


def test_field_carton_approach_settles_once_before_one_push_and_finishes_navigation():
    cfg = load(robot_config='fastlio', interaction_path='37x47x45')
    field = cfg['interaction']
    dimensions = field['boxes'][0]['dimensions_m']
    memory = BoxMapMemory()
    tracker = RegisteredBoxPerception(tracking_config(field), synchronous=True, box_memory=memory)
    tasks = Tasks(cfg['navigation'], tracker, interaction=field, box_memory=memory)
    engine = tasks.engine
    goal, wall = (.83, -.08, .33), 1.62
    pose, center = np.array([-.5, -.85, .33]), np.array([1.1, 0.])
    original_box = center.copy()
    yaw, dt = 0., .1
    velocity, foot_speed, lean = np.zeros(3), np.zeros(2), np.zeros(2)
    engine._include_map_bounds((-2.5, -2.), (4., 3.))
    engine.layers.evidence.static_occupied[:, engine.planner.cell((wall, 0.))[1]] = True
    engine.layers.observed[:] = engine.contact_collision.evidence.observed[:] = True
    engine.layers.evidence.log_odds[:] = engine.contact_collision.evidence.log_odds[:] = -4.
    engine.layers.refresh_global(reason='surveyed_room')
    x, y = np.meshgrid(np.arange(-2.45, 3.95, .11), np.arange(-1.95, 2.95, .11))
    floor = np.c_[x.ravel(), y.ravel(), np.full(x.size, .01)]
    x, y = np.meshgrid(*(np.linspace(-width/2, width/2, 10) for width in dimensions[:2]))
    lid = np.c_[x.ravel(), y.ravel(), np.full(x.size, dimensions[2])]
    mount = cfg['robot']['lidar_origin_offset_base_m']
    stage_stops, strokes, was_walking = 0, 0, False
    try:
        for i in range(1, 801):
            now = i * dt
            c, s = np.cos(yaw), np.sin(yaw)
            axes = np.array([[c, -s], [s, c]])
            origin = pose + np.r_[axes @ mount[:2], mount[2]]
            points = carton_scan(origin, center, floor, lid, np.random.default_rng(i),
                                 dimensions=dimensions, wall_x=wall)
            obs = dict(position=pose.copy(), orientation=[np.cos(yaw/2), 0., 0., np.sin(yaw/2)],
                       velocity=velocity.copy(), body_linear_velocity=np.r_[velocity[:2], 0.],
                       body_angular_velocity=[0., 0., velocity[2]], lidar_captured_at=now,
                       sensors={'lidar': dict(pointcloud=points, physics_step=i, position=origin,
                                              min_range=.1, max_range=7.)})
            packet = Snapshot(obs, now, now, now, None, tuple(velocity), i, planning_frame='experiment')
            if i <= 5:
                tasks.observe_only(packet, now)
                continue
            if i == 6:
                tasks.start('navigate', goal, now)
            command = tasks.update(packet, now)
            if tasks.result:
                break
            velocity = command.copy()
            if engine.phase == 'box_approach':
                speed = np.linalg.norm(command[:2])
                stage_stops += int(was_walking and speed <= .025)
                was_walking = speed > .025
                # Weak strides and the 6 cm reversible trunk motion seen in field traces.
                stride = .65 * command[:2] * max(0., 1. - .26 / max(speed, 1e-9))
                foot_speed += .5 * (stride - foot_speed)
                lean_target = axes @ (.06 * np.clip(command[:2] / [.18, .30], -1., 1.) * [1., 1./3])
                lean_step = .27 * (lean_target - lean)
                lean += lean_step
                velocity[:2] = foot_speed + axes.T @ lean_step / dt
            if engine.phase == 'timed_push':
                push = engine.skill.timed_push
                if push.sdk_started_at is None:
                    strokes += 1
                    engine.push_speed_sent('box-1', interaction_id=engine.interaction_command['id'], worker_at=now)
            pose[:2] += dt * (axes @ velocity[:2])
            yaw += dt * velocity[2]
            if engine.phase == 'timed_push':
                travel = max(0., (pose[:2] - push.origin) @ push.forward - push.gap)
                center = original_box + travel * push.forward
            if engine.execution.awaiting_stop:
                engine.interaction_stopped(now)
        assert stage_stops == 1 and strokes == 1
        assert tasks.result and tasks.result['reason'] == 'goal_reached_and_stopped'
        assert np.linalg.norm(pose[:2] - goal[:2]) < cfg['navigation']['success_distance']
        assert np.linalg.norm(center - original_box) > .25
    finally:
        tracker.close()
