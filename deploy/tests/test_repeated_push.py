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


def carton_scan(origin, center, floor, lid, noise):
    # Rays to the floor must pass outside the carton or over its top.
    tips = floor[:, :2] - origin[:2]
    delta = center - origin[:2]
    half = np.array([.15, .40])
    with np.errstate(divide='ignore', invalid='ignore'):
        a, b = (delta - half) / tips, (delta + half) / tips
    enter = np.maximum(np.minimum(a, b).max(axis=1), (origin[2] - .30) / (origin[2] - .01))
    leave = np.minimum(np.maximum(a, b).min(axis=1), 1.)
    surfaces = [lid]
    for axis in (0, 1):
        if abs(delta[axis]) <= half[axis]:
            continue
        span, z = np.meshgrid(np.linspace(-half[1-axis], half[1-axis], 22), np.linspace(.035, .29, 9))
        face = np.column_stack((np.full(z.size, -np.sign(delta[axis])*half[axis]), span.ravel(), z.ravel()))
        surfaces.append(face[:, [axis, 1-axis, 2]])
    carton = np.vstack(surfaces) + np.r_[center, 0.]
    return np.vstack((carton + noise.normal(0., .001, carton.shape), floor[enter > leave]))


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
