"""Open corridor regression through the field navigation, scan and display interfaces."""
import json

import numpy as np
import pytest

from deploy.app.config import REPO, load
from deploy.app.controller import NavigationController
from deploy.app.navigation import NavigationEngine
from deploy.app.tasks import Tasks
from deploy.interaction.config import box_observation_boundary, box_window_height_limits
from deploy.robot.observation import Snapshot
from deploy.tests.test_online_navigation import observation
from deploy.tests.test_planning_handoff import Session
from deploy.visualization.worker import FrameRenderer


def packet(step, xy, points, yaw=0., velocity=(0., 0., 0.)):
    pose = (*xy, .37)
    obs = observation(step, position=pose, points=points, velocity=velocity)
    obs['orientation'] = np.array([np.cos(yaw/2), 0., 0., np.sin(yaw/2)])
    obs['sensors']['lidar']['position'] = np.array([*xy, .48])
    stamp = (step+1)*.12
    return Snapshot(obs, stamp, stamp, stamp, None, tuple(velocity), step, planning_frame='experiment')


def test_default_map_grows_with_returns_and_never_allocates_to_a_distant_goal():
    cfg = load()
    nav = cfg['navigation']
    assert 'x_limits' not in nav['mapping'] and 'y_limits' not in nav['mapping']
    assert nav['interaction_enabled'] and cfg['interaction']['first_push_face'] == 'auto'
    assert cfg['interaction']['boxes'][0]['search_region'] == 'visible_scan'
    engine = NavigationEngine(nav, cfg['interaction'])
    assert engine.layers.observed.shape == (1, 1) and not engine.layers.observed.any()
    engine.set_goal((800., -250.), 0.)
    assert engine.layers.observed.size == 1
    sample = packet(1, (0., 0.), [[12., 0., .4], [45., 1., .4]])
    sample.observation['sensors']['lidar']['max_range'] = 20.
    engine.observe(sample.observation, sample.captured_at)
    assert engine._inside_bounds((12., 0.)) and not engine._inside_bounds((45., 1.))
    rows, cols = engine.layers.observed.shape
    assert cols > rows and not engine._inside_bounds(engine.goal)
    assert engine.layers.observed[engine.planner.cell((12., 0.))]
    assert not engine.layers.observed[engine.planner.cell((12., 1.))]


def test_field_height_bands_match_the_delivered_simulation_runs():
    mapping = load()['navigation']['mapping']
    for number in range(1, 11):
        task = f'T{number:02d}'
        profile = json.loads((REPO/'delivery/inputs'/task/'scene_profile.json').read_text())
        run = json.loads((REPO/'delivery/evidence'/task/'result.json').read_text())
        floor = run['ground_height']
        np.testing.assert_allclose(mapping['point_height'], np.subtract(profile['mapping']['point_height'], floor))
        np.testing.assert_allclose(mapping['obstacle_height'],
                                   np.subtract(run['layered_mapping']['obstacle_height_band_m'], floor))


def test_simulation_height_bands_filter_ceiling_and_keep_low_obstacles():
    cfg = load()
    nav = cfg['navigation']
    engine = NavigationEngine(nav, cfg['interaction'])
    assert engine.world_boundary is None and box_observation_boundary(cfg) is None
    assert box_window_height_limits(cfg) == nav['mapping']['point_height'] == [-.11, 1.99]
    assert nav['mapping']['obstacle_height'] == [.05, .50] and engine.layers.startup_clear_area is None
    points = np.array([[1.2, .15, .05], [1.4, -.55, .50], [1., .60, .52], [1.8, -.30, 1.99],
                       [1.1, .45, -.11], [1.5, .25, 3.1], [1.4, -.40, -.12]])
    sample = packet(1, (0., 0.), points)
    scan = sample.navigation_view(nav['mapping']['point_height'])
    np.testing.assert_array_equal(scan.observation['sensors']['lidar']['pointcloud'], points[:5])
    engine.observe(sample.observation, sample.captured_at)
    np.testing.assert_array_equal(engine.observation['sensors']['lidar']['pointcloud'], points[:5])
    occupied = engine.layers.evidence.occupied_mask()
    assert [bool(occupied[engine.planner.cell(xy)]) for xy in points] == [True, True, False, False, False, False, False]
    baseline = NavigationEngine(nav, cfg['interaction'])
    baseline.observe(scan.observation, sample.captured_at)
    np.testing.assert_array_equal(engine.layers.observed, baseline.layers.observed)
    np.testing.assert_array_equal(engine.layers.evidence.log_odds, baseline.layers.evidence.log_odds)
    display = FrameRenderer(nav['mapping'], separate_cloud=True)
    display.render(dict(scan=dict(physics_step=1, step=1, captured_at=1., position=[0., 0., .48],
                                  pointcloud=points, max_range=5.), scene=None))
    assert display.cloud_style['point_ceiling'] == 1.99
    assert display.cloud_style['height_range'] == [.09, .79]
    np.testing.assert_allclose(sorted(display.voxels.points()[:, 2]), sorted(points[:5, 2]))


def test_local_floor_keeps_low_obstacles_and_clips_free_rays_on_a_slope():
    cfg = load()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    x, y = np.meshgrid(np.arange(-2.5, 2.6, .25), np.arange(-2., 2.1, .25))

    def floor(x, y):
        return .055 + .018*x - .01*y

    ground = np.column_stack((x.ravel(), y.ravel(), floor(x, y).ravel()))
    targets = np.array([[1.6, .42, .045], [1.8, -.65, .05], [-1.5, .7, .50], [-1.5, -.65, .505]])
    targets[:, 2] += floor(*targets[:, :2].T)
    cloud = np.vstack((ground, targets))
    sample = packet(1, (0., 0.), cloud)
    engine.observe(sample.observation, sample.captured_at)
    layers = engine.layers
    np.testing.assert_allclose(layers.local_ground.plane, [.018, -.01, .055], atol=1e-8)
    assert layers.local_ground.base_height((1., -.5, .31)) == pytest.approx(.31 - floor(1., -.5))
    # Pose-only control can move beyond the supporting scan before another map update.
    assert layers.local_ground.base_height((3., 0., .21)) == .21
    cells = tuple(np.array([engine.planner.cell(p) for p in targets]).T)
    np.testing.assert_array_equal(layers.measured_hit[cells], [False, True, True, False])
    assert layers.measured_hit.sum() == 2
    np.testing.assert_array_equal(engine.contact_collision.evidence.log_odds[cells] > 0, layers.measured_hit[cells])
    np.testing.assert_array_equal(engine.observation['sensors']['lidar']['pointcloud'], cloud)

    # This beam descends from 40 cm above the local floor to the floor at x=2.
    # Its last free point is x=1.75, where it crosses the 5 cm lower bound.
    hit, free, _ = layers.scan_masks((0., 0., floor(0., 0.) + .40),
                                     [[2., 0., floor(2., 0.)]], max_range=5., min_range=.25)
    assert not hit.any()
    assert free[engine.planner.cell((1.65, 0.))] and not free[engine.planner.cell((1.85, 0.))]

    # A low line along one wall cannot establish a floor. Reuse the last
    # estimate only while still near its supporting measurements.
    for step, robot_x in ((2, .25), (3, 3.)):
        wall = np.column_stack((x[0] + robot_x, np.ones(x.shape[1]), np.full(x.shape[1], .10)))
        sample = packet(step, (robot_x, 0.), wall)
        engine.observe(sample.observation, sample.captured_at)
        if step == 2:
            np.testing.assert_allclose(layers.local_ground.plane, [.018, -.01, .055], atol=1e-8)
    assert layers.local_ground.plane is None
    assert layers.local_ground.base_height((0., 0., .21)) == .21


@pytest.mark.parametrize('xy', [(14.35, 13.25), (-14.35, -13.25)])
def test_growth_keeps_evidence_at_measured_coordinates(xy):
    cfg = load()
    tasks = Tasks(cfg['navigation'], interaction=cfg['interaction'])
    controller = NavigationController(cfg, tasks, None, Session())
    engine = tasks.engine
    layers = engine.layers
    obstacle = (1.05, -.55, .47)
    sample = packet(1, (0., 0.), [obstacle])
    assert controller.step(sample, sample.captured_at) is None
    p = engine.planner
    old_cell = p.cell(obstacle)
    odds = layers.evidence.log_odds[old_cell]
    contact_odds = engine.contact_collision.evidence.log_odds[old_cell]
    assert odds > 0 and contact_odds > 0
    old_shape = layers.observed.shape
    sample = packet(2, xy, [[xy[0]+1., xy[1], .03]])
    assert controller.step(sample, sample.captured_at) is None
    assert all(a > b for a, b in zip(layers.observed.shape, old_shape))
    cell = p.cell(obstacle)
    assert layers.evidence.log_odds[cell] == odds
    assert layers.global_observed[cell] and layers.observed is layers.evidence.observed
    assert engine.contact_collision.evidence.log_odds[cell] == contact_odds
    np.testing.assert_allclose(engine.contact_collision.xy[cell], obstacle[:2])
    assert not layers.observed[p.cell((xy[0], 0.))]


@pytest.mark.parametrize('goal', [(.84, .05), (3.24, .05)])
@pytest.mark.parametrize('blocked', [False, True])
def test_final_goal_uses_clear_line_at_any_distance(goal, blocked):
    from grutopia_extension.interactive_navigation.go2_voronoi_navigation import route_blocked
    from grutopia_extension.interactive_navigation.mapping import AStarMapPlanner

    cfg = load()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    start = (.05, .05)
    sample = packet(1, start, [[1., .05, .02]])
    engine.observe(sample.observation, sample.captured_at)
    engine._include_map_bounds(start, goal)
    layers, planner = engine.layers, engine.planner
    layers.observed[:] = True
    if blocked:
        layers.evidence.static_occupied[planner.cell((.45, .05))] = True
        layers._latest_static[:] = layers.evidence.static_occupied
    layers.refresh_global(reason='surveyed_room')
    engine.set_goal(goal, sample.captured_at)
    path = engine._route(goal)
    assert path and (len(path) > 1) == blocked
    np.testing.assert_allclose(path[-1][:2], goal)
    with layers.global_planning() as boxes:
        obstacles = route_blocked(planner, boxes)
        cells = [planner.cell(point) for point in (start, *path)]
        assert all(AStarMapPlanner.segment_clear(a, b, obstacles) for a, b in zip(cells, cells[1:]))


def test_detour_shortens_and_switches_to_direct_when_unknown_strip_is_observed():
    cfg = load()
    engine = NavigationEngine(cfg['navigation'], cfg['interaction'])
    start, goal = (.05, .05), (3.45, .05)
    sample = packet(1, start, [[1., .05, .02]])
    engine.observe(sample.observation, sample.captured_at)
    engine._include_map_bounds((-1., -2.), (4., 2.))
    layers, planner = engine.layers, engine.planner
    layers.observed[:] = True
    row, col = planner.cell((1.55, .05))
    layers.observed[row-3:row+4, col] = False
    layers.refresh_global(reason='surveyed_room')
    layers._bind_local()
    engine.set_goal(goal, sample.captured_at)
    engine.update(sample.observation, sample.captured_at + .01)
    assert engine.phase == 'navigate' and engine.goal_kind == 'task'
    path = layers.global_path
    assert len(path) > 1
    with layers.global_planning() as boxes:
        skeleton = engine.routes.plan(start, goal, boxes)
        assert planner.length(start, path) < planner.length(start, skeleton)
    engine._local_navigation_path()
    assert layers.global_path == path

    layers.observed[:] = True
    layers.refresh_global(reason='new_observation')
    layers._bind_local()
    local_path, detail = engine._local_navigation_path()
    assert layers.global_path == ((*goal, 0.),)
    assert detail['engine'] == 'local_straight_connector'
    assert all(abs(y - goal[1]) < 1.e-8 for _, y, _ in local_path)


def test_direct_goal_checks_exact_world_segment_and_diagonal_corner():
    from grutopia_extension.interactive_navigation.mapping import MappingConfig, world_segment_clear
    config = MappingConfig(x_limits=(0, 4), y_limits=(0, 4), grid_resolution=.1)
    blocked = np.zeros((40, 40), bool)
    for start, goal, cell in [((.199, .199), (1.001, .299), (2, 2)),
                              ((.15, .15), (.35, .35), (2, 1))]:
        assert world_segment_clear(start, goal, config, blocked)
        blocked[cell] = True
        assert not world_segment_clear(start, goal, config, blocked)
        assert not world_segment_clear(goal, start, config, blocked)
        blocked[cell] = False
    assert not world_segment_clear((-.01, 0.), (.15, .15), config, blocked)


def test_corridor_walks_from_exploration_beyond_first_scan_to_original_goal():
    cfg = load()
    tasks = Tasks(cfg['navigation'], interaction=cfg['interaction'])
    engine = tasks.engine
    goal = (12., 0., .37)
    position = np.zeros(2)
    yaw = 0.
    command = np.zeros(3)
    seen = set()
    rays = np.linspace(-np.pi, np.pi, 720, endpoint=False)
    directions = np.column_stack((np.cos(rays), np.sin(rays)))
    for step in range(450):
        axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        position += axes @ command[:2] * .12
        yaw += command[2] * .12
        # Parallel corridor walls and shorter rays on actual floor reveal new
        # space only as the synthetic robot follows the commands it received.
        side = directions[:, 1]
        distance = np.where(side > 0, 1.5-position[1], 1.5+position[1]) / np.maximum(abs(side), 1.e-8)
        span = np.minimum(distance, 4.)
        tips = position + directions*span[:, None]
        points = np.c_[tips, np.where(distance <= 4., .45, .01)]
        sample = packet(step, position, points, yaw, command)
        if step == 0:
            tasks.observe_only(sample, sample.captured_at)
            tasks.check_navigation_goal(goal)
            tasks.start('navigate', goal, sample.captured_at)
            assert not engine._inside_bounds(goal)
        command = tasks.update(sample, sample.captured_at)
        seen.add(engine.decision.get('kind'))
        if tasks.result:
            break
    assert tasks.result and tasks.result['reason'] == 'goal_reached_and_stopped', (position, engine.decision)
    assert seen >= {'explore', 'navigate'} and engine.goal == goal
    assert engine.planner.limits[0][1] > goal[0] and not engine.stroke_dispatched
