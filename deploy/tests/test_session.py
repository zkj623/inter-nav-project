"""Single-owner map feed, bounded loss accounting, and real entrypoint integration."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import requests

from deploy.app.config import load, REPO
from deploy.app.demo import DemoSensors
from deploy.app.session import Session, SessionClient, decode_packet
from deploy.app.tasks import Tasks
from deploy.recording.replay import snapshots
from deploy.visualization.scene import SceneCapture, render_map, display_points
from grutopia_extension.interactive_navigation.mapping import VoxelPointCloudMap, MappingConfig


def wait_until(callback, timeout=8):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        result = callback()
        if result:
            return result
        time.sleep(.05)
    raise AssertionError('condition did not become true')


def accept_scan(tasks, snapshot):
    """Advance the map's 10 Hz test clock independently of renderer latency."""
    tasks.update(snapshot, max(snapshot.captured_at, tasks.engine.layers.last_local + .101))


@pytest.fixture
def session():
    obj = Session(load(), REPO, port=0, demo=True, frame_limit=2, event_limit=3)
    try:
        yield obj
    finally:
        obj.close({'completed': True}, grace=0)


def test_scene_uses_actual_masks_and_does_not_modify_planner(session):
    tasks = Tasks(load()['navigation'])
    snapshot = DemoSensors(session).latest()
    tasks.update(snapshot, snapshot.captured_at)
    layers = tasks.engine.layers
    revision = layers.local_revision
    scene = SceneCapture().capture(snapshot, tasks)
    assert scene['ready']
    np.testing.assert_array_equal(scene['observed'], layers.observed)
    np.testing.assert_array_equal(scene['occupied'], layers.local_occupied)
    assert layers.local_revision == revision
    layers.observed[:] = False
    assert scene['observed'].any()  # detached copy, not a moving rendering target
    image = render_map(scene)
    assert image.shape == (720, 1280, 3)


def test_view_controls_reach_the_owner_and_stop_supersedes_other_intent(session):
    from deploy.visualization.server import make_server

    client = SessionClient(session.url)
    viewer = make_server(client, 0)
    thread = threading.Thread(target=viewer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{viewer.server_port}/api/operator'
    identity = session.info['session_id']

    def post(action, *, headers=None, **fields):
        return requests.post(url, json={'session_id': identity, 'action': action, **fields},
                             headers=headers, timeout=2).status_code

    try:
        assert post('stop') == 403
        assert post('q') == 403
        session.info['mode'] = 'live_motion_enabled'
        session.set_status('paused', 'navigate', 'stopped')
        assert post('navigate', revision=0, xy=[1, 2]) == 409  # No calibrated map.
        session.map = dict(ready=True, frame='experiment', projection=dict(x_limits=[-3, 3], y_limits=[-4, 4]))
        session.map_at = time.monotonic()
        assert post('navigate', revision=0, xy=[0, 5]) == 400
        assert post('navigate', revision=0, xy=[1, 2], headers={'Origin': 'http://elsewhere'}) == 403
        assert post('navigate', revision=0, xy=[1, 2]) == 202
        assert session.take_operator(None) == ('navigate', '1,2')
        assert post('r', revision=0) == 409
        assert post('r', revision=1) == 202
        assert session.take_operator(None) == ('r', None)
        session.set_status('active', 'navigate', 'active')
        assert post('r', revision=2) == 409
        session.map_at = time.monotonic()
        assert post('navigate', revision=2, xy=[-1, 1]) == 202
        session.heartbeat -= 3
        session.map_at -= 3
        assert post('stop', session_id='previous-session') == 409
        assert post('stop') == 202
        assert session.take_operator(('navigate', '1,1')) == ('stop', None)
        assert session.take_operator(None) is None
        assert post('navigate', revision=2, xy=[0, 0]) == 409
        session.set_status('observe', 'observe', 'stopped')
        assert post('navigate', revision=session.operator_revision, xy=[0, 0]) == 409
        assert post('q', session_id='previous-session') == 409
        assert post('stop') == 202
        assert post('q') == 202
        assert post('stop') == 409  # A later stop cannot replace an accepted quit.
        assert post('q') == 202
        assert session.take_operator(('navigate', '1,1')) == ('q', None)
        assert session.take_operator(None) is None
        assert not session.display()['operator_enabled']
    finally:
        viewer.shutdown()
        viewer.server_close()
        thread.join(timeout=2)
        client.close()


def test_unverified_geometry_does_not_invent_map(session):
    tasks = Tasks(load()['navigation'])
    snapshot = DemoSensors(session).latest()
    snapshot.geometry_calibrated = False
    tasks.update(snapshot, snapshot.captured_at)
    session.update(snapshot, tasks, 'disabled')
    wait_until(lambda: session.frame_id)
    data = session.display()
    assert not data['map']['ready']
    assert data['cloud']['kind'] == '当前原始点云（未建图）'
    assert data['status']['motion'] == 'disabled'
    frame = session.batch(0, 0)['frames'][-1]
    assert 'cloud' not in frame['visual']
    restored, _ = decode_packet(frame['packet'])
    np.testing.assert_array_equal(restored.observation['sensors']['lidar']['pointcloud'],
                                  snapshot.observation['sensors']['lidar']['pointcloud'])


def test_window_result_reaches_view_and_record_without_waiting_for_the_map(session):
    stamp = time.monotonic()-.5
    session.event('box_window_result', scan_id=8, captured_at=stamp,
                  detections=[dict(valid=True, captured_at=stamp, expires_at=stamp+.25)])
    live = requests.get(session.url+'/api/frame', timeout=2).json()['box_window']
    light = requests.get(session.url+'/api/box', timeout=2).json()
    assert light['session_id'] == session.info['session_id'] and 'map' not in light and 'cloud' not in light
    assert light['box_window']['detections'] == live['detections'] and light['box_window']['as_of'] >= live['as_of']
    assert live['as_of'] > live['detections'][0]['expires_at']  # a delayed result is visibly expired
    assert live['scan_id'] == 8 and session.frame_id == 0
    events = session.batch(0, 0)['events']
    assert events[-1]['event'] == 'box_window_result' and events[-1]['captured_at'] == stamp
    session.event('box_window_result', detections=[], error='scan unavailable')
    assert session.display()['box_window']['detections'] == []


def test_map_remembers_only_confirmed_poses_across_perception_generations(session):
    stamp = time.monotonic()
    row = dict(object_id='box-1', track_id='1:box-1:1', valid=True, center=[1., .5, .15],
               dimensions_m=[.3, .8, .3], long_axis_rad=1.1, captured_at=stamp, expires_at=stamp+.25)
    session.event('box_window_result', session_id=1, frame='experiment', detections=[row])
    session.event('box_window_result', session_id=1, detections=[dict(object_id='box-1', valid=False)])
    window = session.display()['box_window']
    assert window['last_seen']['box-1'] == row and 'center' not in window['detections'][0]
    session.event('box_window_result', session_id=2, detections=[])
    assert session.display()['box_window']['last_seen'] == {'box-1': row}


def test_packets_keep_raw_observations_and_count_evicted_frames(session):
    tasks = Tasks(load()['navigation'])
    source = DemoSensors(session)
    for i in range(4):
        snapshot = source.latest()
        accept_scan(tasks, snapshot)
        session.last_publish = float('-inf')
        session.update(snapshot, tasks, 'disabled')
        wait_until(lambda: session.frame_id == i+1)
        session.event('test', i=i)
    batch = session.batch(0, 0)
    assert batch['frame_gap'] == 2 and batch['event_gap'] == 2
    restored, scene = decode_packet(batch['frames'][-1]['packet'])
    raw, _ = decode_packet(batch['observations'][-1]['packet'])
    input_points = snapshot.observation['sensors']['lidar']['pointcloud']
    np.testing.assert_array_equal(raw.observation['sensors']['lidar']['pointcloud'], input_points)
    assert tasks.engine.world_boundary is None
    np.testing.assert_array_equal(restored.observation['sensors']['lidar']['pointcloud'], input_points)
    assert restored.geometry_calibrated and scene['ready']
    # Record clients get the exact numeric cloud once; browser clients still
    # receive the display points. Removing duplicate JSON must lose no data.
    assert 'cloud' not in batch['frames'][-1]['visual']
    np.testing.assert_array_equal(np.round(scene['points'].astype(float), 3),
                                  session.display()['cloud']['points'])
    assert session.display()['session_id'] == batch['info']['session_id']
    assert requests.post(session.url+'/api/record').status_code == 405
    assert requests.get(session.url+'/api/record?frame=-1').status_code == 400


def test_raw_observations_survive_display_failure_and_report_ring_gaps(session):
    original = DemoSensors(session).latest()
    session.render_failure = 'synthetic stalled renderer'
    for index in range(36):
        snapshot = replace(original, sequence=index, captured_at=original.captured_at+index*.1)
        session.record_observation(snapshot)
    batch = session.batch(0, 0, 0)
    assert not batch['frames'] and batch['observation_gap'] == 4
    assert len(batch['observations']) == 32
    restored, scene = decode_packet(batch['observations'][-1]['packet'])
    assert restored.sequence == 35 and scene is None
    assert restored.lidar_at == original.lidar_at  # never renew an old scan
    assert session.batch(0, 0, 36)['observations'] == []
    session.record_observation(snapshot)
    session.record_observation(original)
    assert session.observation_id == 36  # main-loop reads cannot duplicate/reorder acquisition


def test_record_and_replay_keep_tracking_when_visuals_are_downsampled(session, tmp_path):
    from deploy.recording.recorder import Recorder
    from deploy.perception.registered_boxes import RegisteredBoxPerception
    from deploy.tests.test_registered_boxes import engine, packet, config
    tracker = engine()
    writer = Recorder(tmp_path, load(), 'synthetic_tracking', REPO)
    try:
        for index in range(1, 9):
            source_at = 10.+index*.1
            snapshot = replace(packet(index, source_at), captured_at=source_at+.08)
            tracker.update(snapshot, snapshot.captured_at)
            session.record_observation(snapshot)
        # Only 5 Hz would expire B1 after its third delivered frame. No visual
        # frames are needed to transfer all eight 10 Hz source observations.
        batch = session.batch(0, 0)
        assert len(batch['observations']) == 8 and not batch['frames']
        for item in batch['observations']:
            snapshot, _ = decode_packet(item['packet'])
            writer.observation(snapshot)
        writer.close({'completed': True})
        replay = RegisteredBoxPerception(config(), synchronous=True)
        try:
            for index, snapshot in enumerate(snapshots(writer.directory)):
                boxes, evidence = replay.update(snapshot, snapshot.captured_at)
                if index:
                    assert len(boxes) == 1
                    assert evidence.permission('B1', snapshot.captured_at) is not None
        finally:
            replay.close()
    finally:
        tracker.close()


def test_display_does_not_compress_recording_and_keeps_true_map_age(session, monkeypatch):
    import deploy.app.session as module
    calls = []
    original = module.encode_packet
    def encode(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(module, 'encode_packet', encode)
    tasks = Tasks(load()['navigation'])
    snapshot = DemoSensors(session).latest()
    tasks.update(snapshot, snapshot.captured_at)
    tasks.last_mapping_at = time.monotonic()-2
    session.update(snapshot, tasks, 'disabled')
    wait_until(lambda: session.frame_id)
    display = session.display()
    assert not calls
    assert display['map']['stale'] and not display['cloud']['stale']
    assert display['map']['age'] >= 2
    assert display['performance']['encode_ms'] >= 0 and display['fps'] == 5
    batch = session.batch(0, 0)
    assert len(calls) == 2 and 'packet' in batch['frames'][0]  # raw observation + visual evidence
    assert not any(k.startswith('_') for k in batch['frames'][0])
    session.batch(0, 0)
    assert len(calls) == 2  # both compressed packets reused by another recorder


def test_recorders_share_compression_without_blocking_display(session, monkeypatch):
    import deploy.app.session as module
    tasks = Tasks(load()['navigation'])
    snapshot = DemoSensors(session).latest()
    tasks.update(snapshot, snapshot.captured_at)
    session.update(snapshot, tasks, 'disabled')
    wait_until(lambda: session.frame_id)
    started, release = threading.Event(), threading.Event()
    calls = []
    original = module.encode_packet

    def slow_encode(*args):
        calls.append(1)
        started.set()
        assert release.wait(3)
        return original(*args)

    monkeypatch.setattr(module, 'encode_packet', slow_encode)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(session.batch, 0, 0)
        try:
            assert started.wait(1)
            second = pool.submit(session.batch, 0, 0)
            # A slow recorder cannot hold the map/view publication lock.
            assert pool.submit(session.display).result(timeout=1)['sequence'] == 1
        finally:
            release.set()
        assert first.result(timeout=3)['frames'] == second.result(timeout=3)['frames']
    assert len(calls) == 2


@pytest.mark.parametrize('extra_queued', [False, True])
def test_shutdown_freezes_final_cursors_even_if_renderer_finishes_late(monkeypatch, extra_queued):
    import deploy.app.session as module
    session = Session(load(), REPO, port=0, demo=True)
    started, release = threading.Event(), threading.Event()
    original = session._publish_frame

    def slow_publish(result):
        started.set()
        assert release.wait(3)
        return original(result)

    monkeypatch.setattr(session, '_publish_frame', slow_publish)
    try:
        tasks = Tasks(load()['navigation'])
        snapshot = DemoSensors(session).latest()
        tasks.update(snapshot, snapshot.captured_at)
        session.update(snapshot, tasks, 'disabled')
        assert started.wait(1)
        if extra_queued:
            session.last_publish = float('-inf')
            session.update(snapshot, tasks, 'disabled')
        session.close({'completed': True}, grace=0, drain_timeout=.01)
        final = session.batch(0, 0)
        assert not final['summary']['telemetry_complete']
        assert not final['summary']['completed']
        assert final['summary']['final_frame_id'] == 0
        assert final['summary']['final_observation_id'] == 1
        assert final['summary']['final_event_id'] == final['events'][-1]['event_id']
        assert final['producer_dropped'] == 1 + int(extra_queued)
        release.set()
        session.worker.join(timeout=2)
        assert not session.worker.is_alive()
        # No late frame/event may appear after record.py has accepted the summary.
        session.event('late_event')
        session.update(snapshot, tasks, 'disabled')
        assert session.batch(0, 0) == final
    finally:
        release.set()
        session.close({'completed': False}, grace=0)
        session.worker.join(timeout=2)


def test_motion_test_records_events_without_fabricating_sensor_frames(session, tmp_path):
    session.info['mode'] = 'motion_test'
    session.set_status('ready', 'motion_test', 'stopped')
    session.event('acceptance_step', phase='ready')
    display = session.display()
    assert display['status']['mode'] == 'motion_test'
    assert not display['map']['ready'] and display['cloud'] is None
    process = subprocess.Popen([sys.executable, str(REPO/'deploy/record.py'), '--source', session.url,
                                '--output', str(tmp_path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_until(lambda: list(tmp_path.glob('*/session.json')))
        session.close({'completed': True}, grace=.8)
        output, _ = process.communicate(timeout=5)
        assert process.returncode == 0, output
        summary = json.loads(next(tmp_path.glob('*/run_summary.json')).read_text())
        assert summary['recording_complete']
        assert summary['last_frame'] == summary['observation_count'] == 0
        assert summary['last_event'] == summary['run_summary']['final_event_id']
        assert not session.set_status('active', 'motion_test', 'moving')
    finally:
        if process.poll() is None:
            process.terminate()
            process.communicate(timeout=5)


def test_display_sampling_uses_original_public_mapping_api():
    voxels = VoxelPointCloudMap(MappingConfig(voxel_size=.01))
    points = np.column_stack((np.arange(100)/10, np.zeros(100), np.ones(100)))
    voxels.update(points, 1, 'lidar')
    assert len(voxels.points()) == 100
    displayed = display_points(voxels, limit=7)
    assert 1 <= len(displayed) <= 7
    original = voxels.points().copy()
    displayed[:] = 0
    np.testing.assert_array_equal(voxels.points(), original)
    assert display_points(VoxelPointCloudMap(MappingConfig())).shape == (0, 3)
    with pytest.raises(ValueError):
        display_points(voxels, limit=0)


def test_display_sampling_does_not_replace_history_when_count_crosses_budget():
    voxels = VoxelPointCloudMap(MappingConfig(voxel_size=.01))
    voxels.update(np.column_stack((np.arange(20)/10, np.zeros(20), np.ones(20))), 1, 'lidar')
    before = display_points(voxels, limit=10)
    voxels.update(np.array([[5., 0., 1.]]), 2, 'lidar')
    after = display_points(voxels, limit=10)
    # Only the new voxel can replace one sampled old voxel, not a global stride change.
    retained = sum(np.any(np.all(after == p, axis=1)) for p in before)
    assert retained >= 9


def test_session_cloud_keeps_display_history_independent_of_live_occupancy(session):
    tasks = Tasks(load()['navigation'])
    source = DemoSensors(session)
    old = [1.05, .05, .25]
    unseen = [1.05, -.95, .25]
    outside = [1.05, 1.05, .25]
    farther = [3.05, .05, .25]
    for i, points in enumerate(([old, unseen, outside], [farther], [farther], [farther])):
        snapshot = source.latest()
        snapshot.observation['sensors']['lidar'].update(
            position=np.array([.05, .05, .55]), pointcloud=np.asarray(points), physics_step=i)
        accept_scan(tasks, snapshot)
        session.last_publish = float('-inf')
        session.update(snapshot, tasks, 'disabled')
        wait_until(lambda: session.frame_id == i+1)
    displayed = np.asarray(session.display()['cloud']['points'])
    assert session.display()['cloud']['accumulated']
    assert np.any(np.linalg.norm(displayed-old, axis=1) < .01)
    assert session.display()['cloud']['role'] == 'display_history_only'
    for kept in (unseen, farther, outside):
        assert np.any(np.linalg.norm(displayed-kept, axis=1) < .01)
    # Re-reading from another viewer does not mutate or reset the shared map.
    np.testing.assert_array_equal(session.display()['cloud']['points'], displayed)


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def test_real_run_view_record_entrypoints_and_replay(tmp_path):
    source_port, view_port = free_port(), free_port()
    source = f'http://127.0.0.1:{source_port}'
    processes = []

    def start(name, *args):
        process = subprocess.Popen([sys.executable, str(REPO/'deploy'/name), *args], cwd=tmp_path,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        processes.append(process)
        return process

    def frame():
        try:
            response = requests.get(f'http://127.0.0.1:{view_port}/api/frame', timeout=.5)
            if response.status_code == 200 and response.json().get('map', {}).get('ready'):
                return response.json()
        except requests.RequestException:
            pass

    try:
        recorder = start('record.py', '--source', source, '--output', str(tmp_path/'recordings'))
        run = start('run.py', '--demo', '--session-port', str(source_port))
        viewer = start('view.py', '--source', source, '--port', str(view_port))
        data = wait_until(frame, 15)
        assert data['demo'] and data['map']['ready'] and data['rgb']['jpeg']
        assert data['cloud']['kind'] == '累计建图点云'
        assert data['cloud']['frame'] == data['map']['frame'] == 'experiment'
        wait_until(lambda: list((tmp_path/'recordings').glob('*/observations/*.npz')))
        # Closing the viewer is independent of navigation and recording.
        viewer.send_signal(signal.SIGINT)
        output, _ = viewer.communicate(timeout=5)
        assert viewer.returncode == 0, output
        assert run.poll() is None and recorder.poll() is None
        run.send_signal(signal.SIGINT)
        output, _ = run.communicate(timeout=10)
        assert run.returncode == 0, output
        output, _ = recorder.communicate(timeout=10)
        assert recorder.returncode == 0, output
        directory = next((tmp_path/'recordings').iterdir())
        summary = json.loads((directory/'run_summary.json').read_text())
        assert summary['run_final_received'] and summary['session_id'] == data['session_id']
        assert summary['missing_frames'] == summary['missing_events'] == 0
        assert summary['missing_observations'] == 0
        assert summary['observation_source'] == 'acquisition'
        assert summary['last_observation'] == summary['run_summary']['final_observation_id']
        assert summary['run_summary']['telemetry_complete']
        assert summary['last_frame'] == summary['run_summary']['final_frame_id']
        assert summary['last_event'] == summary['run_summary']['final_event_id']
        assert list(directory.glob('frames/*.jpg')) and list(directory.glob('frames/*.png'))
        recorded = list(snapshots(directory))
        assert len(recorded) == summary['last_observation']
        assert len(recorded) > summary['last_frame']
        assert recorded and all(s.planning_frame == 'experiment' for s in recorded)
        assert recorded[0].coordinate_transform['source_frame'] == 'demo_odom'
        assert summary['run_summary']['coordinate_transform'] == recorded[0].coordinate_transform
        replay = subprocess.run([sys.executable, str(REPO/'deploy/run.py'), '--replay', str(directory),
                                 '--output', str(tmp_path/'replay')], capture_output=True, text=True, timeout=15)
        assert replay.returncode == 0, replay.stdout+replay.stderr
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate(timeout=5)


@pytest.mark.parametrize('action', ['operator_stop', 'new_session'])
def test_record_stops_without_affecting_live_session(session, tmp_path, action):
    tasks = Tasks(load()['navigation'])
    snapshot = DemoSensors(session).latest()
    tasks.update(snapshot, snapshot.captured_at)
    session.update(snapshot, tasks, 'disabled')
    wait_until(lambda: session.frame_id)
    process = subprocess.Popen([sys.executable, str(REPO/'deploy/record.py'), '--source', session.url,
                                '--output', str(tmp_path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_until(lambda: list(tmp_path.glob('*/observations/*.npz')))
        if action == 'operator_stop':
            process.send_signal(signal.SIGINT)
        else:
            # Simulate replacing the source with a new run under the same URL.
            with session.lock:
                session.info = dict(session.info, session_id='another_run')
        output, _ = process.communicate(timeout=5)
        assert process.returncode == (0 if action == 'operator_stop' else 2), output
        assert session.summary is None
        assert requests.get(session.url+'/api/frame').status_code == 200
        summary = json.loads(next(tmp_path.glob('*/run_summary.json')).read_text())
        assert not summary['run_final_received'] and not summary['recording_complete']
        assert summary['reason'] == ('operator_stop' if action == 'operator_stop' else 'record_error')
    finally:
        if process.poll() is None:
            process.terminate()
            process.communicate(timeout=5)


def test_demo_refuses_motion_before_initializing_hardware():
    result = subprocess.run([sys.executable, str(REPO/'deploy/run.py'), '--demo', '--allow-motion'], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'not allowed with argument --demo' in result.stderr


def test_moving_scans_keep_history_in_world_frame_and_session(session):
    tasks = Tasks(load()['navigation'])
    source = DemoSensors(session)
    regions = [np.array([[1., 0., .25], [1., .2, .25]]),
               np.array([[5., 0., .25], [5., .2, .25]])]
    for i, points in enumerate(regions):
        snapshot = source.latest()
        snapshot.observation['position'] = np.array([i*4., 0., .3])
        snapshot.observation['sensors']['lidar']['position'] = np.array([i*4., 0., .4])
        snapshot.observation['sensors']['lidar']['pointcloud'] = points
        accept_scan(tasks, snapshot)
        session.last_publish = float('-inf')
        session.update(snapshot, tasks, 'disabled')
        wait_until(lambda: session.frame_id == i+1)
    displayed = np.asarray(session.display()['cloud']['points'])
    for point in np.concatenate(regions):
        assert np.min(np.linalg.norm(displayed-point, axis=1)) < .01
    assert session.display()['cloud']['count'] == 4
    # A new view capture and switching tasks both keep the same accumulated map.
    tasks.start('navigate', (3.5, 0., .3), snapshot.captured_at)
    assert 'points' not in SceneCapture().capture(snapshot, tasks)
    np.testing.assert_allclose(session.display()['cloud']['points'], displayed)


def test_cloud_export_fits_old_and_new_distant_regions():
    from deploy.visualization.cloud_image import render_cloud
    points = np.array([[-100., 0., .5], [100., 0., .5]])
    image = render_cloud(points, [100., 0., .3])
    background = image[0, 0]
    rows, cols = np.where(np.any(image != background, axis=2))
    assert cols.min() > 0 and cols.max() < 719
    assert cols.max()-cols.min() > 500  # both regions, not only robot surroundings
    assert rows.min() > 0 and rows.max() < 719
