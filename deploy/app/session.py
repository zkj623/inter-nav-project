"""run.py publishes the experiment feed and consumes operator intent on its control loop."""
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import io
import json
import multiprocessing as mp
import queue
import threading
import time
from urllib.parse import urlsplit, parse_qs
from uuid import uuid4

import numpy as np
import requests

from deploy.recording.recorder import pack, unpack, json_value, provenance
from deploy.robot.observation import Snapshot
from deploy.app.operator_input import OperatorError, handle_operator_post, parse_operator
from deploy.perception.box_memory import BoxMapMemory
from deploy.visualization.scene import SceneCapture
from deploy.visualization.worker import process_frames
from deploy.visualization.sources import LatestFrames, jpeg_from_bgr


def encode_packet(snapshot, scene):
    arrays = {}
    metadata = pack({'snapshot': asdict(snapshot), 'scene': scene}, arrays)
    output = io.BytesIO()
    np.savez_compressed(output, **arrays)
    return {'metadata': metadata, 'npz': base64.b64encode(output.getvalue()).decode()}


def decode_packet(packet):
    with np.load(io.BytesIO(base64.b64decode(packet['npz'], validate=True)), allow_pickle=False) as arrays:
        data = unpack(packet['metadata'], arrays)
    return Snapshot(**data['snapshot']), data['scene']


def encode_display(payload, cloud_json):
    """Keep the renderer's immutable point array out of HTTP JSON encoding."""
    def encode(value):
        return json.dumps(value, default=json_value, allow_nan=False, separators=(',', ':')).encode()

    cloud = payload.get('cloud')
    if cloud is None or cloud_json is None:
        return encode(payload)
    dynamic = encode({key: cloud[key] for key in ('age', 'stale')})
    current_cloud = cloud_json[:-1] + b',' + dynamic[1:]
    rest = encode({key: value for key, value in payload.items() if key != 'cloud'})
    return rest[:-1] + b',"cloud":' + current_cloud + b'}'


class _RecordedPacket:
    """One lazy compression per immutable packet, outside the producer lock."""
    def __init__(self, snapshot, scene=None):
        self.snapshot, self.scene = snapshot, scene
        self._packet = None
        self._lock = threading.Lock()

    def encode(self):
        with self._lock:
            if self._packet is None:
                self._packet = encode_packet(self.snapshot, self.scene)
            return self._packet


class _RecordedFrame(_RecordedPacket):
    def __init__(self, frame_id, snapshot, scene, visual, mapping):
        super().__init__(snapshot, scene)
        self.frame_id = frame_id
        # The numeric packet already contains the measured and display clouds.
        # Re-encoding their Python float lists in each record batch holds the
        # GIL and can stall navigation; only /api/frame needs browser points.
        self.visual = {key: value for key, value in visual.items() if key != 'cloud'}
        self.mapping = mapping

    def payload(self):
        # Compression never holds Session.lock or blocks display publication.
        return {'frame_id': self.frame_id, 'packet': self.encode(),
                'visual': self.visual, 'map': self.mapping}


class Session:
    def __init__(self, config, repo, port=8765, demo=False, mode='live_observe_only', frame_limit=4, event_limit=4096,
                 separate_cloud=True, observation_limit=32):
        # Keep separate_cloud in the call signature for existing session producers.
        self.info = {'session_id': uuid4().hex, 'started_at': datetime.now(timezone.utc).isoformat(),
                     'config': config, 'provenance': provenance(repo), 'mode': mode, 'demo': demo,
                     'separate_cloud': True, 'recording_version': 2}
        self.lock = threading.Lock()
        self.frames = LatestFrames(stale_after=1., demo=demo)
        self.cloud_json = None
        self.point_height = config['navigation']['mapping'].get('point_height')
        self.capture = SceneCapture()
        context = mp.get_context('spawn')
        self.pending = context.Queue(maxsize=4)
        self.rendered, output = context.Pipe(duplex=False)
        self.renderer = context.Process(target=process_frames,
                                        args=(self.pending, output, config['navigation']['mapping'], True),
                                        name='go2-visualization', daemon=True)
        self.last_scan = None
        self.cloud_input_dropped = 0
        self.render_failure = None
        self.frames_ring, self.events_ring = deque(maxlen=frame_limit), deque(maxlen=event_limit)
        self.frame_id = self.event_id = self.dropped = 0
        self.observations_ring = deque(maxlen=observation_limit)
        self.observation_id = 0
        self.last_observation_at = float('-inf')
        self.unpublished_frames = 0
        self.last_publish = float('-inf')
        self.publish_interval = .2
        self.input_times = None
        self.published_at = None
        self.publish_times = deque(maxlen=30)
        self.timings = {}
        self.map = {'ready': False, 'reason': '等待 run.py 的有效观测和标定'}
        self.map_at = None
        self.box_window = None
        self.box_memory = BoxMapMemory()
        self.status = {'state': 'starting', 'motion': 'disabled', 'mode': 'observe'}
        self.pending_operator = None
        self.exit_requested = False
        self.operator_revision = 0
        self.heartbeat = time.monotonic()
        self.summary = None
        self.closing = False
        self.publication_closed = False
        self.server = self._server(port)  # Bind BEFORE ROS/SDK/motion startup.
        try:
            self.renderer.start()
            output.close()  # One writer: child death must deliver EOF to the collector.
            if not self.rendered.poll(10.):
                raise RuntimeError('Visualization process did not initialize')
            ready = self.rendered.recv()
            if not ready.get('ready'):
                raise RuntimeError(f'Visualization startup failed: {ready}')
        except BaseException:
            output.close()
            self._stop_renderer()
            self.server.server_close()
            self._close_channels()
            raise
        self.worker = threading.Thread(target=self._collect_frames, daemon=True)
        self.http = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .1}, daemon=True)
        self.worker.start()
        self.http.start()
        self.event('session_started', session_id=self.info['session_id'])

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server.server_port}'

    def event(self, kind, **details):
        # Events contain only small metadata, never point/image arrays.
        item = json.loads(json.dumps({'event': kind, 'at': time.monotonic(), **details}, default=json_value, allow_nan=False))
        with self.lock:
            if self.summary is None:
                self._append_event(item)
                if kind == 'box_window_result' or (kind == 'perception_result' and details.get('geometry_source') == 'window_two_faces'):
                    self.box_window = item
                    self.box_memory.observe({'geometry_source': 'window_two_faces', **item}, item['at'])
                elif kind == 'perception_result':
                    self.box_memory.observe(item, item['at'])

    def _append_event(self, item):
        # Caller holds Session.lock, including the atomic final event/summary.
        self.event_id += 1
        self.events_ring.append(dict(item, event_id=self.event_id))

    def set_status(self, state, mode, motion, *, error=None, map_ready=False, result=None):
        """Publish activity independently of mapping, including motion acceptance."""
        with self.lock:
            if self.closing:
                return False
            self.heartbeat = time.monotonic()
            self.status = {'state': state, 'mode': mode, 'motion': motion, 'error': error,
                           'map_ready': map_ready, 'result': result}
        return True

    def update(self, snapshot, tasks, motion, error=None, *, decision_duration_s=None, record_observation=True):
        if not self.set_status(tasks.state, tasks.mode, motion, error=error,
                               map_ready=tasks.map_ready, result=tasks.result):
            return
        now = time.monotonic()
        with self.lock:
            if self.closing:
                return
        if snapshot is None:
            return
        # Live acquisition already published this packet. Keep standalone
        # session producers supported without recording duplicates/older reads.
        if record_observation:
            self.record_observation(snapshot)
            # Live acquisition already cropped its copy in experiment coordinates.
            snapshot = snapshot.navigation_view(self.point_height)
        lidar = snapshot.observation['sensors']['lidar']
        scan = None
        if (snapshot.geometry_calibrated
                and lidar['physics_step'] == tasks.last_lidar and lidar['physics_step'] != self.last_scan):
            self.last_scan = lidar['physics_step']
            scan = dict(lidar, captured_at=snapshot.lidar_at, step=snapshot.sequence)
            measured = getattr(lidar, 'measured_points', None)
            if measured is not None:
                scan.update(pointcloud=measured, measured_returns_only=True)
        publish = now-self.last_publish >= self.publish_interval
        if not publish and scan is None:
            return
        try:
            # Copy the mutable navigation map on its owner; 3D work stays in
            # the display process. Every accepted scan is offered, not just 5 Hz frames.
            scene = self.capture.capture(snapshot, tasks) if publish else None
            if publish:
                self.last_publish = now
                scene['status'] = dict(self.status)
                scene['decision_duration_s'] = decision_duration_s
            captured = time.monotonic()
            packet = dict(scan=scan, snapshot=snapshot if publish else None, scene=scene,
                          queued_at=captured, capture_ms=(captured-now)*1000)
            with self.lock:
                if not self.closing:
                    if self.render_failure:
                        self._discard(packet)
                        return
                    try:
                        self.pending.put_nowait(packet)
                    except queue.Full:
                        # Even get_nowait can wait for a partially serialized
                        # pipe payload. Only the display process consumes this
                        # bounded queue; navigation never drains it to make room.
                        self._discard(packet)
                        return
                    self.unpublished_frames += int(publish)
        except Exception as exc:
            with self.lock:
                if not self.publication_closed:
                    self.frames.error('session', exc)
                    self.dropped += int(publish)
                    self.cloud_input_dropped += int(scan is not None)

    def _discard(self, packet):
        # Caller holds the session lock. Scan loss and published-frame loss
        # have separate meanings for a recorded experiment.
        frame = packet['scene'] is not None
        self.dropped += int(frame)
        self.cloud_input_dropped += int(packet['scan'] is not None)

    def record_observation(self, snapshot):
        """Accept source observations independently of map/display processing.

        The source transfers an immutable snapshot. No compression, rendering
        or disk I/O runs on its thread. Cursor gaps expose bounded-ring loss.
        """
        with self.lock:
            if self.closing or snapshot.captured_at <= self.last_observation_at:
                return
            self.last_observation_at = snapshot.captured_at
            self.input_times = (snapshot.pose_at, snapshot.lidar_at)
            self.observation_id += 1
            self.observations_ring.append((self.observation_id, _RecordedPacket(snapshot)))

    def rgb(self, rgba, captured_at=None, source='ROS RGB'):
        payload = {'jpeg': jpeg_from_bgr(rgba[..., :3][..., ::-1]),
                   'source': source, 'stamp': captured_at, 'source_age': None,
                   'timestamp_basis': 'monotonic_capture_estimate'}
        with self.lock:
            if not self.publication_closed:
                self.frames.put('rgb', payload, captured_at)

    def _collect_frames(self):
        while not self.publication_closed:
            try:
                if not self.rendered.poll(.1):
                    continue
                result = self.rendered.recv()
            except (EOFError, OSError) as error:
                if not self.publication_closed:
                    self.render_failure = f'Visualization process disconnected: {type(error).__name__}'
                    self.frames.error('session', self.render_failure)
                    self.event('visualization_error', reason=self.render_failure)
                return
            if result is None:
                return
            if 'error' in result:
                with self.lock:
                    if self.publication_closed:
                        return
                    self.dropped += int(result['frame_dropped'])
                    self.unpublished_frames -= int(result['frame_dropped'])
                    self.cloud_input_dropped += int(result['cloud_failed'])
                    self.frames.error('session', result['error'])
                self.event('visualization_error', reason=result['error'])
                continue
            try:
                self._publish_frame(result)
            except Exception as error:
                if not self.publication_closed:
                    self.render_failure = f'Visualization publication failed: {error}'
                    self.frames.error('session', self.render_failure)
                    self.event('visualization_error', reason=self.render_failure)
                return

    def _publish_frame(self, result):
        snapshot, scene = result['snapshot'], result['scene']
        with self.lock:
            if self.publication_closed:
                return
            self.frames.put('cloud', result['cloud'], result['cloud']['stamp'])
            self.cloud_json = result.get('cloud_json')
            self.frames.put('pose', result['pose'], snapshot.pose_at)
            if result['rgb'] is not None:
                self.frames.put('rgb', result['rgb'], snapshot.camera_at)
            self.map, self.map_at = result['map'], scene['updated_at'] if scene['ready'] else snapshot.lidar_at
            self.published_at = time.monotonic()
            self.publish_times.append(self.published_at)
            self.timings = dict(result['timings'], delivery_ms=(self.published_at-result['finished_at'])*1000)
            scene['performance'] = dict(self.timings)
            scene['cloud_input_dropped'] = self.cloud_input_dropped
            self.unpublished_frames -= 1
            self.frame_id += 1
            self.frames_ring.append(_RecordedFrame(
                self.frame_id, snapshot, scene, self.frames.snapshot(), self.map))
            with self.frames.lock:
                self.frames.errors.pop('session', None)

    def _box_at(self, now):
        # Caller holds the session lock so the latest row and the last known pose agree.
        poses = {key: loc.display for key, loc in self.box_memory.locations(now).items()}
        resets = self.box_memory.reset_times()
        if self.box_window is None and not poses and not resets:
            return None
        result = dict(self.box_window or {'frame': 'experiment', 'detections': []}, as_of=now, last_seen=poses)
        if resets:
            result['detections'] = [row for row in result.get('detections', ())
                                    if row.get('object_id') not in resets or
                                    result.get('window_start_at', -float('inf')) > resets[row['object_id']]]
        return result

    def box_snapshot(self):
        with self.lock:
            now = time.monotonic()
            return dict(session_id=self.info['session_id'], box_window=self._box_at(now),
                        finished=self.summary is not None, session_age=now-self.heartbeat)

    def submit_operator(self, data):
        key, value = parse_operator(data)
        with self.lock:
            now = time.monotonic()
            if self.closing or data['session_id'] != self.info['session_id']:
                raise OperatorError(409, '会话已切换或结束，请刷新')
            if self.info['mode'] != 'live_motion_enabled':
                raise OperatorError(403, '当前会话仅供观察')
            if self.exit_requested:
                if key == 'q':
                    return {'queued': key}
                raise OperatorError(409, '本轮运行正在终止')
            if key in ('navigate', 'r'):
                if data['revision'] != self.operator_revision:
                    raise OperatorError(409, '任务操作已更新，请核对当前状态')
                if self.pending_operator is not None or now - self.heartbeat > 2.:
                    raise OperatorError(409, '主程序正在处理操作或等待更新')
                if key == 'r' and (self.status['state'] != 'paused' or self.status['mode'] != 'navigate'):
                    raise OperatorError(409, '没有可继续的暂停导航任务')
                if key == 'navigate':
                    if (not self.map.get('ready') or self.map.get('frame') != 'experiment'
                            or self.map_at is None or now - self.map_at > 1.):
                        raise OperatorError(409, '请等待实时地图')
                    projection = self.map['projection']
                    if not all(lo <= v <= hi for v, (lo, hi) in zip(data['xy'], (
                            projection['x_limits'], projection['y_limits']))):
                        raise OperatorError(400, '目标超出当前地图')
            if key == 'q':
                self.exit_requested = True
            self.pending_operator = (key, value, now)
            self.operator_revision += 1
            return {'queued': key}

    def take_operator(self, keyboard_operation):
        with self.lock:
            web = self.pending_operator
            self.pending_operator = None
            if keyboard_operation is not None:
                self.operator_revision += 1
            if web is None or (keyboard_operation and keyboard_operation[0] == 'q'):
                return keyboard_operation
            if web[0] in ('stop', 'q'):
                return web[:2]
            if keyboard_operation is not None:
                return keyboard_operation
            if time.monotonic() - web[2] > 2.:
                self._append_event(dict(event='operator_expired', key=web[0], at=time.monotonic()))
                return None
            return web[:2]

    def display(self, *, encoded=False):
        now = time.monotonic()
        with self.lock:
            mapping = dict(self.map, age=None if self.map_at is None else max(0., now-self.map_at),
                           stale=self.map_at is None or now-self.map_at > 1.)
            window = self._box_at(now)
            state = dict(self.status)
            operator_revision = self.operator_revision
            age = now-self.heartbeat
            finished = self.summary is not None
            sequence = self.frame_id
            frames = self.frames.snapshot()
            cloud_json = self.cloud_json
            input_ages = None if self.input_times is None else [now-t for t in self.input_times]
            input_stale = input_ages is None or any(t > self.info['config']['robot']['max_data_age_s'] or t < -.05 for t in input_ages)
            measured_fps = ((len(self.publish_times)-1)/(self.publish_times[-1]-self.publish_times[0])
                            if len(self.publish_times) > 1 else 0.)
            performance = dict(self.timings, display_fps=measured_fps, input_ages_s=input_ages,
                               cloud_input_dropped=self.cloud_input_dropped,
                               input_stale=input_stale,
                               display_age_s=None if self.published_at is None else now-self.published_at)
        payload = dict(frames, session_id=self.info['session_id'], sequence=sequence,
                       map=mapping, status=state, session_age=age, finished=finished, fps=5., performance=performance,
                       cloud_topic=self.info['config']['robot']['lidar_topic'], box_window=window,
                       box_feed=window is not None, operator_revision=operator_revision,
                       operator_enabled=self.info['mode'] == 'live_motion_enabled'
                       and not finished and not self.closing and not self.exit_requested)
        return encode_display(payload, cloud_json) if encoded else payload

    def batch(self, after_frame, after_event, after_observation=0):
        with self.lock:
            oldest_frame = self.frames_ring[0].frame_id if self.frames_ring else self.frame_id+1
            oldest_event = self.events_ring[0]['event_id'] if self.events_ring else self.event_id+1
            oldest_observation = self.observations_ring[0][0] if self.observations_ring else self.observation_id+1
            observations = [(index, packet) for index, packet in self.observations_ring if index > after_observation]
            result = {'info': self.info, 'frames': [p for p in self.frames_ring if p.frame_id > after_frame],
                    'events': [p for p in self.events_ring if p['event_id'] > after_event],
                    'frame_gap': max(0, oldest_frame-after_frame-1),
                    'event_gap': max(0, oldest_event-after_event-1),
                    'observation_gap': max(0, oldest_observation-after_observation-1),
                    'producer_dropped': self.dropped, 'cloud_input_dropped': self.cloud_input_dropped,
                    'summary': self.summary}
        # Recording compression is demand-driven and outside the display lock.
        # An unused recorder must not delay every live visual frame.
        return dict(result, frames=[frame.payload() for frame in result['frames']],
                    observations=[{'observation_id': index, 'packet': packet.encode()} for index, packet in observations])

    def _server(self, port):
        session = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                handle_operator_post(self, session.submit_operator)

            def do_GET(self):
                parsed = urlsplit(self.path)
                try:
                    if parsed.path == '/api/frame':
                        body = session.display(encoded=True)
                    elif parsed.path == '/api/box':
                        body = json.dumps(session.box_snapshot(), allow_nan=False).encode()
                    elif parsed.path == '/api/record':
                        params = parse_qs(parsed.query)
                        frame, event = int(params.get('frame', ['0'])[0]), int(params.get('event', ['0'])[0])
                        observation = int(params.get('observation', ['0'])[0])
                        if min(frame, event, observation) < 0:
                            raise ValueError('negative cursor')
                        payload = session.batch(frame, event, observation)
                        body = json.dumps(payload, default=json_value, allow_nan=False, separators=(',', ':')).encode()
                    else:
                        self.send_error(404)
                        return
                except (ValueError, TypeError):
                    self.send_error(400)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
        server.daemon_threads = True
        return server

    def close(self, summary, grace=2., drain_timeout=3.):
        # Called only AFTER motor shutdown. Drain accepted frames before declaring
        # a final cursor; a timed-out worker must never publish after that boundary.
        with self.lock:
            if self.closing:
                return
            self.closing = True
        deadline = time.monotonic()+drain_timeout
        try:
            self.pending.put(None, timeout=max(0., deadline-time.monotonic()))
        except queue.Full:
            pass
        self.worker.join(timeout=max(0., deadline-time.monotonic()))
        self.renderer.join(timeout=max(0., deadline-time.monotonic()))
        with self.lock:
            drained = (not self.worker.is_alive() and self.renderer.exitcode == 0
                       and self.render_failure is None and self.unpublished_frames == 0)
            self.publication_closed = True
            if not drained:
                self.dropped += self.unpublished_frames
                self.unpublished_frames = 0
                summary = dict(summary, completed=False, telemetry_error='encoder did not finish')
            self.summary = dict(summary, telemetry_complete=drained,
                                cloud_input_dropped=self.cloud_input_dropped,
                                cloud_history_complete=drained and self.cloud_input_dropped == 0,
                                final_observation_id=self.observation_id,
                                final_frame_id=self.frame_id, final_event_id=self.event_id+1)
            self._append_event({'event': 'session_finished', 'at': time.monotonic(), 'summary': self.summary})
        self._stop_renderer()
        self.worker.join(timeout=1)
        self._close_channels()
        # This is a bounded read-only drain window, not a guarantee for disconnected
        # or slow recorders. Their final cursors and gap counts disclose any loss.
        time.sleep(grace)
        self.server.shutdown()
        self.http.join(timeout=1)
        self.server.server_close()

    def _close_channels(self):
        self.pending.cancel_join_thread()
        self.pending.close()
        self.rendered.close()

    def _stop_renderer(self):
        if self.renderer.pid is None:
            return
        if self.renderer.is_alive():
            self.renderer.terminate()
        self.renderer.join(timeout=1)
        if self.renderer.is_alive():
            self.renderer.kill()
            self.renderer.join(timeout=1)


class SessionClient:
    def __init__(self, url='http://127.0.0.1:8765'):
        self.url = url.rstrip('/')
        self.http = requests.Session()
        self.http.trust_env = False

    def get(self, path):
        response = self.http.get(self.url+path, timeout=2.)
        response.raise_for_status()
        return response.json()

    def snapshot(self):
        return self.get('/api/frame')

    def box_snapshot(self):
        return self.get('/api/box')

    def submit_operator(self, data):
        try:
            response = self.http.post(self.url+'/api/operator', json=data, timeout=2., allow_redirects=False)
            payload = response.json()
        except (requests.RequestException, ValueError) as error:
            raise OperatorError(503, '无法联系 run.py，请核对任务状态') from error
        if response.status_code != 202:
            raise OperatorError(response.status_code if 400 <= response.status_code < 600 else 502,
                                payload.get('error', '操作未受理'))
        return payload

    def close(self):
        self.http.close()
