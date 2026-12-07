"""Preview buffers and the SDK camera and battery worker, owned by run.py."""
import base64
import multiprocessing as mp
import queue
import threading
import time

import cv2
import numpy as np



def jpeg_from_bgr(image):
    if image is None or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError('Expected a decoded colour image')
    h, w = image.shape[:2]
    scale = min(1., 960 / w, 540 / h)
    if scale < 1:
        image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError('JPEG encode failed')
    return base64.b64encode(encoded).decode('ascii')


class LatestFrames:
    """One immutable payload per stream; old data remains visible but is marked stale."""
    def __init__(self, max_points=12000, stale_after=.4, demo=False):
        self.lock = threading.Lock()
        self.max_points, self.stale_after, self.demo = max_points, stale_after, demo
        self.streams = {name: None for name in ('cloud', 'pose', 'rgb', 'battery')}
        self.errors = {}

    def error(self, name, error):
        with self.lock:
            self.errors[name] = str(error)

    def put(self, name, payload, received=None):
        with self.lock:
            self.streams[name] = (time.monotonic() if received is None else received, payload)
            self.errors.pop(name, None)

    def cloud(self, points, frame, stamp=None, source_age=None):
        if not frame:
            raise ValueError('Point cloud frame_id is empty')
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('Expected N x 3 points')
        points = points[np.isfinite(points).all(axis=1)]
        count = len(points)
        if not count:
            raise ValueError('No finite point cloud returns')
        if count > self.max_points:
            points = points[np.linspace(0, count - 1, self.max_points, dtype=int)]
        self.put('cloud', {'points': np.round(points.astype(float), 3).tolist(),
                           'count': count, 'frame': frame, 'stamp': stamp, 'source_age': source_age})

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            result = {'demo': self.demo, 'errors': dict(self.errors)}
            for name, item in self.streams.items():
                if item is None:
                    result[name] = None
                    continue
                received, payload = item
                age = max(0., now - received)
                source_age = payload.get('source_age')
                stale = age > self.stale_after or name in self.errors
                if source_age is not None:
                    stale = stale or source_age + age > self.stale_after or source_age < -.05
                result[name] = dict(payload, age=round(age, 3), stale=bool(stale))
        cloud, pose = result['cloud'], result['pose']
        # A historical map combines many capture times in one fixed frame;
        # its latest append time need not equal the current robot pose time.
        # Raw scans still require temporal pairing. Both displays require
        # fresh pose/cloud publication and an identical coordinate frame.
        if not cloud or not pose:
            reason = 'missing_pose_or_cloud'
        elif cloud['stale'] or pose['stale']:
            reason = 'stale_display'
        elif cloud['frame'] != pose['frame']:
            reason = 'frame_mismatch'
        elif cloud.get('stamp') is None or pose.get('stamp') is None:
            reason = 'missing_timestamp'
        elif (not (cloud.get('accumulated') and cloud.get('role') == 'display_history_only')
              and abs(cloud['stamp'] - pose['stamp']) > .1):
            reason = 'timestamp_mismatch'
        else:
            reason = None
        result['pose_overlay'] = reason is None
        result['pose_overlay_reason'] = reason
        return result


def _offer_latest(output, item):
    try:
        output.put_nowait(item)
    except queue.Full:
        try:
            output.get_nowait()
        except queue.Empty:
            pass
        try:
            output.put_nowait(item)
        except queue.Full:
            pass


def _battery_subscription(topic, output):
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
    last = -float('inf')

    def receive(state):
        nonlocal last
        now = time.monotonic()
        if now - last < .5:
            return
        last = now
        percent, voltage = state.bms_state.soc, float(state.power_v)
        payload = {'percent': int(percent) if 0 <= percent <= 100 else None,
                   'voltage': voltage if np.isfinite(voltage) and voltage > 0 else None}
        _offer_latest(output, (now, payload, None))

    subscriber = ChannelSubscriber(topic, LowState_)
    subscriber.Init(receive, 1)
    return subscriber


def _video_worker(output, stop, interface, fps, battery_output=None, battery_topic=None, camera=True):
    # Spawn isolates the SDK's DDS runtime from ROS Foxy's DDS libraries.
    subscriber = None
    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        ChannelFactoryInitialize(0, interface)
        if battery_output is not None:
            try:
                subscriber = _battery_subscription(battery_topic, battery_output)
            except Exception as error:
                _offer_latest(battery_output, (time.monotonic(), None, str(error)))
        if not camera:
            stop.wait()
            return
        from unitree_sdk2py.go2.video.video_client import VideoClient
        client = VideoClient()
        client.SetTimeout(1.)
        client.Init()
        while not stop.is_set():
            started = time.monotonic()
            try:
                code, data = client.GetImageSample()
                if code != 0:
                    raise RuntimeError(f'VideoClient.GetImageSample returned {code}')
                image = cv2.imdecode(np.frombuffer(bytes(data), dtype=np.uint8), cv2.IMREAD_COLOR)
                jpeg = jpeg_from_bgr(image)
                # SDK supplies no acquisition timestamp: label receipt time honestly.
                _offer_latest(output, (time.monotonic(), {'jpeg': jpeg, 'source': 'Go2 VideoClient (receipt time)',
                                                         'stamp': None, 'source_age': None}, None))
            except Exception as error:
                _offer_latest(output, (time.monotonic(), None, str(error)))
            stop.wait(max(0., 1 / fps - (time.monotonic() - started)))
    except Exception as error:
        failure = (time.monotonic(), None, f'{type(error).__name__}: {error}')
        if camera:
            _offer_latest(output, failure)
        if subscriber is not None:
            stop.wait()  # Keep independent LowState feedback when camera initialization fails.
        elif battery_output is not None:
            _offer_latest(battery_output, failure)


class SdkPreview:
    def __init__(self, frames, interface, fps, battery_topic, *, camera):
        self.frames = frames
        self.camera = camera
        ctx = mp.get_context('spawn')
        self.output, self.stop = ctx.Queue(maxsize=1), ctx.Event()
        self.battery = ctx.Queue(maxsize=1)
        self.process = ctx.Process(target=_video_worker, args=(self.output, self.stop, interface, fps,
                                   self.battery, battery_topic, camera), daemon=True)
        self.process.start()
        self.thread = threading.Thread(target=self.collect, daemon=True)
        self.thread.start()

    def collect(self):
        while not self.stop.is_set():
            try:
                received, payload, error = self.battery.get_nowait()
                if error:
                    self.frames.error('battery', error)
                else:
                    self.frames.put('battery', payload, received)
            except queue.Empty:
                pass
            try:
                received, payload, error = self.output.get(timeout=.2)
            except queue.Empty:
                if not self.process.is_alive() and not self.stop.is_set():
                    errors = self.frames.snapshot()['errors']
                    if 'battery' not in errors:
                        self.frames.error('battery', '电池状态订阅已断开')
                    if self.camera and 'rgb' not in errors:
                        self.frames.error('rgb', 'Camera worker stopped; check SDK installation and video service')
                    return
                continue
            if not self.camera:
                continue
            if error:
                self.frames.error('rgb', error)
            else:
                self.frames.put('rgb', payload, received)

    def close(self):
        self.stop.set()
        self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1)
        self.thread.join(timeout=1)
        self.output.close()
        self.battery.close()
