"""Clock mapping with synthetic clocks only; no ROS or robot clock writes."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from deploy.app.config import load
from deploy.robot.timebase import SourceTimeBridge
from deploy.robot.sensors import RosSensors


EPOCH_NS = 1_800_000_000_000_000_123
MONO_NS = 10_000_000_000


def test_receipt_delay_never_changes_capture_time_or_initializes_offset():
    bridge = SourceTimeBridge(EPOCH_NS, MONO_NS)
    captures = [bridge.captured_at(EPOCH_NS, MONO_NS + delay, .4)
                for delay in (10_000_000, 300_000_000)]
    assert captures == [10., 10.]
    with pytest.raises(ValueError, match='stale'):
        bridge.captured_at(EPOCH_NS, MONO_NS + 410_000_000, .4)


def test_first_packet_can_be_stale_and_common_old_epoch_is_not_auto_repaired():
    bridge = SourceTimeBridge(EPOCH_NS, MONO_NS)
    with pytest.raises(ValueError, match='stale'):
        bridge.captured_at(EPOCH_NS - 1_000_000_000, MONO_NS, .4)
    wrong_boot_clock = SourceTimeBridge(5_000_000_000, MONO_NS)
    with pytest.raises(ValueError, match='clock mismatch'):
        wrong_boot_clock.captured_at(EPOCH_NS, MONO_NS, .4)


def test_anchor_sampling_uncertainty_is_retained_as_age():
    ticks = iter([MONO_NS, MONO_NS + 2_000_000])
    bridge = SourceTimeBridge.from_clock(lambda: EPOCH_NS, monotonic_now_ns=lambda: next(ticks))
    assert bridge.captured_at(EPOCH_NS, MONO_NS + 200_000_000, .4) == 10.
    assert bridge.metadata['anchor_uncertainty_ns'] == 2_000_000
    assert bridge.metadata['receipt_offset_estimation'] is False
    with pytest.raises(ValueError, match='stale'):
        bridge.captured_at(EPOCH_NS, MONO_NS + 401_000_000, .4)


@pytest.mark.parametrize('span', [-1, 10_000_001])
def test_interrupted_anchor_sampling_is_rejected(span):
    ticks = iter([MONO_NS, MONO_NS + span])
    with pytest.raises(ValueError, match='sampling was interrupted'):
        SourceTimeBridge.from_clock(lambda: EPOCH_NS, monotonic_now_ns=lambda: next(ticks))


def test_epoch_integer_precision_and_shared_mapping_preserve_pairing_difference():
    bridge = SourceTimeBridge(EPOCH_NS, MONO_NS)
    # Differences smaller than a float's resolution at a Unix epoch survive.
    a = bridge.captured_at(EPOCH_NS + 1, MONO_NS + 100_000_000, .4)
    b = bridge.captured_at(EPOCH_NS + 21_000_001, MONO_NS + 100_000_000, .4)
    assert a == pytest.approx(10.000000001, abs=1e-12)
    assert b - a == pytest.approx(.021, abs=1e-12)


def test_tolerated_future_skew_does_not_extend_capture_past_receipt():
    bridge = SourceTimeBridge(EPOCH_NS, MONO_NS)
    assert bridge.captured_at(EPOCH_NS + 40_000_000, MONO_NS, .4) == 10.
    with pytest.raises(ValueError, match='clock mismatch'):
        bridge.captured_at(EPOCH_NS + 60_000_000, MONO_NS, .4)


def test_source_drift_or_jump_is_not_followed_to_hide_bad_ages():
    bridge = SourceTimeBridge(EPOCH_NS, MONO_NS)
    # Both clocks advance 100 seconds, but the source jumps/drifts ahead.
    with pytest.raises(ValueError, match='clock mismatch'):
        bridge.captured_at(EPOCH_NS + 100_100_000_000, MONO_NS + 100_000_000_000, .4)
    with pytest.raises(ValueError, match='stale'):
        bridge.captured_at(EPOCH_NS + 99_500_000_000, MONO_NS + 100_000_000_000, .4)
    assert bridge.metadata['source_anchor_ns'] == EPOCH_NS


def samples(source_ns=EPOCH_NS):
    # 3 seconds of observations. LiDAR has 60 ms additional pipeline delay.
    return {
        'odom': [(MONO_NS+i*100_000_000, source_ns+i*100_000_000) for i in range(31)],
        'lidar': [(MONO_NS+i*200_000_000+60_000_000, source_ns+i*200_000_000)
                  for i in range(16)],
    }


@pytest.mark.parametrize('source_ns', [EPOCH_NS, 1_000_000_000], ids=['wall-clock', 'uptime'])
def test_relative_bootstrap_works_without_wall_epoch_and_retains_reserve(source_ns):
    bridge = SourceTimeBridge.from_samples(samples(source_ns))
    assert bridge.captured_at(source_ns, MONO_NS, .4) == pytest.approx(9.95)
    assert bridge.captured_at(source_ns, MONO_NS+60_000_000, .4) == pytest.approx(9.95)
    metadata = bridge.metadata
    assert metadata['receipt_offset_estimation']
    assert metadata['unknown_baseline_delay'] and not metadata['absolute_age_verified']
    assert metadata['delay_reserve_s'] == .05
    assert not metadata['delay_reserve_is_measured_bound']
    assert metadata['bootstrap_sample_counts'] == {'odom': 31, 'lidar': 16}


def test_fixed_mapping_rejects_later_delay_and_does_not_absorb_a_pause():
    bridge = SourceTimeBridge.from_samples(samples())
    metadata = bridge.metadata
    stamp = EPOCH_NS+4_000_000_000
    first = bridge.captured_at(stamp, MONO_NS+4_010_000_000, .4)
    delayed = bridge.captured_at(stamp, MONO_NS+4_300_000_000, .4)
    assert first == delayed
    with pytest.raises(ValueError, match='stale'):
        bridge.captured_at(stamp, MONO_NS+4_360_000_000, .4)
    with pytest.raises(ValueError, match='stale'):
        bridge.captured_at(stamp, MONO_NS+6_000_000_000, .4)
    with pytest.raises(ValueError, match='stale'):
        bridge.captured_at(EPOCH_NS+3_000_000_000, MONO_NS+4_000_000_000, .4)
    assert bridge.metadata == metadata


@pytest.mark.parametrize('change,match', [
    ('missing', 'both odom and lidar'), ('few', 'insufficient'),
    ('short', 'too short'), ('repeated', 'non-increasing'),
    ('jump', 'offset spread'), ('gap', 'receive gap'),
    ('one_old_start', 'offset spread'),
    ('stopped_lidar', 'stream stopped'), ('old_lidar', 'stale'),
    ('future_lidar', 'clock mismatch'),
])
def test_bad_bootstrap_windows_are_rejected(change, match):
    values = samples()
    if change == 'missing':
        del values['lidar']
    elif change == 'few':
        values['odom'] = values['odom'][:19]
    elif change == 'short':
        values['odom'] = values['odom'][:25]
    elif change == 'repeated':
        values['odom'][4] = (values['odom'][4][0], values['odom'][3][1])
    elif change == 'jump':
        values['odom'][15:] = [(r, s+100_000_000) for r, s in values['odom'][15:]]
    elif change == 'one_old_start':
        r, s = values['odom'][0]
        values['odom'][0] = (r, s-2_000_000_000)
    elif change == 'gap':
        values['odom'] = values['odom'][:5] + values['odom'][10:]
    elif change == 'stopped_lidar':
        values['lidar'] = values['lidar'][:2]
    elif change == 'old_lidar':
        values['lidar'] = [(r, s-400_000_000) for r, s in values['lidar']]
    elif change == 'future_lidar':
        values['lidar'] = [(r, s+500_000_000) for r, s in values['lidar']]
    with pytest.raises(ValueError, match=match):
        SourceTimeBridge.from_samples(values)


def test_common_constant_backlog_is_unidentifiable_and_never_certified():
    fresh = samples()
    old = {kind: [(r, s-2_000_000_000) for r, s in entries]
           for kind, entries in fresh.items()}
    before = SourceTimeBridge.from_samples(fresh)
    after = SourceTimeBridge.from_samples(old)
    # One-way samples cannot distinguish 2-second common backlog from a clock
    # offset. This test documents that limit instead of asserting false safety.
    assert before.captured_at(EPOCH_NS, MONO_NS, .4) == after.captured_at(
        EPOCH_NS-2_000_000_000, MONO_NS, .4)
    assert after.metadata['unknown_baseline_delay']
    assert after.metadata['absolute_age_verified'] is False


def test_age_reserve_does_not_widen_future_tolerance():
    bridge = SourceTimeBridge.from_samples(samples())
    with pytest.raises(ValueError, match='clock mismatch'):
        bridge.captured_at(EPOCH_NS+4_060_000_000, MONO_NS+4_000_000_000, .4)
    assert bridge.captured_at(EPOCH_NS+4_040_000_000, MONO_NS+4_000_000_000, .4) <= 14.


def fake_ros(monkeypatch, *, sim_time=False, silent=False, sample=None):
    state = SimpleNamespace(wall_ns=2_000_000_000, clock_reads=0, destroyed=False,
                            shutdown=False, mono_ns=MONO_NS, subscriptions=[], removed=[])
    def read_clock():
        state.clock_reads += 1
        return SimpleNamespace(nanoseconds=state.wall_ns)
    def subscribe(cls, topic, callback, qos):
        subscription = (topic, callback)
        state.subscriptions.append(subscription)
        return subscription
    def remove(subscription):
        state.subscriptions.remove(subscription)
        state.removed.append(subscription)
    def spin_once(node, timeout_sec):
        state.mono_ns += 10_000_000
        if not silent:
            for topic, callback in list(state.subscriptions):
                stamp = EPOCH_NS + state.mono_ns - MONO_NS
                callback(sample(topic, stamp) if sample else message(stamp))
    node = SimpleNamespace(
        get_parameter=lambda _: SimpleNamespace(value=sim_time),
        get_clock=lambda: SimpleNamespace(now=read_clock),
        create_subscription=subscribe, destroy_subscription=remove,
        count_publishers=lambda _: 1,
        destroy_node=lambda: setattr(state, 'destroyed', True))
    definitions = {
        'rclpy': dict(init=lambda: None, create_node=lambda _: node, spin=lambda _: None,
                      spin_once=spin_once, shutdown=lambda: setattr(state, 'shutdown', True)),
        'rclpy.qos': dict(qos_profile_sensor_data=None),
        'rclpy.time': dict(Time=object),
        'sensor_msgs.msg': dict(PointCloud2=object, Image=object, CameraInfo=object, Imu=object),
        'nav_msgs.msg': dict(Odometry=object),
        'tf2_ros': dict(Buffer=lambda: None, TransformListener=lambda *args: None),
    }
    for name, attributes in definitions.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr('deploy.robot.sensors.time.monotonic_ns', lambda: state.mono_ns)
    monkeypatch.setattr('deploy.robot.sensors.time.monotonic', lambda: state.mono_ns*1e-9)
    return state


def message(stamp_ns):
    sec, nanosec = divmod(stamp_ns, 1_000_000_000)
    return SimpleNamespace(header=SimpleNamespace(frame_id='test_clock', stamp=SimpleNamespace(sec=sec, nanosec=nanosec)))


def test_sensor_bootstraps_with_wrong_wall_date_and_keeps_fixed_reference(monkeypatch):
    state = fake_ros(monkeypatch)
    sensors = RosSensors(dict(load()['robot'], ground_z=0.))
    try:
        stamp = EPOCH_NS + state.mono_ns - MONO_NS
        expected = state.mono_ns*1e-9 - .05
        before = sensors._stamp(message(stamp))
        state.wall_ns = EPOCH_NS  # Independent system-date correction after bootstrap.
        state.mono_ns += 100_000_000
        after = sensors._stamp(message(stamp))
        assert before == after
        assert before[1] == pytest.approx(expected)
        assert state.clock_reads == 0  # Neither startup nor callbacks consult ROS/wall date.
        expected_topics = {'/bot1/cloud_registered_sparse', '/bot1/lidar_slam/odom', '/livox/imu'}
        assert {topic for topic, _ in state.removed} == expected_topics
        assert [topic for topic, _ in state.subscriptions].count('/bot1/cloud_registered_sparse') == 1
        assert {topic for topic, _ in state.subscriptions} == expected_topics
        assert sensors.timebase.metadata['receipt_offset_estimation'] is True
        assert sensors._stamp(message(stamp + 20_000_000))[1] == pytest.approx(expected + .02)
        with pytest.raises(ValueError, match='stale'):
            sensors._stamp(message(stamp - 1_000_000_000))
    finally:
        sensors.close()


def test_independent_lidar_reader_uses_the_navigation_clock_without_bootstrapping(monkeypatch):
    state = fake_ros(monkeypatch)
    shared = SourceTimeBridge(EPOCH_NS, MONO_NS, uncertainty_ns=200_000)
    sensors = RosSensors(load()['robot'], timebase=shared, node_name='inter_nav_box_window')
    try:
        assert sensors.timebase is shared and not state.removed
        assert sensors._stamp(message(EPOCH_NS))[1] == shared.captured_at(EPOCH_NS, state.mono_ns, .4)
    finally:
        sensors.close()


@pytest.mark.parametrize('sim_time,silent', [(True, False), (False, True)])
def test_invalid_bootstrap_releases_ros_resources(monkeypatch, sim_time, silent):
    state = fake_ros(monkeypatch, sim_time=sim_time, silent=silent)
    with pytest.raises(ValueError):
        RosSensors(load()['robot'])
    assert state.destroyed and state.shutdown
    assert not state.subscriptions
