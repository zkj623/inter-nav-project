"""Frozen, evaluator-only metrics for the physical interactive-navigation pilot.

reference-SPL uses a fixed all-parked reference, NOT an interaction-optimal path.
No planner may read this module's task manifest or reference paths.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

SCENE_SPLITS = {**{f'S{i:02d}': 'train' for i in range(1, 7)},
                'S07': 'validation', 'S08': 'validation',
                'S09': 'heldout', 'S10': 'heldout'}
PROTOCOL = {'goal_tolerance_m': .5, 'capture_radius_m': .48,
            'stopped_linear_m_s': .03, 'stopped_angular_rad_s': .05,
            'quiet_samples': 10, 'control_period_s': .1,
            'quiet_start_after_s': 2.,
            'max_sample_gap_s': .10001, 'start_position_tolerance_m': .02,
            'end_time_tolerance_s': .11001,
            'success_reason': 'goal_reached_and_stopped'}


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    return float(value)


def xy(value, label):
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError(f'{label} needs two coordinates')
    return [finite(value[0], label), finite(value[1], label)]


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def freeze_manifest(scene_paths, seeds=(0,)):
    """Freeze before comparing arms. Call once; persist with exclusive creation.

    The caller must verify cleared_route_length_m provenance. It is treated as
    a fixed all-parked reference, with no optimality or lower-bound guarantee.
    """
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
        raise ValueError('seeds must be nonempty unique integers')
    tasks, scenes = [], set()
    for path in sorted(map(Path, scene_paths)):
        raw = path.read_bytes()
        scene = json.loads(raw)
        sid = scene['id']
        if sid not in SCENE_SPLITS or sid in scenes:
            raise ValueError(f'unknown or duplicate scene: {sid}')
        scenes.add(sid)
        for task in scene['tasks']:
            tid = task['id']
            if not tid.startswith(sid+'-'):
                raise ValueError(f'{tid}: scene mismatch')
            ref = finite(task['cleared_route_length_m'], 'cleared_route_length_m')
            if ref <= 0:
                raise ValueError('reference length must be positive')
            tolerance = finite(task['goal_tolerance_m'], 'goal_tolerance_m')
            if tolerance != PROTOCOL['goal_tolerance_m']:
                raise ValueError('task goal tolerance differs from frozen protocol')
            for seed in seeds:
                tasks.append({'episode_id': f'{tid}@{seed}', 'task_id': tid, 'scene_id': sid,
                              'split': SCENE_SPLITS[sid], 'seed': seed, 'class': task['class'],
                              'start_xy_m': xy(task['start_position_m'], 'start'),
                              'goal_xy_m': xy(task['goal_position_m'], 'goal'),
                              'reference_length_m': ref,
                              'source_episodes_sha256': hashlib.sha256(raw).hexdigest()})
    if not tasks or len({t['episode_id'] for t in tasks}) != len(tasks):
        raise ValueError('empty or duplicate manifest episodes')
    body = {'schema_version': 1, 'metric_name': 'SPL (cleared-state reference)',
            'reference_semantics': 'fixed all-parked reference; interaction optimum is unknown',
            'reference_visible_to_agent': False, 'protocol': PROTOCOL.copy(), 'tasks': tasks}
    return {**body, 'manifest_sha256': digest(body)}


def validate_manifest(manifest):
    body = {k: v for k, v in manifest.items() if k != 'manifest_sha256'}
    if digest(body) != manifest['manifest_sha256']:
        raise ValueError('manifest hash mismatch')
    if manifest['metric_name'] != 'SPL (cleared-state reference)' or manifest['protocol'] != PROTOCOL:
        raise ValueError('unsupported metric or success protocol')
    ids = [t['episode_id'] for t in manifest['tasks']]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('empty or duplicate episode IDs')


def trajectory_path(trajectory, task, protocol=PROTOCOL):
    """Use every recorded XY sample, including recovery and manipulation motion.

    This is a 10 Hz sampled base path. Sparse/downsampled/truncated traces fail;
    full physics-rate path length requires additional logging in the runner.
    """
    if not isinstance(trajectory, list) or len(trajectory) < 2:
        raise ValueError('trajectory requires at least two samples')
    points, times = [], []
    for sample in trajectory:
        points.append(xy(sample['position'], 'position'))
        times.append(finite(sample['t'], 't'))
    if abs(times[0]) > 1e-6:
        raise ValueError('trajectory does not start at t=0')
    if math.dist(points[0], task['start_xy_m']) > protocol['start_position_tolerance_m']:
        raise ValueError('trajectory initial pose does not match task')
    if any(not 0 < b-a <= protocol['max_sample_gap_s'] for a, b in zip(times, times[1:])):
        raise ValueError('non-monotonic or missing trajectory samples')
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def success_from_trace(result, trajectory, task, protocol=PROTOCOL):
    if result.get('success') is not True or result.get('reason') != protocol['success_reason']:
        return False
    if result.get('base_pose_teleport_after_reset') is not False:
        raise ValueError('runtime teleport assertion missing or violated')
    if len(trajectory) < protocol['quiet_samples']:
        return False
    tail = trajectory[-protocol['quiet_samples']:]
    expected_span = (protocol['quiet_samples']-1) * protocol['control_period_s']
    if abs(tail[-1]['t']-tail[0]['t']-expected_span) > 1e-4:
        raise ValueError('quiet samples do not cover ten control ticks')
    for sample in tail:
        distance = math.dist(xy(sample['position'], 'position'), task['goal_xy_m'])
        linear = finite(sample['linear_speed'], 'linear_speed')
        angular = finite(sample['angular_speed'], 'angular_speed')
        if linear < 0 or angular < 0:
            raise ValueError('speed magnitude cannot be negative')
        if not (distance <= protocol['goal_tolerance_m'] and
                sample['t'] > protocol['quiet_start_after_s'] and
                linear < protocol['stopped_linear_m_s'] and
                angular < protocol['stopped_angular_rad_s']):
            return False
    return True


def evaluate_episode(task, record):
    base = {'episode_id': task['episode_id'], 'task_id': task['task_id'], 'task_sha256': digest(task),
            'scene_id': task['scene_id'], 'split': task['split'], 'success': False,
            'reference_spl': 0., 'sampled_path_length_m': None}
    if record is None:
        return {**base, 'status': 'missing', 'error': 'no record supplied'}
    status = record.get('status')
    if status == 'cancelled' or (record.get('result') or {}).get('reason') == 'diagnostic_stop_requested':
        return {**base, 'status': 'cancelled', 'error': 'cancelled diagnostic; not a completed episode'}
    if status in ('infrastructure_error', 'software_error'):
        return {**base, 'status': status, 'error': record.get('error', 'unspecified error')}
    if status != 'completed':
        return {**base, 'status': 'invalid', 'error': 'unknown record status'}
    try:
        result, trajectory = record['result'], record['trajectory']
        if result.get('checkpoint_restored') or result.get('checkpoint_replay'):
            raise ValueError('checkpoint replay is a local diagnostic, not an original-start benchmark episode')
        if result.get('error'):
            return {**base, 'status': 'software_error', 'error': str(result['error'])}
        if result.get('task') != task['task_id']:
            raise ValueError('result task ID mismatch')
        path = trajectory_path(trajectory, task)
        end_time = finite(result['simulation_seconds'], 'simulation_seconds')
        if not 0 <= end_time-trajectory[-1]['t'] <= PROTOCOL['end_time_tolerance_s']:
            raise ValueError('trajectory missing the episode ending')
        # Do not trust a self-reported success flag without the frozen stop test.
        success = success_from_trace(result, trajectory, task)
        ref = finite(task['reference_length_m'], 'reference_length_m')
        if ref <= 0:
            raise ValueError('reference length must be positive')
        reported = result.get('actual_path_length_m')
        mismatch = reported is not None and abs(finite(reported, 'actual_path_length_m')-path) > 1e-6
        return {**base, 'status': 'success' if success else 'task_failure',
                'success': success, 'reference_spl': ref/max(ref, path) if success else 0.,
                'sampled_path_length_m': path, 'reported_path_mismatch': mismatch,
                'final_distance_m': math.dist(xy(trajectory[-1]['position'], 'position'), task['goal_xy_m'])}
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        return {**base, 'status': 'invalid', 'error': str(exc)}


def aggregate(manifest, records, split=None, task_class=None):
    validate_manifest(manifest)
    allowed = {t['episode_id'] for t in manifest['tasks']}
    unknown = set(records)-allowed
    if unknown:
        raise ValueError(f'unknown result episode IDs: {sorted(unknown)}')
    tasks = [t for t in manifest['tasks'] if (split is None or t['split'] == split)
             and (task_class is None or t['class'] == task_class)]
    if not tasks:
        raise ValueError('empty evaluation slice')
    rows = [evaluate_episode(t, records.get(t['episode_id'])) for t in tasks]
    counts = {s: sum(r['status'] == s for r in rows) for s in
              ('success', 'task_failure', 'infrastructure_error', 'software_error', 'missing', 'invalid', 'cancelled')}
    # All preregistered episodes stay in the denominator, including crashes.
    complete = counts['missing'] == 0 and counts['cancelled'] == 0
    valid = complete and counts['invalid'] == 0
    return {'manifest_sha256': manifest['manifest_sha256'], 'metric_name': manifest['metric_name'],
            'denominator': len(rows), 'complete': complete, 'data_valid': valid,
            'SR': sum(r['success'] for r in rows)/len(rows),
            'SPL': sum(r['reference_spl'] for r in rows)/len(rows),
            'reference_SPL': sum(r['reference_spl'] for r in rows)/len(rows),
            'interpretation': 'conservative fixed-denominator score; inspect missing/invalid/crash counts',
            'status_counts': counts, 'episodes': rows}


def paired_comparison(manifest, records_a, records_b, split=None, task_class=None):
    a = aggregate(manifest, records_a, split, task_class)
    b = aggregate(manifest, records_b, split, task_class)
    return {'manifest_sha256': manifest['manifest_sha256'], 'a': a, 'b': b,
            'delta_SR_b_minus_a': b['SR']-a['SR'],
            'delta_reference_SPL_b_minus_a': b['reference_SPL']-a['reference_SPL'],
            'comparison_complete_and_valid': a['data_valid'] and b['data_valid']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    freeze = sub.add_parser('freeze')
    freeze.add_argument('--runtime-root', required=True)
    freeze.add_argument('--out', required=True)
    freeze.add_argument('--seeds', nargs='+', type=int, default=[0])
    report = sub.add_parser('aggregate')
    report.add_argument('--manifest', required=True)
    report.add_argument('--records', required=True)
    report.add_argument('--split', choices=['train', 'validation', 'heldout'])
    report.add_argument('--task-class')
    report.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        paths = list(Path(args.runtime_root).glob('S*/episodes.json'))
        value = freeze_manifest(paths, args.seeds)
        with Path(args.out).open('x', encoding='utf-8') as f:
            json.dump(value, f, indent=2, allow_nan=False)
    else:
        value = aggregate(json.loads(Path(args.manifest).read_text()),
                          json.loads(Path(args.records).read_text()), args.split, args.task_class)
        Path(args.out).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in value.items() if k not in ('tasks', 'episodes')}, indent=2))


if __name__ == '__main__':
    main()
