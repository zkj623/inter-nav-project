"""Compute basket handling proposals from pre-localized observations and a static map.
Read-only inputs. No simulator, external service, labels, or actuator interface.
"""
import sys

sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
from collections import Counter
import numpy as np
import bk_core, bk_space
from bk_core import checked

HERE = Path(__file__).resolve().parent
INPUT_MANIFEST = HERE / 'inputs.sha256.json'


def read(f):
    return json.loads(f.read_text(encoding='utf-8'))


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def emit(p, v):
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(v, f, ensure_ascii=False, allow_nan=False, indent=2, default=lambda x: x.tolist())


def guard_dir(out):
    checked(__debug__, 'optimized interpreter disables invariants')
    path = out.resolve()
    checked(not out.exists() and not out.is_symlink() and path.parent.is_dir(),
            'new output directory with existing parent required')
    checked(not path.is_relative_to(HERE), 'results must be outside sealed program')
    if os.name == 'posix':
        checked(path.parent.stat().st_dev != Path('/').stat().st_dev, 'use data volume')
    elif os.name == 'nt':
        checked(path.drive.lower() != os.environ.get('SystemDrive', 'C:').lower(),
                'use data volume')
    else:
        raise ValueError('unsupported platform')
    return path


def integrity(bundle=None):
    """Validate pinned data files only. Never import scripts from the data bundle."""
    manifest = read(INPUT_MANIFEST)
    rooms = manifest['rooms']
    checks = manifest['files']
    expected = {
        'sources.json', 'inputs/seed.json', 'inputs/envelope.npz', 'inputs/basket_woven.npz'
    }
    expected.update('inputs/' + sid + '/' + file for sid in rooms
                    for file in ['request.json', 'static.npz', 'tracks.json'])
    checked(rooms == [f'S{i:02}' for i in range(1, 8)] and set(checks) == expected,
            'unexpected benchmark manifest')
    for name, h in checks.items():
        checked(re.fullmatch(r'[0-9a-f]{64}', h) is not None, 'invalid digest')
        if bundle is not None:
            path = bundle / name
            checked(
                path.resolve().is_relative_to(bundle.resolve()) and path.is_file()
                and not path.is_symlink() and sha(path) == h, 'inconsistent bundle ' + name)
    # Compute a stable identifier even when a checkout has different line endings.
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def validate(d):
    if isinstance(d, dict):
        for k, x in d.items():
            if k in ('physical_execution_authorized', 'authorized', 'auto_grasp_allowed'):
                checked(x is False, 'actuation forbidden')
            validate(x)
    if isinstance(d, list):
        for x in d:
            validate(x)
    if isinstance(d, float): checked(math.isfinite(d), 'nonfinite value')


def scalar(x):
    return type(x) in (float, int) and math.isfinite(x)


def shape(d, k):
    checked(type(d) == dict and set(d) == set(k.split()), 'invalid fields for ' + k.split()[0])


def track(data, scene, fields, seed):
    validate(data)
    shape(data, 'schema scene frame frames tracks physical_execution_authorized')
    checked(
        data['schema'] == 'basket-local/1' and data['scene'] == scene
        and data['frame'] == 'world_xyz_m_zup_yaw_deg', 'identity or coordinate system mismatch')
    checked(type(data['frames']) == int and 0 <= data['frames'] <= 1000, 'frame count')
    checked(type(data['tracks']) == list and len(data['tracks']) <= 12, 'track list')
    records = {}
    holds = []
    if len(data['tracks']) != 3: holds.append('expected_three_distinct_instances')
    h = np.asarray(seed['anchors_local_m'])
    for v in data['tracks']:
        shape(
            v,
            'track asset xyz_m headings_deg used_views observed_views evidence support_points fit_mm model_margin_mm validation_mm'
        )
        key = v['track']
        p = v['xyz_m']
        a = v['headings_deg']
        view = v['used_views']
        sources = v['evidence']
        checked(
            type(key) == str and re.fullmatch(r'B[0-9]{2}', key) and key not in records,
            'anonymous IDs must be unique')
        checked(v['asset'] == 'basket_woven', 'incompatible template')
        checked(type(p) == list and len(p) == 3 and all(map(scalar, p)), 'invalid center')
        checked(
            type(a) == list and 1 <= len(a) <= 96 and all(scalar(n) and abs(n) <= 1080 for n in a),
            'no angle hypothesis')
        checked(
            type(view) == list and all(
                isinstance(q, str) and re.fullmatch(r'v[0-9]{2,3}', q)
                and int(q[1:]) < data['frames']
                for q in view) and len(set(view)) == len(view), 'view identity')
        visibility = v['observed_views']
        checked(
            type(visibility) == list and all(
                isinstance(q, str) and re.fullmatch(r'v[0-9]{2,3}', q)
                and int(q[1:]) < data['frames']
                for q in visibility) and len(visibility) == len(set(visibility))
            and set(view) <= set(visibility), 'invalid views')
        checked(
            type(sources) == list and len(sources) == len(set(sources)) and all(q in [
                'dino', 'clip', 'masked_clip', 'color_context_pair', 'color_context_three',
                'cad_multiview'
            ] for q in sources), 'unknown evidence')
        checked(
            type(v['support_points']) == int and v['support_points'] >= 0 and scalar(v['fit_mm'])
            and v['fit_mm'] >= 0, 'measurement')
        checked(
            all(x is None or (scalar(x) and x >= 0.)
                for x in [v['validation_mm'], v['model_margin_mm']]), 'invalid evidence metrics')
        if not sources or len(view) < 2 or v['fit_mm'] >= 6. or v['support_points'] < 100:
            holds.append(key + '.more_observation')
        if 'cad_multiview' in sources:
            checked(len(sources) == 1, 'do not conflate visual and CAD evidence')
            if v['support_points'] < 350 or (
                    v['model_margin_mm']
                    or 0) < 8. or v['validation_mm'] is None or v['validation_mm'] >= 6.:
                holds.append(key + '.inconclusive_cad')
        if abs(p[2]) > .060: holds.append(key + '.elevation')
        c = np.rint((np.array(p[:2]) - fields['origin']) / .03)[::-1]
        if not (np.all(c >= 0) and np.all(c < fields['blocked'].shape)):
            holds.append(key + '.outside_map')
        w = np.stack([h @ bk_space.rotation(z).T + np.array(p) for z in a])
        distance = lambda t: np.linalg.norm(t, axis=-1).max(-1) * 1000.
        x = distance(w[:, None] - w[None, :])
        y = distance(w[:, None] - w[None, :, ::-1, :])
        fixed = float(x.max())
        swapped = float(np.minimum(x, y).max())
        if swapped > 20.: holds.append(key + '.pose_ambiguous')
        records[key] = dict(
            track=key,
            asset=v['asset'],
            xyz_m=p,
            xy=p[:2],
            yaw=a[0],
            headings=a,
            measurement=dict(views=visibility, sources=sources),
            refined=dict(used_views=view),
            status='rescan' if swapped > 20. else 'swap_only' if fixed > 20. else 'ordered_review',
            pair_spread_mm=swapped,
            ordered_spread_mm=fixed,
            anchors_world_m=w.tolist(),
            physical_execution_authorized=False)
    for i, u in enumerate(records.values()):
        for v in list(records.values())[:i]:
            if math.dist(u['xy'], v['xy']) <= .24: holds.append('unresolved_association')
    return dict(scene=scene,
                frames=data['frames'],
                tracks=records,
                complete=not holds,
                holds=sorted(set(holds)),
                physical_execution_authorized=False)


def run_scene(data, sid, only, replacement, body, dest, manifest):
    d = data / sid
    req = read(d / 'request.json')
    f = replacement if replacement else d / 'tracks.json'
    checked(sid == req['scene'] and req['instances'] == 3, 'scene')
    with np.load(d / 'static.npz') as z:
        fields = {k: z[k] for k in z}
    seed = bk_space.library()
    obs = track(read(f), sid, fields, seed)
    route = None
    screen = None
    if obs['complete']:
        mesh = data / 'basket_woven.npz'
        scene = bk_core.scene(req, obs, fields, mesh)
        walls = fields['blocked'] | fields['bands'].any(0) | fields['low']
        route = bk_core.Strategy(scene, walls, mesh, True)
        if body: screen = bk_space.Survey(scene, fields)
    provenance = dict(scene=sid,
                      observations=sha(f),
                      replacement=bool(replacement),
                      geometry=sha(d / 'static.npz'),
                      request=sha(d / 'request.json'),
                      bundle=manifest,
                      policy='geometric and postural review' if body else '2D projections only')
    emit(dest / 'sensing' / (sid + '.json'), dict(observations=obs, inputs=provenance))
    rows = []
    for task in req['tasks']:
        tid = task['id']
        if only and tid != only: continue
        if route:
            q = route.solve_request(task)
        else:
            q = dict(task=tid,
                     sets={
                         'optimistic': [],
                         'nominal': [],
                         'guard': []
                     },
                     plan=None,
                     diagnostic={'no_complete_observation': 1},
                     next_step='rescan',
                     physical_execution_authorized=False)
        pose = screen.probe(q, task, obs['tracks']) if screen else None
        action = q['next_step']
        b = q['plan']
        sequence = [s['key'] for s in b['stages']] if b else []
        candidate = pose and pose['proposal']
        if pose and pose['checked']:
            action = 'review_new_grasp_or_drive' if candidate else 'seek_another_stance'
        if not obs['complete']: action = 'rescan'
        checked(not candidate or candidate['key'] in [t[0] for t in q['sets']['guard']],
                'candidate choice')
        used = sorted(set(sequence + ([candidate['key']] if candidate else [])))
        contact = {k: obs['tracks'][k] for k in used}
        guard = dict(seed_id=seed['seed'],
                     quasi_static_Nm=seed['peak_Nm'],
                     urdf_cap_Nm=seed['cap_Nm'],
                     joint_limit_review='reject_same_posture'
                     if seed['peak_Nm'] > seed['cap_Nm'] else 'review',
                     sim_research_only=True)
        decision = dict(
            task=tid,
            decision=action,
            observation_holds=obs['holds'],
            contacts=contact,
            projected=q,
            pose_screen=pose,
            seed_guard=guard,
            inputs=provenance,
            physical_execution_authorized=False,
            scope=
            'The projected chain and single-item posture screen are separate alternatives. No contact authorization. Re-measure after release before leaving. Never execute these planning outputs directly.'
        )
        validate(decision)
        emit(dest / 'tasks' / (tid + '.json'), decision)
        rows.append(
            dict(task=tid,
                 views=obs['frames'],
                 state=action,
                 projected=int(bool(b)),
                 order='|'.join(sequence),
                 guard_min=len(q['sets']['guard'][0]) if q['sets']['guard'] else None,
                 posture_checked=int(bool(pose and pose['checked'])),
                 candidate=int(bool(candidate)),
                 stance_item=candidate['key'] if candidate else '',
                 physical_execution_authorized=0))
    checked(len(rows) == (1 if only else 10), 'unknown task')
    return rows


def main():
    cli = argparse.ArgumentParser(
        description='Replay the G2 basket upper planner from calibrated anonymous observations.')
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--bundle',
                      type=Path,
                      help='Extracted CPU folder containing sources.json and inputs/')
    mode.add_argument('--demo',
                      action='store_true',
                      help='Run an in-memory example with synthetic blocks, not benchmark data')
    filt = cli.add_mutually_exclusive_group()
    filt.add_argument('--task', help='S01-T08 for a single task')
    filt.add_argument('--scene', help='S01 for all ten tasks of a room')
    cli.add_argument('--tracks', type=Path, help='Use a replacement track record (one scene only)')
    cli.add_argument('--out', type=Path, help='New result directory on the data volume')
    cli.add_argument('--body',
                     action='store_true',
                     help='Run the separate four-height posture screen on single removal sets')
    args = cli.parse_args()
    if args.demo:
        if args.out or args.task or args.scene or args.tracks or args.body:
            cli.error('--demo runs alone, writes no files and has no robot model')
        from demo import example
        print(json.dumps(example(track), indent=2, allow_nan=False))
        return
    if args.out is None:
        cli.error('--bundle requires --out on a data volume')
    dest = guard_dir(args.out)
    bundle = args.bundle.resolve()
    checked(not dest.is_relative_to(bundle), 'write outside the read-only input directory')
    manifest = integrity(bundle)
    data = bundle / 'inputs'
    bk_space.configure_inputs(data)
    rooms = read(INPUT_MANIFEST)['rooms']
    if args.task: checked(re.fullmatch('S(0[1-9]|10)-T(0[1-9]|10)', args.task), 'task syntax')
    sid = args.task[:3] if args.task else args.scene
    if sid: checked(sid in rooms, 'room not available')
    if args.tracks:
        checked(sid and args.tracks.is_file(), 'choose one room for external observations')
    dest.mkdir()
    rows = []
    for room in ([sid] if sid else rooms):
        batch = run_scene(data, room, args.task, args.tracks, args.body, dest, manifest)
        rows.extend(batch)
        print('REVIEW',
              room,
              sum(t['projected'] for t in batch),
              '/',
              len(batch),
              'posture candidates',
              sum(t['candidate'] for t in batch),
              flush=True)
    with (dest / 'tasks.csv').open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hashes = {
        p.relative_to(dest).as_posix(): sha(p)
        for p in sorted(dest.rglob('*')) if p.is_file()
    }
    q = dict(tasks=len(rows),
             bundle=manifest,
             actions=Counter(v['state'] for v in rows),
             projected=sum(v['projected'] for v in rows),
             posture_checked=sum(v['posture_checked'] for v in rows),
             posture_candidates=sum(v['candidate'] for v in rows),
             files=hashes,
             physical_execution_authorized=False)
    emit(dest / 'summary.json', q)
    print('TASKS', q['tasks'], 'PROJECTED', q['projected'], 'POSTURE', q['posture_candidates'],
          '/ screened', q['posture_checked'])


if __name__ == '__main__': main()
