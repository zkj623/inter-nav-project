"""Single-category CAD and optical evidence, independently reported. Observed baskets get local track IDs. Never infer simulator handles
from class, scene order or episode metadata. Supports renewed observations.
"""
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from .geometry import rotation
from .yaw import solve as fixed
from .joint import solve as joint
from .vote import make as vote

ASSET = 'basket_woven'


def plain(o):
    return json.loads(json.dumps(o, allow_nan=False, default=lambda q: q.tolist()))


def pairwise(pts):
    norm = lambda w: np.linalg.norm(w, axis=-1).max(axis=-1) * 1000
    direct = norm(pts[:, None] - pts[None, :])
    reverse = norm(pts[:, None] - pts[None, :, ::-1, :])
    return float(direct.max()), float(np.minimum(direct, reverse).max())


def bind(tracks, obs, radius=.08):
    """Linear sum assignment with a dedicated null edge per row and ambiguity checks."""
    keys = sorted(tracks)
    conflict = []
    ids = {}
    errors = {}
    order = sorted(range(len(obs)), key=lambda j: tuple(obs[j]['xy']))
    if keys and obs:
        xy = np.array([tracks[k]['xy'] for k in keys])
        q = np.array([obs[j]['xy'] for j in order])
        d = np.linalg.norm(xy[:, None] - q[None, :], axis=-1)
        cost = np.c_[np.where(d <= radius, d, 1.e3), np.full((len(keys), len(keys)), radius + .005)]
        for i, j in zip(*linear_sum_assignment(cost)):
            if j >= len(obs): continue
            # Do not silently resolve a plausible many-to-one merge.
            if (d[:, j] <= radius).sum() != 1 or (d[i] <= radius).sum() != 1:
                conflict.append(keys[i])
                continue
            ids[order[j]] = keys[i]
            errors[order[j]] = float(d[i, j])
    if conflict: return {}, {}, conflict
    extra = 0
    reserved = set(keys)
    for j in order:
        if j not in ids:
            extra += 1
            while 'B%02d' % extra in reserved:
                extra += 1
            ids[j] = 'B%02d' % extra
            errors[j] = None
    assert len(ids) == len(set(ids.values()))
    return ids, errors, conflict


def supported(v):
    m = v['multi']
    if m['asset'] != ASSET: return False
    if v['accepted']: return bool(v['rgb']['corroboration'])
    return bool(v['rescan_reasons'] == ['no_rgb_corroboration'] and not v['rgb']['corroboration']
                and len(v['views']) >= 2 and m['point_count'] >= 350 and m['fit_m'] < .006
                and (m.get('margin_m') or 0.) >= .008)


def candidate(v, j):
    m = v['multi']
    p = v['pose6d']['primary']
    if not supported(v) or v['auto_grasp_allowed']:
        raise ValueError('expected a review-only measurement')
    return dict(index=j,
                asset=m['asset'],
                group=m['group'],
                xy=m['xy'],
                yaw=m['yaw'],
                alternatives=list(m['other_yaws_deg']),
                seen=len(v['views']),
                views=sorted(v['views']),
                sixd=p,
                sources=v['rgb']['corroboration'] or ['cad_multiview'],
                rgb_votes=v['rgb']['corroboration'],
                margin_mm=1000. * (m.get('margin_m') or 0.),
                fit_mm=1000. * m['fit_m'],
                points=m['point_count'],
                recovered='recovery' in m)


def pose(key, q, cameras, mesh, anchors):
    a = plain(fixed(q, cameras))
    a.update(confirmed=True, object_id=key)
    b = plain(joint(key, a, cameras))
    z = plain(vote(b, mesh))
    pos = np.asarray(z['xyz_m'])
    heads = z['hypotheses']
    if not heads or heads[0] != z['primary_deg']: raise ValueError('pose candidates out of order')
    handles = np.stack([anchors @ rotation(t).T + pos for t in heads])
    direct, pair = pairwise(handles)
    ok = bool(len(z['used_views']) >= 2 and q['fit_mm'] < 6. and q['sources'])
    held = min([float(w['chosen_test_mm']) for w in [a, b] if 'chosen_test_mm' in w], default=None)
    if not q['rgb_votes']:
        ok = ok and held is not None and held < 6.
    status = 'rescan' if not ok or pair > 20. else 'swap_only' if direct > 20. else 'ordered_review'
    return dict(track=key,
                validation_mm=held,
                rgb_supported=bool(q['rgb_votes']),
                asset=q['asset'],
                xy=pos[:2].tolist(),
                xyz_m=pos.tolist(),
                yaw=float(heads[0]),
                headings=heads,
                sixd=q['sixd'],
                anchors_world_m=handles.tolist(),
                ordered_spread_mm=direct,
                pair_spread_mm=pair,
                status=status,
                fixed=a,
                joint=b,
                refined=z,
                measurement=q,
                physical_execution_authorized=False)
