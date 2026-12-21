"""Re-identify an already tracked upright basket from calibrated depth only.
No simulator actor or task marker is available to this module.
"""
from pathlib import Path
from functools import lru_cache
import os, math
import numpy as np
from scipy.spatial import cKDTree
from .geometry import single_frame, templates, infer_cluster, rotation, near_sample


def nearest(points, init, bank):
    tree, cloud, norm = bank
    state = np.array(init, float)
    for j in range(23):
        T = rotation(state[2])
        X = (points - [*state[:2], 0.]) @ T
        d, index = tree.query(X)
        fit = d < max(.008, min(.08, float(np.quantile(d, .82))))
        if fit.sum() < 80: return None
        u = norm[index[fit]]
        v = X[fit]
        y = cloud[index[fit]]
        err = np.einsum('ij,ij->i', v - y, u)
        # Current rotation derivative about the vertical world axis.
        J = np.c_[(u @ T.T)[:, :2], v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0]]
        scale = max(.002, 1.4 * np.median(abs(err)))
        h = 1. / np.sqrt(1. + (err / scale)**2)
        delta = np.linalg.lstsq(J * h[:, None], err * h, rcond=1e-5)[0]
        delta = np.clip(delta, [-.025, -.025, -.08], [.025, .025, .08])
        state += delta * [1., 1., 180. / np.pi]
        if np.max(np.abs(delta)) < .00001: break
    x = (points - [*state[:2], 0.]) @ rotation(state[2])
    d, ii = tree.query(x)
    cost = np.mean(np.minimum(d, .035))
    return dict(cost_m=float(cost),
                xy=state[:2].tolist(),
                yaw=float(state[2] % 360),
                median_m=float(np.median(d)),
                inliers=float((d <= .012).mean()),
                iterations=j + 1)


@lru_cache(1)
def surface(name, root):
    assert name == 'basket_woven'
    with np.load(Path(root) / 'object_assets' / (name + '.npz')) as f:
        vertices = f['vertices'].astype(float)
        tri = vertices[f['faces']]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    sizes = np.linalg.norm(n, axis=1)
    sizes[sizes < 1.e-9] = 0
    rng = np.random.default_rng(129111)
    ids = rng.choice(len(tri), 100000, p=sizes / sizes.sum())
    cloud = (tri[ids] * rng.dirichlet([1., 1., 1.], len(ids))[:, :, None]).sum(1)
    return (cKDTree(cloud), cloud,
            n[ids] / sizes[ids, None]), np.maximum(abs(vertices.min(0)), abs(vertices.max(0)))


def axis(d):
    return abs((d + 90.) % 180. - 90.)


def estimate(files, xy_prior, asset, yaw, profile='verify'):
    """Fit the local track using two calibrated views and cross-check the resulting poses."""
    if profile not in ('verify', 'released') or asset != 'basket_woven':
        raise ValueError("invalid scan profile or template")
    if len(files) != 2 or Path(files[0]).resolve() == Path(files[1]).resolve():
        return dict(status='need_two_views', accepted=False)
    surf, extent = surface(asset, os.environ["G2_MODEL_ROOT"])
    prior = np.array(xy_prior, dtype=float)
    assert prior.shape == (2, ) and np.isfinite(prior).all()
    rot = rotation(yaw)
    groups = {}
    all_pts = []
    record = []
    for j, path in enumerate(files):
        xyz, _ = single_frame(path, j)
        local = (xyz - [*prior, 0.]) @ rot
        keep = (local[:, 2] < extent[2] + .022) & (abs(local[:, 0]) < extent[0] + .045) & (abs(
            local[:, 1]) < extent[1] + .045)
        # Near/far surfaces outside this axis-aligned test in the tracked
        # object frame cannot determine the basket's current orientation.
        p = xyz[keep]
        if len(p) < 500: return dict(status='insufficient_returns', accepted=False, count=len(p))
        span = np.quantile(local[keep], .98, axis=0) - np.quantile(local[keep], .02, axis=0)
        if span[2] < .19 or min(span[:2]) < .23 or np.quantile(p[:, 2], .995) < .34:
            return dict(status='partial_view', accepted=False)
        groups[j] = dict(points=p, n=len(p))
        all_pts.append(p)
        record.append(dict(retained=len(p), discarded=len(xyz) - len(p), span_m=span.tolist()))
    whole = np.concatenate(all_pts)
    _, ind = np.unique(np.rint(whole / .004).astype('i4'), axis=0, return_index=True)
    points = whole[ind]
    bank = templates(
        Path(os.environ['G2_MODEL_ROOT']) / 'object_assets',
        Path(os.environ['BENCH']) / 'fixtures/object_catalog.json')
    guess = infer_cluster(dict(points=points, frames=groups), bank)
    basic = dict(source='calibrated virtual depth head and pre-existing track',
                 method='basket-local-v2',
                 xy_prior_m=prior.tolist(),
                 yaw_prior_deg=float(yaw),
                 profiles=record,
                 unconstrained=guess,
                 accepted=False)
    if guess['asset'] != asset or guess['fit_m'] >= .012:
        return dict(**basic, status='class_or_shape_disagreement')
    cap = .035 if profile == 'verify' else .07
    # Independently estimate from the two pitches. Do not carry one view's
    # solution to another. Quantify fit against the complementary returns.
    starts = [[*(prior + fraction * (np.array(guess['xy']) - prior)), yaw + offset]
              for fraction in (0., 1.) for offset in (-8., 0., 8.)]
    trials = []
    partial = []
    for j, p in enumerate(all_pts):
        q = near_sample(p, 1500)
        proposals = [nearest(q, s, surf) for s in starts]
        proposals = [
            x for x in proposals
            if x and math.dist(x['xy'], prior) < cap + .015 and axis(x['yaw'] - yaw) < 22.
        ]
        if not proposals: return dict(**basic, status='lost_track')
        best = min(proposals, key=lambda x: x['cost_m'])
        test = all_pts[1 - j]
        residual = surf[0].query((test - [*best['xy'], 0.]) @ rotation(best['yaw']))[0]
        score = float(np.mean(residual <= .012))
        partial.append(
            dict(**best,
                 novel_pitch_fraction=score,
                 novel_pitch_median_mm=float(np.median(residual)) * 1000.))
        trials.extend([x for x in proposals if x['cost_m'] <= best['cost_m'] + .001])
    basic.update(view_fits=partial)
    pt = min(trials, key=lambda m: m['cost_m'])
    best = nearest(near_sample(points, 3800), [*pt['xy'], pt['yaw']], surf)
    if not best: return dict(**basic, status='no_joint_solution')
    theta = axis(best['yaw'] - yaw)
    delta = math.dist(best['xy'], prior)
    spread = max(math.dist(x['xy'], best['xy']) for x in trials + partial)
    variation = max(axis(x['yaw'] - best['yaw']) for x in trials + partial)
    solution = dict(**best,
                    asset=asset,
                    fit_m=best['cost_m'],
                    point_count=len(points),
                    views=2,
                    other_yaws_deg=[(best['yaw'] + 180.) % 360.])
    # Independent broad fit to all permitted classes and angles. A square
    # outline can converge at a quarter turn while the handles are wrong.
    checks = dict(axis_correspondence=bool(axis(guess['yaw'] - best['yaw']) <= 12.),
                  inside_gate=bool(delta < cap and theta <= (5. if profile == 'verify' else 12.)),
                  single_pose=bool(spread < .015 and variation < 5.),
                  surface=bool(best['inliers'] >= .68 and best['median_m'] <= .008
                               and best['cost_m'] < .012),
                  two_views=all(x['novel_pitch_fraction'] >= .65 and x['novel_pitch_median_mm'] <= 8.
                                for x in partial))
    accepted = all(checks.values())
    basic.update(checks=checks,
                 estimate=solution,
                 accepted=accepted,
                 status='consistent' if accepted else 'reobserve',
                 xy_residual_m=delta,
                 min_heading_error_deg=theta,
                 spread_mm=1000 * spread,
                 angle_spread_deg=variation)
    return basic
