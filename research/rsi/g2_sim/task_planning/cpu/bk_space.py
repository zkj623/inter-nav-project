"""Kinematic placement screening on four height bands. No implicit simulator state."""
from functools import lru_cache
import json
import math
import numpy as np, cv2
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import planner
from planner import kernels

P = R = .03
LIB = None


def configure_inputs(folder):
    """Select a verified read-only data folder for the current CLI invocation."""
    global LIB
    LIB = folder
    library.cache_clear()
    obstacle.cache_clear()


@lru_cache(None)
def library():
    if LIB is None:
        raise ValueError('call configure_inputs with verified assets before posture screening')
    return json.loads((LIB / 'seed.json').read_text(encoding='utf-8'))


def rotation(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


@lru_cache(128)
def obstacle(asset, yaw):
    # Conservative projection of triangles spanning a height band.
    with np.load(LIB / (asset + '.npz')) as d:
        tri = (d['vertices'] @ rotation(yaw).T)[d['faces']]
    tri[:, :, 2] += .015
    c = 50
    img = np.zeros((4, 2 * c + 1, 2 * c + 1), np.uint8)
    for i, (a, b) in enumerate(library()['limits']):
        cover = (tri[:, :, 2].min(1) <= b) & (tri[:, :, 2].max(1) >= a)
        xy = np.rint(tri[cover, :, :2] / R).astype('i4') + c
        if xy.size: assert xy.min() >= 0 and xy.max() < 2 * c + 1
        for part in xy:
            cv2.fillConvexPoly(img[i], part, 1)
    return img


def dilated(blocked, filter_mask):
    # At translation 't' sum obstacles[t + offset] over footprint offsets.
    ans = np.zeros(blocked.shape[1:], bool)
    for band, m in zip(blocked, filter_mask):
        if m.any():
            # Beyond map bounds is unknown, hence occupied.
            pad = m.shape[0] // 2
            corr = fftconvolve(np.pad(band.astype('f4'), pad, constant_values=1),
                               m[::-1, ::-1].astype('f4'),
                               mode='valid')
            ans |= corr > .5
    return ans


def weight_route(mask, s, t):
    clear = ndi.distance_transform_edt(mask) * R
    costs = 1 + 9 * np.exp(-clear / .05)
    cells = np.argwhere(mask)
    ix = np.full(mask.shape, -1, dtype=int)
    ix[mask] = np.arange(len(cells))
    a = []
    b = []
    w = []
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        y, x = cells.T
        keep = (0 <= x + dx) & (x + dx < mask.shape[1]) & (y + dy < mask.shape[0])
        j = np.flatnonzero(keep)
        r, c = y[j], x[j]
        good = mask[r + dy, c + dx] & mask[r, c + dx] & mask[r + dy, c]
        j = j[good]
        r, c = y[j], x[j]
        a.append(j)
        b.append(ix[r + dy, c + dx])
        w.append((costs[r, c] + costs[r + dy, c + dx]) * .5 * R * np.hypot(dx, dy))
    graph = coo_matrix((np.concatenate(w), (np.concatenate(a), np.concatenate(b))),
                       shape=(len(cells), len(cells))).tocsr()
    assert mask[s] and mask[t]
    dist, pred = dijkstra(graph, directed=False, indices=ix[s], return_predecessors=True)
    assert np.isfinite(dist[ix[t]])
    path = [ix[t]]
    while path[-1] != ix[s]:
        path.append(pred[path[-1]])
    route = cells[path[::-1]]
    # Shortcut only if the supercover is clear and the minimum margin is preserved.
    way = [route[0]]
    k = 0
    while k < len(route) - 1:
        for end in range(min(k + 42, len(route) - 1), k, -1):
            box = route[k:end + 1]
            threshold = min(.12, float(clear[tuple(box.T)].min()))
            line = np.linspace(route[k], route[end], 150)
            y, x = line.T
            ys = [np.floor(y).astype(int), np.ceil(y).astype(int)]
            xs = [np.floor(x).astype(int), np.ceil(x).astype(int)]
            if any(clear[yy, xx].min() < threshold - .000001 for yy in ys for xx in xs): continue
            break
        k = end
        way.append(route[k])
    return route, np.array(way), float(clear[tuple(route.T)].min())


def viable(mask, s, t):
    if not (mask[s] and mask[t]): return False
    img = mask.astype('u1')
    cv2.floodFill(img, None, (int(s[1]), int(s[0])), 2, flags=4)
    return bool(img[t] == 2)


def kernel_union(a, theta, stand):
    # G2-height layers and the nominal projection are both required.
    def centerpad(x, n):
        h = (n - x.shape[-1]) // 2
        return np.pad(x, ((0, 0), (h, h), (h, h)) if x.ndim == 3 else ((h, h), (h, h)))

    sz = 151
    kernels_yaw = []
    mesh = []
    for bias in [-3., 0., 3.]:
        k = kernels(LIB / (a + '.npz'), round(theta + bias, 3))
        ks = centerpad(k['nominal'], sz)
        kernels_yaw.append(ks)
        mesh.append(centerpad(obstacle(a, round(theta + bias, 3)), sz))
    dyn = np.maximum.reduce(mesh)
    partial = np.maximum.reduce(kernels_yaw).astype(bool)
    for v, q in zip(dyn, stand):
        if not q.any(): continue
        partial |= fftconvolve(v.astype('f4'), q[::-1, ::-1].astype('f4'), mode='same') > .5
    return partial


def route(origin, grid, start, goal):
    region = grid.copy()

    def cell(q):
        return tuple(np.rint((np.array(q)[:2] - origin) / .03).astype(int)[::-1])

    a, b = cell(start), cell(goal)
    assert viable(region, a, b)
    path, step, margin = weight_route(region, a, b)
    assert valid(region, path)

    def xy(points):
        return (origin + .03 * np.asarray(points)[:, ::-1]).round(6)

    way = xy(step)
    way[0] = start[:2]
    way[-1] = goal[:2]

    # Preserve every supercover cell, including when replacing rounded
    # endpoints by exact docking centers.
    def safe(q, s):
        n = max(3, math.ceil(math.dist(q, s) / .0025) + 1)
        line = np.linspace(q, s, n)
        return valid(grid, [cell(x) for x in line])

    for i in (0, -1):
        if not safe(way[i], way[1 if i == 0 else -2]):
            way = np.insert(way, 1 if i == 0 else len(way) - 1, xy(step)[i], axis=0)
    assert all(safe(q, s) for q, s in zip(way, way[1:]))
    return dict(length_m=float(np.linalg.norm(np.diff(way, axis=0), axis=1).sum()),
                path=xy(path).tolist(),
                waypoints=way.tolist(),
                margin_m=margin)


def component(grid, ref):
    if not grid[ref]: return np.zeros_like(grid)
    v = cv2.connectedComponents(grid.astype('u1'), connectivity=4)[1]
    return v == v[ref]


def pick_turn(s, start, stand, a, b, space):
    m = component(a, s.cell(start)) & component(b, s.cell(stand)) & space
    z = np.argwhere(m)
    assert len(z), 'No upright turn'
    if m[s.cell(start)]: return np.asarray(start)
    width = ndi.distance_transform_edt(m) * .03
    xy = s.origin + .03 * z[:, ::-1]
    cost = np.linalg.norm(xy - start, axis=1) + np.linalg.norm(
        xy - stand, axis=1) - 3. * np.minimum(width[m], .40)
    return xy[cost.argmin()]


def valid(mask, seq):
    y, x = np.array(seq).T
    if y.min() < 0 or x.min() < 0 or y.max() >= mask.shape[0] or x.max() >= mask.shape[1]:
        return False
    return bool(mask[y, x].all() and mask[y[1:], x[:-1]].all() and mask[y[:-1], x[1:]].all())


def rot(deg):
    return rotation(deg)[:2, :2]


def head(x):
    return (float(x) + 180.) % 360. - 180.


def rotate(a, ang):
    out = np.zeros_like(a)
    n = a.shape[-1]
    matrix = cv2.getRotationMatrix2D((n // 2, n // 2), -float(ang), 1.)
    for k, v in enumerate(a):
        out[k] = cv2.warpAffine(v.astype('f4'), matrix, (n, n), flags=cv2.INTER_LINEAR) > .12
    return out.astype(bool)


def point(origin, xy):
    return tuple(np.rint((np.asarray(xy)[:2] - origin) / P).astype(int)[::-1])


def line(origin, xy, shift):
    n = max(4, int(math.ceil(np.linalg.norm(shift) / .004)))
    return [point(origin, p) for p in np.linspace(xy, np.asarray(xy) + shift, n + 1)]


def K(asset, theta, stow, guard):
    if guard: return kernel_union(asset, float(theta), stow)
    a = obstacle(asset, round(theta, 3))
    # Physical mask alone covers the last 18 cm of precision docking.
    b = np.zeros((151, 151), bool)
    for u, v in zip(a, stow):
        n = (151 - u.shape[-1]) // 2
        b |= fftconvolve(np.pad(u.astype('f4'), n), v[::-1, ::-1].astype('f4'), mode='same') > .5
    return b


def stamp(f, k, g, centroid):
    return f & ~planner.stamp(f.shape, k, point(g, centroid))


def simple(origin, grid, here, dest):
    if point(origin, here) == point(origin, dest):
        return dict(length_m=math.dist(here, dest),
                    waypoints=[list(here), list(dest)],
                    path=[list(here), list(dest)])
    return route(origin, grid, here, dest)


def loaded_envelope(image, offset, theta):
    out = image.copy().astype('u1')
    a = obstacle('basket_woven', round(theta, 3))
    # Carry the full horizontal silhouette translated by the seed offset.
    # Low and middle layers contain the load at either floor or 0.20 m lift.
    mask = np.any(a, axis=0)
    loc = point(np.array([-out.shape[-1] // 2 + 1] * 2) * P, offset)
    for j in (0, 1):
        out[j] |= planner.stamp(out[j].shape, mask, loc).astype('u1')
    return out.astype(bool)


def approach_bay(origin, endpoints, wide, gate, dock):
    # The robot may expand or fold only in a common component whose
    # measured swept envelope fits. No place in this set means a hold.
    both = endpoints & wide & gate
    pos = np.argwhere(both)
    if not len(pos): return None
    dt = ndi.distance_transform_edt(both) * P
    xy = origin + P * pos[:, ::-1]
    dist = np.linalg.norm(xy - dock, axis=1) - .45 * np.minimum(dt[both], .16)
    return xy[int(dist.argmin())]


def after(room, origin, seeds, landing, drop, back, start, goal, params, build=False):
    rest, opened, fold = room
    st, op, sw = seeds
    depart = stamp(rest, st, origin, landing)
    open_map = stamp(opened, op, origin, landing)
    fold_map = stamp(fold, sw, origin, landing)
    a = point(origin, start)
    g = point(origin, goal)
    u = point(origin, back)
    if not (depart[a] and depart[g] and open_map[u]): return None
    linked = component(depart, g)
    if not linked[a]: return None
    # Target-vs-base near the last 18 cm is sampled in the separate
    # triangle test and monitored at runtime. All other obstacles present.
    if not valid(opened, line(origin, drop, np.subtract(back, drop))): return None
    area = component(open_map, u)
    site = approach_bay(origin, linked, area, fold_map, back)
    if site is None: return None
    if not build: return float(np.linalg.norm(site - back))
    return dict(retreat=np.asarray(back).tolist(),
                fold_xy=site.tolist(),
                to_fold=simple(origin, open_map, back, site),
                exit=simple(origin, depart, site, goal))


def masks(theta, seeds, pad=1, radius=3.):
    shapes = []
    for posture in seeds:
        k = np.zeros((151, 151), bool)
        for delta in ([0.] if radius == 0. else [-radius, 0., radius]):
            k |= K('basket_woven', head(theta + delta), posture, True)
        if pad: k = ndi.binary_dilation(k, np.ones((3, 3), bool), iterations=pad)
        shapes.append(k)
    return shapes


def try_one(ctx, track, heading, tag):
    s, g, req, occ, free, bank, skill, extra = ctx
    c = np.array(track['xy'])
    theta = track['yaw']
    asset = track['asset']
    start = np.array(req['start_position_m'][:2])
    goal = np.array(req['goal_position_m'][:2])
    yaw = math.degrees(req['start_yaw_rad'])
    d = rot(heading)[:, 0]
    offset = rot(heading) @ np.asarray(skill['object_position'][:2])
    pick = c - offset
    approach = pick - d * .18
    stow = rotate(bank['rest'], heading)
    first = rotate(bank['rest'], yaw)
    turn = np.zeros_like(stow)
    diff = head(heading - yaw)
    for a in np.linspace(yaw, yaw + diff, 1 + max(2, int(abs(diff) / 3))):
        turn |= rotate(bank['rest'], a)
    arc = rotate(bank['lean'], heading)
    fold = rotate(bank['fold'], heading)
    arms = rotate(bank['open'], heading)
    loaded = loaded_envelope(rotate(bank['high'], heading), offset, theta)

    def free_for(m):
        return free & ~dilated(occ, m)

    def raw(m):
        return stamp(free_for(m), masks(theta, [m], 1, 0.)[0], g, c)

    initial = raw(first)
    rotate_room = raw(turn)
    seeds = stow, arms, fold
    room = [free_for(v) for v in seeds]
    wide, opened, expand = room
    initial_masks = masks(theta, seeds, 1, 0.)
    ingress, open_area, bays = [stamp(w, k, g, c) for w, k in zip(room, initial_masks)]
    carry = free_for(loaded)
    reach = free_for(arc)
    a = s.cell(start)
    b = s.cell(approach)
    p = s.cell(pick)
    final = s.cell(goal)
    screen = dict(task=req['id'],
                  key=track['track'],
                  orientation=tag,
                  heading=heading,
                  initial=int(initial[a]),
                  approach=int(open_area[b]),
                  near=int(valid(opened, line(g, approach, pick - approach))),
                  reach=int(reach[p]),
                  load=int(carry[p]),
                  goal=int(wide[final]),
                  turn=0,
                  bay=0,
                  tested=0,
                  exits=0,
                  choice=None)
    needed = ['initial', 'approach', 'near', 'reach', 'load', 'goal']
    if not all(screen[z] for z in needed): return screen, None
    start_zone = component(initial, a)
    from_arm = component(open_area, b)
    common = start_zone & rotate_room
    labels = cv2.connectedComponents(ingress.astype('u1'), connectivity=4)[1]
    reachable = np.isin(labels, np.unique(labels[common])) & ingress
    if not reachable.any(): return screen, None
    screen['turn'] = 1
    site = approach_bay(g, reachable, from_arm, bays, approach)
    if site is None: return screen, None
    screen['bay'] = 1
    point_turn = pick_turn(s, start, site, initial, ingress, rotate_room)
    body = component(carry, p)
    clear = ndi.distance_transform_edt((wide & reach & carry)) * .03
    guard = masks(theta, seeds, extra, 7.)
    candidates = np.argwhere(body & reach & wide)
    step = (candidates - np.array(p))[:, ::-1] * P
    cost = np.linalg.norm(step, axis=1)
    ok = (cost >= .15) & (cost <= 1.65)
    candidates = candidates[ok]
    step = step[ok]
    cost = cost[ok]
    if not len(step): return screen, None
    rank = cost - .16 * np.minimum(clear[tuple(candidates.T)], .4) + .06 * np.abs(
        step @ d) / np.maximum(cost, 1e-6)
    best = None
    seen = set()
    for i in rank.argsort(kind='stable'):
        delta = step[i]
        trial = tuple(np.rint(delta / (P * 2)).astype(int))
        if trial in seen: continue
        seen.add(trial)
        drop = pick + delta
        landing = c + delta
        back = approach + delta
        if not (0 <= s.cell(landing)[0] < wide.shape[0]): continue
        screen['tested'] += 1
        if not (body[s.cell(drop)] and wide[s.cell(back)] and reach[s.cell(drop)]): continue
        if not valid(carry, line(g, pick, delta)): continue
        last = after(room, g, guard, landing, drop, back, start, goal, None)
        if last is None: continue
        screen['exits'] += 1
        quality = rank[i] + .08 * last - .32 * min(.26, clear[s.cell(drop)])
        if best is None or quality < best[0]: best = (quality, landing, drop, back, cost[i])
        if screen['exits'] >= 16: break
    if best is None: return screen, None
    _, landing, drop, back, distance = best
    planned = after(room, g, guard, landing, drop, back, start, goal, None, True)
    h1 = simple(g, initial, start, point_turn)
    h2 = simple(g, ingress, point_turn, site)
    extended = simple(g, open_area, site, approach)
    h3 = planned['exit']
    layers = dict(origin=g,
                  stowed=wide,
                  opened=opened,
                  fold=expand,
                  rest=stow,
                  arms=arms,
                  expand=fold,
                  first=initial,
                  ingress=ingress,
                  approach=open_area,
                  turn=rotate_room,
                  arc=reach,
                  carry=carry)
    screen['choice'] = distance
    result = dict(task=req['id'],
                  scene=req['id'][:3],
                  asset=asset,
                  key=track['track'],
                  pick=pick,
                  expected_xy=c,
                  object_yaw_deg=theta,
                  base_yaw_deg=heading,
                  stand=approach,
                  unfold_xy=site,
                  open_path=extended,
                  turn=point_turn,
                  orientation=tag,
                  drop=drop,
                  landing=landing,
                  retreat=back,
                  planned=planned,
                  start=start,
                  goal=goal,
                  yaw_rad=req['start_yaw_rad'],
                  entry=h1,
                  ingress=h2,
                  egress=h3,
                  distance_m=distance,
                  additional_cells=extra,
                  source_views=track['measurement']['views'],
                  spread_mm=track['pair_spread_mm'],
                  physical_execution_authorized=False)
    return screen, (result, layers)


class Survey:

    def __init__(self, s, fields):
        self.s = s
        self.scene = s
        self.layers = fields['bands'].copy()
        assert self.layers.dtype == np.bool_
        full = self.layers.any(0)
        self.fix = s.base['blocked'] | full | fields['low']
        self.free = s.base['nominal'] & (ndi.distance_transform_edt(~self.fix) * P > .36)
        self.layers |= (s.base['blocked'] & ~full)[None, :, :]
        self.layers[0] |= fields['low']
        self.other = []
        for v in s.items:
            a = obstacle(v.asset, round(v.yaw, 3))
            self.other.append(np.stack([planner.stamp(self.fix.shape, b, s.cell(v.xy)) for b in a]))
        with np.load(LIB / 'envelope.npz') as f:
            self.bank = {k: f[k] for k in f}

    def context(self, j):
        keep = self.free.copy()
        occupied = self.layers.copy()
        for k in range(len(self.other)):
            if k != j:
                occupied |= self.other[k]
                keep &= ~self.s.masks[k]['nominal']
        return occupied, keep

    def probe(self, q, task, track):
        sets = q['sets']['guard']
        out = []
        candidates = []
        if not sets or len(sets[0]) != 1:
            return dict(checked=False,
                        choices=[],
                        proposal=None,
                        status='no_single_selection',
                        physical_execution_authorized=False)
        for key, in sets:
            v = track[key]
            j = next(i for i, a in enumerate(self.s.items) if a.key == key)
            occ, free = self.context(j)
            skill = library()
            ctx = self.s, self.s.origin, task, occ, free, self.bank, skill, 2
            for mode, flip in [('primary', 0.), ('opposite_hypothesis', 180.)]:
                heading = head(v['yaw'] - skill['object_yaw_deg'] + flip)
                info, res = try_one(ctx, v, heading, mode)
                out.append(info)
                if res: candidates.append(res[0])
        proposal = min(candidates, key=lambda v:
                       (v['orientation'] != 'primary', v['distance_m'])) if candidates else None
        return dict(checked=True,
                    choices=out,
                    proposal=proposal,
                    status='posture_candidate' if candidates else 'seek_another_stance',
                    physical_execution_authorized=False)
