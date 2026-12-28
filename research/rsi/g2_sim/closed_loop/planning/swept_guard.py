"""Analytic segment vs inflated occupied grid cells.
The route is a polyline of the robot base centre. Every occupied square has a
15 mm half edge, plus a configurable tracking reserve in the map coordinates.
Tangency counts as an intersection. No fitting to a measured path is used by checks.
"""

import numpy as np

P = 0.03


def maps(layer, obs):
    from .stage_adapter import masks, setup, stamp

    setup()
    with np.load(layer) as t:
        o = t["origin"]
        s = t["stowed"]
        b = t["rest"]
    hull = masks(obs["yaw"], [b], 1, 0.0)[0]
    area = stamp(np.ones_like(s, dtype=bool), hull, o, obs["xy"])
    return o, s, area


def centers(o, free, path, pad=0.195):
    # By construction no part of the padded polyline can reach a cell outside these bounds.
    lo = np.floor((np.min(path, axis=0) - o - pad) / P).astype(int)
    hi = np.ceil((np.max(path, axis=0) - o + pad) / P).astype(int)
    lo = np.maximum(lo, [0, 0])
    hi = np.minimum(hi, free.shape[::-1])
    if np.any(hi <= lo):
        raise ValueError("path outside map")
    return (np.argwhere(~free[lo[1] : hi[1], lo[0] : hi[0]])[:, ::-1] + lo) * P + o


def crossings(a, b, cells, pad=0.0):
    v = b - a
    limit = P * 0.5 + pad + 1e-9
    active = np.all((cells >= np.minimum(a, b) - limit) & (cells <= np.maximum(a, b) + limit), axis=1)
    y = cells[active]
    if not len(y):
        return np.empty((0, 2), float)
    low = np.zeros(len(y))
    high = np.ones(len(y))
    for i in range(2):
        if abs(v[i]) < 1e-12:
            continue
        lower = (y[:, i] - limit - a[i]) / v[i]
        upper = (y[:, i] + limit - a[i]) / v[i]
        low = np.maximum(low, np.minimum(lower, upper))
        high = np.minimum(high, np.maximum(lower, upper))
    valid = low <= high
    return np.column_stack([low[valid], high[valid]])


def measures(wp, obstacles, pad=0.0):
    records = []
    for i, (a, b) in enumerate(zip(wp, wp[1:])):
        hits = crossings(a, b, obstacles, pad)
        if not len(hits):
            continue
        previous = -1.0
        dist = 0.0
        for u, v in sorted(hits.tolist()):
            dist += max(0.0, v - max(previous, u))
            previous = max(previous, v)
        records.append((i, dist * np.linalg.norm(b - a)))
    return records


def valid(a, b, obstacles, pad=0.006):
    return len(crossings(a, b, obstacles, pad)) == 0


def protect(route, layer, measurement, plan, allowance=0.012):
    """Shift one adjacent vertex if a measured obstacle has insufficient tracking allowance.
    The static maps, contact monitoring and required destination are never modified.
    Keep the existing polyline when no feasible correction exists and mark it explicitly.
    """
    from .track_spread import strip_clearance
    from .wheel_tracks import acquire, margin, offsets

    o, s, area = maps(layer, measurement)
    path = np.array(route["waypoints"], float)
    # The nearest candidate is at most 50 mm from the original vertex.
    occ = centers(o, area, path)
    static = centers(o, s, path)
    initial = measures(path, occ, allowance)
    note = dict(
        allowance_m=allowance, original=list(int(i) for i, w in initial), changed=False, remaining=None, edits=[]
    )
    if not initial:
        note["remaining"] = []
        return dict(route, tracking_reserve=note)
    rules = acquire(plan["scene"])
    axles = offsets(plan)

    def rim(a, b):
        return margin(a, b, axles, rules), strip_clearance(a, b, axles, rules)

    def ok_pair(a, b, metrics):
        if not valid(a, b, occ, allowance) or not valid(a, b, static, allowance):
            return False
        m0, m1 = rim(a, b)
        return m0 >= min(0.012, metrics[0]) - 1e-6 and m1 >= min(0.006, metrics[1]) - 1e-6

    def norm(x):
        return float(np.linalg.norm(x))

    for i, _ in initial:
        if valid(path[i], path[i + 1], occ, allowance):
            continue
        choices = []
        for j in (i, i + 1):
            if j < 1 or j + 1 == len(path):
                continue
            a, b, c = path[j - 1 : j + 2]
            old = norm(b - a) + norm(c - b)
            m1 = rim(a, b)
            m2 = rim(b, c)
            for u in range(-10, 11):
                for v in range(-10, 11):
                    if u * u + v * v > 100:
                        continue
                    shift = 0.005 * np.array([u, v])
                    p = b + shift
                    if not ok_pair(a, p, m1) or not ok_pair(p, c, m2):
                        continue
                    size = norm(p - a) + norm(c - p)
                    if min(norm(p - a), norm(c - p)) < 0.03 or size > old + 0.035:
                        continue
                    choices.append((norm(shift) + max(size - old, 0.0), j, p.tolist(), size - old))
        # A line close to a corner can require moving both endpoints in the same
        # direction. Shift along its normal, preserving all three local segments.
        if not choices and i > 0 and i + 2 < len(path):
            a, b, c, d = path[i - 1 : i + 3]
            direction = c - b
            if norm(direction) < 0.15:
                continue
            perpendicular = np.array([-direction[1], direction[0]]) / norm(direction)
            old = norm(b - a) + norm(c - b) + norm(d - c)
            m0 = rim(a, b)
            m1 = rim(b, c)
            m2 = rim(c, d)
            options = []
            for sign in (-1, 1):
                offsets1 = []
                offsets2 = []
                for amount in np.arange(0.0025, 0.05001, 0.0025):
                    shift = sign * amount * perpendicular
                    if norm(b + shift - a) >= 0.03 and ok_pair(a, b + shift, m0):
                        offsets1.append((amount, b + shift))
                    if norm(d - c - shift) >= 0.03 and ok_pair(c + shift, d, m2):
                        offsets2.append((amount, c + shift))
                for s1, q1 in offsets1:
                    for s2, q2 in offsets2:
                        if not ok_pair(q1, q2, m1):
                            continue
                        ext = norm(q1 - a) + norm(q2 - q1) + norm(d - q2) - old
                        if ext > 0.035:
                            continue
                        options.append((s1 + s2 + max(ext, 0.0), q1.tolist(), q2.tolist(), ext))
            if options:
                _, q1, q2, ext = min(options)
                note["edits"].append(
                    dict(
                        index=[i, i + 1],
                        previous=[b.tolist(), c.tolist()],
                        now=[q1, q2],
                        added_m=ext,
                        choices=len(options),
                    )
                )
                path[i : i + 2] = [q1, q2]
        if not choices:
            continue
        _, j, p, ex = min(choices)
        note["edits"].append(dict(index=j, previous=path[j].tolist(), now=p, added_m=ex, choices=len(choices)))
        path[j] = p
    note.update(remaining=[int(i) for i, w in measures(path, occ, allowance)], changed=bool(note["edits"]))
    return dict(
        route,
        waypoints=path.tolist(),
        length_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
        tracking_reserve=note,
    )
