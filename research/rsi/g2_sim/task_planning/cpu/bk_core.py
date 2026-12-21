"""Marker-free choice of which baskets to move, by which path and where.
Only task endpoints, estimated local tracks, template geometry and the static map.
No dependency on the simulator or any evaluation metadata.
"""
import itertools
import math
from collections import Counter
import numpy as np, cv2
from scipy import ndimage as ndi
import planner
import bk_search as chain

P = .03


def checked(x, msg):
    if not x: raise ValueError(msg)


def scene(req, obs, fields, mesh):
    checked(req['scene'] == obs['scene'] and req['instances'] == len(obs['tracks']) == 3,
            'incomplete scan')
    checked(obs['complete'] and not obs['physical_execution_authorized'], 'deferred scan')
    checked(req['category'] == 'basket_woven' and (mesh is None or mesh.name == 'basket_woven.npz'),
            'template')
    planner.kernels.cache_clear()
    items = []
    for k, v in sorted(obs['tracks'].items()):
        checked(k == v['track'] and k.startswith('B') and v['asset'] == req['category'],
                'ID binding')
        checked(
            v['status'] in ('ordered_review', 'swap_only') and len(v['refined']['used_views']) >= 2
            and not v['physical_execution_authorized'], 'uncertain observation')
        loc = tuple(float(x) for x in v['xy'])
        checked(len(loc) == 2 and np.isfinite([*loc, v['yaw']]).all(), 'coordinate')
        items.append(planner.Instance(k, v['asset'], loc, float(v['yaw'])))
    checked(all(math.dist(a.xy, b.xy) > .24 for a, b in itertools.combinations(items, 2)),
            'unresolved association')
    return planner.Scene(fields, items, None if mesh is None else mesh.parent)


def options(s, walks, floor, mode='nominal'):
    result = {}
    for skip in s.options:
        free = floor.copy()
        for j, z in enumerate(walks):
            if j not in skip: free &= ~z
        result[skip] = cv2.connectedComponents(free.astype('u1'),
                                               connectivity=8 if mode == 'optimistic' else 4)[1]
    return result


def minimum(labels, src, dst):
    answer = []
    for subset, grid in labels.items():
        if answer and len(subset) > len(answer[0]): break
        if grid[src] != 0 and grid[src] == grid[dst]: answer.append(subset)
    return answer


class Strategy(chain.Search):
    """Try minimum-cardinality subsets, then all candidate orderings.

    A plan must keep both the newly placed baskets and the stationary
    baskets on the map. Search depth is capped separately per ordering.
    """

    def __init__(self, s, wall, mesh, uncertain=1, budget=56):
        self.s = s
        self.hidden = set()
        self.blocked = wall.copy()
        self.keys = {v.key: j for j, v in enumerate(s.items)}
        self.origin = [s.cell(o.xy) for o in s.items]
        self.markers = self.origin[:]
        self.kernel = [chain.kernel(mesh, o.yaw) for o in s.items]
        self.landed = [
            chain.landing_envelope(mesh, o.yaw, k) if uncertain else k
            for o, k in zip(s.items, self.kernel)
        ]
        self.wall_bound = ndi.distance_transform_edt(~self.blocked) * P
        self.floor = (self.wall_bound > .36) & s.base['nominal']
        self.sight = self.wall_bound <= .06
        self.budget = budget
        self.memo = {}
        self.axes = list(chain.offsets())
        self.tested = {}
        for mode in ['optimistic', 'nominal']:
            self.tested[mode] = options(s, [m[mode] for m in s.masks], s.base[mode], mode)
        self.tested['guard'] = options(
            s, [planner.stamp(wall.shape, k['walk'], p) for k, p in zip(self.kernel, self.origin)],
            self.floor)
        self.uncertain = bool(uncertain)

    def candidates(self, p, marker, mask, shift):
        assert shift and marker == p
        # The built-in sampler uses distance to a second centre; make both
        # equal to the perceived start to remove any parking cue.
        return [t for t in super().candidates(p, p, mask, True) if t != p]

    def serialize(self, seq):
        z = super().serialize(seq)
        for s in z['stages']:
            s['landing_xy_m'] = self.s.world(s['landing_cell']).tolist()
            s['displacement_m'] = math.dist(s['estimated_xy_m'], s['landing_xy_m'])
        return z

    def solve_request(self, task):
        checked(
            set(task) == {
                'id', 'start_position_m', 'goal_position_m', 'start_yaw_rad', 'goal_tolerance_m'
            }, 'unexpected request input')
        s = self.s
        self.a = s.cell(task['start_position_m'])
        self.g = s.cell(task['goal_position_m'])
        choices = {k: minimum(z, self.a, self.g) for k, z in self.tested.items()}
        names = lambda seq: [s.items[j].key for j in seq]
        lower = {k: [names(q) for q in v] for k, v in choices.items()}
        self.count = Counter()
        log = []
        answer = None
        if choices['guard']:
            for group in choices['guard']:
                for order in itertools.permutations(group):
                    self.attempt = 0
                    seq = self.expand(self.origin[:], self.a, list(order), True)
                    log.append(
                        dict(order=names(order), found=seq is not None, expanded=self.attempt))
                    if seq is not None:
                        answer = self.serialize(seq)
                        break
                if answer: break
        if not choices['guard']: self.count['static_unresolved'] = 1
        if answer is None: decision = 'hold_static' if not choices['guard'] else 'seek_other_dock'
        else: decision = 'review_contacts' if answer['stages'] else 'navigation_review'
        return dict(
            task=task['id'],
            origin=s.origin.tolist(),
            pitch_m=P,
            start=self.a,
            goal=self.g,
            sets=lower,
            attempts=log,
            diagnostic=self.count,
            plan=answer,
            next_step=decision,
            robust_release=self.uncertain,
            physical_execution_authorized=False,
            scope=
            'Set lower bounds assume selected baskets vanish. Geometry chains include every stationary item and every actual proposed landing. Only minimum-size subsets of the guarded projected map enter the motion search. Fixed heading within a transport, no IK or arm trajectory. No assigned marker or actor ID. Alternative release.'
        )
