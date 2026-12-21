"""Known-map G2 interaction screening. No simulator or evaluation labels in the planner."""
from dataclasses import dataclass
from itertools import combinations
from functools import lru_cache
from pathlib import Path
import math
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import cv2

cv2.setNumThreads(1)
R = 0.03


@dataclass(frozen=True)
class Instance:
    key: str
    asset: str
    xy: tuple
    yaw: float


def mesh_geometry(meshfile):
    """Return mesh arrays. Only the built-in example has no asset path."""
    if meshfile is None:
        from demo import cuboid
        return cuboid()
    with np.load(meshfile, allow_pickle=False) as z:
        return z['vertices'].copy(), z['faces']


@lru_cache(maxsize=256)
def kernels(meshfile, yaw):
    points, faces = mesh_geometry(meshfile)
    a = np.radians(yaw)
    c, s = np.cos(a), np.sin(a)
    points[:, :2] = points[:, :2] @ np.array([[c, s], [-s, c]])
    n = int(np.ceil(np.abs(points[:, :2]).max() / R)) + 24
    tri = points[faces]
    keep = (tri[:, :, 2].max(1) > .12)

    def mask(h, radius):
        img = np.zeros((2 * n + 1, 2 * n + 1), np.uint8)
        for p in np.rint(tri[keep & (tri[:, :, 2].min(1) < h), :, :2] / R + n).astype(np.int32):
            cv2.fillConvexPoly(img, p, 1)
        if not img.any(): raise ValueError('No physical geometry ' + str(meshfile))
        return ndi.distance_transform_edt(img == 0) * R <= radius

    return dict(optimistic=mask(.4, .25), nominal=mask(1.8, .36), fit=mask(1.8, .05))


def stamp(shape, mask, cell):
    y, x = cell
    a, b = np.array(mask.shape) // 2
    y0, y1 = max(0, y - a), min(shape[0], y + a + 1)
    x0, x1 = max(0, x - b), min(shape[1], x + b + 1)
    out = np.zeros(shape, bool)
    if y1 > y0 and x1 > x0: out[y0:y1, x0:x1] = mask[y0 - y + a:y1 - y + a, x0 - x + b:x1 - x + b]
    return out


def shortest_route(free, start, goal):
    """8-connected metric, diagonal edge only if both lateral cells are free."""
    cells = np.argwhere(free)
    ids = np.full(free.shape, -1, dtype=np.int32)
    ids[free] = np.arange(len(cells))
    if not free[start] or not free[goal]: return None, None
    rows = []
    cols = []
    costs = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y = cells[:, 0] + dy
        x = cells[:, 1] + dx
        idx = np.flatnonzero((x >= 0) & (x < free.shape[1]) & (y >= 0) & (y < free.shape[0]))
        dest = ids[y[idx], x[idx]]
        keep = dest >= 0
        if dy and dx: keep &= free[cells[idx, 0], x[idx]] & free[y[idx], cells[idx, 1]]
        src = idx[keep]
        dst = dest[keep]
        rows.extend((src, dst))
        cols.extend((dst, src))
        costs.extend([np.full(len(src), R * math.hypot(dx, dy))] * 2)
    g = coo_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(len(cells), ) * 2).tocsr()
    a, b = ids[start], ids[goal]
    dist, pred = dijkstra(g, indices=a, return_predecessors=True)
    if not np.isfinite(dist[b]): return None, None
    path = [b]
    while path[-1] != a:
        path.append(pred[path[-1]])
    return float(dist[b]), cells[path[::-1]]


class Scene:

    def __init__(self, static, objects, library):
        # Static data contains no rasterized dynamic-object placements.
        self.origin = np.array(static['origin'])
        self.base = {k: static[k].copy() for k in ['nominal', 'optimistic', 'blocked']}
        assert abs(float(static['resolution']) - R) < 1e-7
        self.items = objects
        self.masks = []
        self.options = [
            k for n in range(len(objects) + 1) for k in combinations(range(len(objects)), n)
        ]
        for obj in objects:
            path = None if library is None else Path(library) / (obj.asset + '.npz')
            ker = kernels(path, round(obj.yaw, 3))
            self.masks.append({
                name: stamp(self.base['nominal'].shape, v, self.cell(obj.xy))
                for name, v in ker.items()
            })

    def cell(self, xy):
        c = tuple(np.rint((np.array(xy)[:2] - self.origin) / R).astype(int)[::-1])
        if any(k < 0 or k >= n for k, n in zip(c, self.base['nominal'].shape)):
            raise ValueError('Outside map')
        return c

    def world(self, cells):
        return self.origin + np.array(cells)[..., ::-1] * R
