"""Public-state planners for fixed-yaw reachability. Grid hazard tests use object estimates only."""

import numpy as np
from v1_s10_graph import component

from .stage_adapter import after, masks, point, setup, simple, stamp


def initial_path(plan, layerfile, xy, angle, location, margin=1):
    setup()
    with np.load(layerfile) as w:
        grid = w["stowed"]
        seed = w["rest"]
        origin = w["origin"]
    mask = masks(angle, [seed], margin, 0.0)[0]
    occ = stamp(grid, mask, origin, xy)
    s = point(origin, location)
    g = point(origin, plan["goal"])
    linked = bool(occ[s] and occ[g] and component(occ, s)[g])
    out = dict(
        free=linked,
        margin_cells=margin,
        location=list(map(float, location)),
        goal=plan["goal"],
        orientation_deg=plan["base_yaw_deg"],
        start_free=bool(occ[s]),
        end_free=bool(occ[g]),
    )
    if linked:
        out["route"] = simple(origin, occ, np.asarray(location), np.asarray(plan["goal"]))
    return out


def fixed_plan(plan, layerfile):
    setup()
    with np.load(layerfile) as w:
        group = [w[s] for s in ("rest", "arms", "expand")]
        world = [w[s] for s in ("stowed", "opened", "fold")]
        origin = w["origin"]
    a = after(
        world,
        origin,
        masks(plan["object_yaw_deg"], group, 1, 0.0),
        plan["landing"],
        plan["drop"],
        plan["retreat"],
        plan["start"],
        plan["goal"],
        None,
        True,
    )
    return bool(a is not None)
