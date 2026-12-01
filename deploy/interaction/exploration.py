"""Compare observations available before and after moving one registered carton."""
from copy import copy
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.ndimage import binary_dilation, label

from grutopia_extension.interactive_navigation.mapping import AStarMapPlanner


@dataclass(frozen=True)
class PushContinuation:
    route_m: float
    cost: float
    frontier_xy: tuple = None
    unknown_xy: tuple = None


def reachable_floor(blocked, start):
    components, _ = label(~blocked)
    component = components[start]
    return (components == component) if component else np.zeros_like(blocked)


class ExplorationPushRoutes:
    """A planning snapshot. Hypothetical box poses never enter the navigation map."""

    def __init__(self, layers, selector, start, goal, boxes):
        self.layers = copy(layers)
        self.planner = self.layers.planner = layers.predicted_route_planner()
        self.planner.planning_observed = layers.global_observed
        self.planner.free &= layers.global_observed
        self.grid = layers.frontier_grid()
        self.start, self.goal = start, goal
        goal_cell = self.planner.cell(goal)
        self.goal_observed = self.planner.valid_cell(goal_cell) and layers.global_observed[goal_cell]
        self.boxes, self.selector = boxes, selector
        self.blocked = self.planner.blocked(boxes)
        self.before = reachable_floor(self.blocked, self.planner.cell(start))
        self.unknown = ~self.grid.observed & ~self.grid.occupied_mask()
        # If both sides of the carton already lead to the same unexplored room,
        # merely uncovering its own footprint is no reason to push.
        regions, _ = label(self.unknown)
        accessible = np.unique(regions[binary_dilation(self.before) & self.unknown])
        self.unreached_unknown = self.unknown & ~np.isin(regions, accessible)
        self.without_box = {}

    def after_push(self, box, destination, direction, extent, profile):
        p = self.planner
        # A push must connect to the robot's existing component through this box.
        # A parking pose across a solid wall cannot establish reachability.
        if box.id not in self.without_box:
            blocked = p.blocked(self.boxes, omit=box.id)
            self.without_box[box.id] = blocked, reachable_floor(blocked, p.cell(self.start))
        unobstructed, connected = self.without_box[box.id]
        contact = np.asarray(box.xy) - direction*(extent + profile.nose_offset_m)
        stopped = destination - direction*(extent + profile.nose_offset_m)
        first, last = p.cell(contact), p.cell(stopped)
        if not p.valid_cell(first) or not p.valid_cell(last) or not connected[first]:
            return None
        if not AStarMapPlanner.segment_clear(first, last, unobstructed):
            return None
        parked = replace(box, xy=tuple(destination))
        after = [parked if item.id == box.id else item for item in self.boxes]
        reachable = reachable_floor(p.blocked(after), last)
        goal_cell = p.cell(self.goal)
        if self.goal_observed and not self.before[goal_cell] and reachable[goal_cell]:
            path = p.path(stopped, self.goal, after)
            if path:
                length = p.length(stopped, path)
                return PushContinuation(length, length)

        # Require a newly reachable, observed stance next to real unknown space.
        # It must either be in a previously disconnected free component or
        # expose an unknown region that no reachable stance bordered before.
        unknown = self.unknown & ~p.box_mask(parked)
        far_floor = ~self.blocked & binary_dilation(unknown)
        new_unknown = self.unreached_unknown & unknown
        new_edge = binary_dilation(new_unknown)
        sites = reachable & ~self.before & (far_floor | new_edge)
        if not sites.any():
            return None
        cells = self.selector.available_frontier_cells(self.layers, self.grid, self.start, np.argwhere(sites))

        def viewpoints():
            for row, col in cells:
                edges = unknown if far_floor[row, col] else new_unknown
                for r, c in ((row-1, col), (row+1, col), (row, col-1), (row, col+1)):
                    if 0 <= r < edges.shape[0] and 0 <= c < edges.shape[1] and edges[r, c]:
                        yield (row, col), (r, c)
                        break
        self.layers.robot_yaw = math.atan2(direction[1], direction[0])
        choices = self.selector.frontier_choices(self.layers, self.grid, stopped, self.goal, after, viewpoints())
        if choices:
            cost, xy, _, path, edge = min(choices, key=lambda choice: choice[0])
            return PushContinuation(p.length(stopped, path), cost, tuple(xy), self.grid.cell_to_world(edge))
        return None
