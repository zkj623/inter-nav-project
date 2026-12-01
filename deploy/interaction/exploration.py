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

    def floor_without(self, box):
        if box.id not in self.without_box:
            blocked = self.planner.blocked(self.boxes, omit=box.id)
            self.without_box[box.id] = blocked, reachable_floor(blocked, self.planner.cell(self.start))
        return self.without_box[box.id]

    def blocking_boxes(self, eligible):
        p = self.planner
        goal = p.cell(self.goal)
        if self.goal_observed and self.before[goal]:
            return []
        blockers = []
        for box in self.boxes:
            if box.id not in eligible:
                continue
            _, opened = self.floor_without(box)
            if self.goal_observed:
                if opened[goal]:
                    blockers.append(box)
                continue
            # For an unseen goal, require newly accessible floor beyond the
            # carton with a better view toward the goal than anywhere we can walk.
            edge = opened & ~self.before & ~p.box_mask(box) & binary_dilation(self.unknown)
            if edge.any() and self.before.any():
                before = np.linalg.norm(np.argwhere(self.before)-goal, axis=1).min()
                after = np.linalg.norm(np.argwhere(edge)-goal, axis=1).min()
                if after + 1 < before:
                    blockers.append(box)
        return blockers

    def box_viewpoint(self, blockers, tried, profile):
        p = self.planner
        best = None
        for tracked in blockers:
            box = p.oriented_box(tracked)
            sight_blocked = ~p.free.copy()
            for other in self.boxes:
                if other.id != box.id:
                    sight_blocked |= p.box_mask(other)
            for i, normal in enumerate(p.push_directions(box)):
                face = np.asarray(box.xy) + normal * box.dimensions[i//2]/2
                for gap in (p.navigation_route_radius, 2*p.navigation_route_radius):
                    xy = face + normal * (profile.nose_offset_m + gap)
                    if any(np.linalg.norm(xy-prev) <= p.navigation_route_radius+.001 for prev in tried.get(box.id, ())):
                        continue
                    cell = p.cell(xy)
                    if not p.valid_cell(cell) or not self.before[cell] or not AStarMapPlanner.segment_clear(
                            cell, p.cell(face), sight_blocked):
                        continue
                    path = p.path(self.start, xy, self.boxes)
                    if path:
                        cost = p.length(self.start, path)
                        if best is None or cost < best[0]:
                            best = cost, box.id, xy, path
                        break
        return best

    def after_push(self, box, destination, direction, extent, profile):
        p = self.planner
        # A push must connect to the robot's existing component through this box.
        # A parking pose across a solid wall cannot establish reachability.
        unobstructed, connected = self.floor_without(box)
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
        goal_blocked_by_box = self.goal_observed and not self.before[goal_cell] and connected[goal_cell]
        choices = self.selector.frontier_choices(self.layers, self.grid, stopped, self.goal, after, viewpoints(),
            max_goal_distance=np.linalg.norm(np.subtract(self.start, self.goal)) if goal_blocked_by_box else None)
        if choices:
            cost, xy, _, path, edge = min(choices, key=lambda choice: choice[0])
            return PushContinuation(p.length(stopped, path), cost, tuple(xy), self.grid.cell_to_world(edge))
        return None
