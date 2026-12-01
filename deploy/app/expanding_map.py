"""Extend the deployment grids by whole cells while keeping experiment coordinates fixed."""
from dataclasses import replace
import math

import numpy as np


def _limits(start, cells, resolution):
    # All grid consumers use ceil(span / resolution). Keep a rounding error
    # at the upper edge from introducing a spurious row or column.
    return start, start + (cells - 1e-10)*resolution


def initial_grid(config):
    step = config.grid_resolution
    # Before the first observation only the experiment origin has a cell.
    limits = _limits(-1e-10*step, 1, step)
    return replace(config, x_limits=limits, y_limits=limits)


def _extend_evidence(grid, config, pad):
    grid.config = replace(grid.config, x_limits=config.x_limits, y_limits=config.y_limits)
    grid.observed = np.pad(grid.observed, pad)
    grid.static_occupied = np.pad(grid.static_occupied, pad)
    grid.log_odds = np.pad(grid.log_odds, pad)
    if grid._lidar_free_height_seen is not None:
        grid._lidar_free_height_seen = np.pad(grid._lidar_free_height_seen, ((0, 0), *pad))
    grid.revision += 1


def expand_for_scan(layers, checker, minimum, maximum):
    """Include measured bounds in whole chunks while preserving old cells."""
    cfg = layers.config
    step = cfg.grid_resolution
    chunk = max(1, math.ceil(layers.local_radius / step))

    def extend(limits, cells, lower, upper):
        low = max(0, math.ceil((limits[0] - lower) / (chunk*step))) * chunk
        high = max(0, math.ceil((upper - limits[1]) / (chunk*step))) * chunk
        return (low, high), _limits(limits[0]-low*step, cells+low+high, step)

    rows, cols = layers.observed.shape
    dx, x_limits = extend(cfg.x_limits, cols, minimum[0], maximum[0])
    dy, y_limits = extend(cfg.y_limits, rows, minimum[1], maximum[1])
    if not any((*dx, *dy)):
        return False
    pad = (dy, dx)
    cfg = layers.config = replace(cfg, x_limits=x_limits, y_limits=y_limits)
    planner = layers.planner
    planner.limits = [x_limits, y_limits]
    planner.config = replace(planner.config, x_limits=x_limits, y_limits=y_limits)

    _extend_evidence(layers.evidence, cfg, pad)
    layers.observed = layers.evidence.observed
    for name in ('static_occupied', 'confirmed_box_floor', 'global_observed', '_latest_static',
                 'local_hits', 'stable_obstacles', 'tracked_occupied', 'tracked_sensor_mask', 'global_tracked',
                 'robot_footprint', 'local_window', 'pending_vacated', 'measured_hit', 'measured_free'):
        if hasattr(layers, name):
            setattr(layers, name, np.pad(getattr(layers, name), pad))
    for name, fill in (('occupied_since', np.inf), ('free_since', np.inf), ('seen_time', -np.inf),
                       ('vacated_time', -np.inf), ('hit_time', -np.inf)):
        setattr(layers, name, np.pad(getattr(layers, name), pad, constant_values=fill))
    layers.box_floor_areas = {k: np.pad(v, pad) for k, v in layers.box_floor_areas.items()}
    if hasattr(planner, 'measured_box_cells'):
        planner.measured_box_cells = {k: (xy, np.pad(mask, pad)) for k, (xy, mask) in planner.measured_box_cells.items()}
        planner.mixed_box_cells = {k: np.pad(v, pad) for k, v in planner.mixed_box_cells.items()}
    if checker is not None:
        _extend_evidence(checker.evidence, cfg, pad)
        checker.config = cfg
        checker.update_grid_coordinates()
    planner._global_buffer_exit = None
    layers._bind_local()
    layers.global_revision += 1
    layers.local_revision += 1
    return True
