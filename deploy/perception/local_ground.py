"""Estimate the floor under a local LiDAR scan in experiment coordinates."""
import numpy as np


class LocalGround:
    def __init__(self):
        self.plane = None
        self.last_fit_xy = None

    def _floor_z_at(self, xy):
        if self.last_fit_xy is None or np.linalg.norm(xy - self.last_fit_xy) > 2.:
            return None
        return float(xy @ self.plane[:2] + self.plane[2])

    def base_height(self, position):
        """Vertical clearance at the current pose. Experiment Z=0 is the calibrated startup floor."""
        floor_z = self._floor_z_at(np.asarray(position[:2]))
        return float(position[2]) - (0. if floor_z is None else floor_z)

    def update(self, points, position):
        xy = np.asarray(position[:2])
        reference = self._floor_z_at(xy)
        if reference is None:
            # Sparse scans can reuse a nearby fit, but not one from another room.
            self.plane = self.last_fit_xy = None
            reference = 0.
        delta = points[:, :2] - xy
        radius = np.linalg.norm(delta, axis=1)
        near = ((radius >= .65) & (radius <= 4.) & (points[:, 2] < position[2] - .16)
                & (abs(points[:, 2] - reference) <= .10 + .06 * radius))
        samples = points[near]
        if len(samples) < 16:
            return

        # Give each 25 cm patch one low return. A dense vertical face must
        # not outweigh floor returns spread across the hallway.
        cells = np.floor(samples[:, :2] / .25).astype(int)
        order = np.lexsort((samples[:, 2], cells[:, 1], cells[:, 0]))
        starts = np.flatnonzero(np.r_[True, np.any(np.diff(cells[order], axis=0), axis=1)])
        counts = np.diff(np.r_[starts, len(order)])
        low = samples[order[starts + counts // 5]]
        local_xy = low[:, :2] - xy
        design = np.column_stack((local_xy, np.ones(len(low))))
        z = low[:, 2]
        residual = z - np.median(z)
        for tolerance in (.065, .035, .018):
            inliers = abs(residual) <= tolerance
            if inliers.sum() < max(16, .45 * len(low)):
                return
            plane = np.linalg.lstsq(design[inliers], z[inliers], rcond=None)[0]
            residual = z - design @ plane

        support = local_xy[inliers]
        spread = np.linalg.svd(support - support.mean(axis=0), compute_uv=False)
        if (spread[-1] < .40 * np.sqrt(len(support)) or np.linalg.norm(support, axis=1).min() > 2.25
                or np.linalg.norm(plane[:2]) > .06 or abs(plane[2] - reference) > .09
                or np.count_nonzero(residual < -.035) > .15 * len(low)):
            return
        # Map queries use world XY. Keep the last accepted coefficients intact
        # when a new scan only sees a wall or the top of an object.
        plane[2] -= xy @ plane[:2]
        self.plane, self.last_fit_xy = plane, xy.copy()
