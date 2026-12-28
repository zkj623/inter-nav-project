"""Virtual near-field depth strips; no actor labels except suppression of robot returns.
Use matching edge segments on both sides of the upright basket. Do not require exposed handles.
"""

import math

import numpy as np


class Compare:
    def __init__(self, query, center, yaw):
        self.center = np.array(center)
        self.R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        self.query = query
        self.steps = np.arange(0.238, 0.104, -0.0015)
        self.lines = np.array([-0.145, -0.128, -0.111, -0.094, -0.077, 0.077, 0.094, 0.111, 0.128, 0.145])

    def scan(self, guess):
        guess = np.asarray(guess)
        table = []
        for m in range(2):
            for side in (-1.0, 1.0):
                for line in self.lines:
                    pts = np.stack([side * self.steps, np.full(len(self.steps), line)], axis=1)
                    if m == 1:
                        pts = pts[:, ::-1]
                    xy = pts @ self.R.T + guess
                    valid = []
                    for j, p in enumerate(xy):
                        h = self.query.raycast_closest((float(p[0]), float(p[1]), 0.518), (0.0, 0.0, -1.0), 0.25)
                        if (
                            not h.get("hit")
                            or str(h.get("rigidBody", "")).startswith("/robot")
                            or str(h.get("collision", "")).startswith("/robot")
                        ):
                            continue
                        z = 0.518 - float(h["distance"])
                        if 0.297 < z < 0.391:
                            valid.append((j, z))
                    accepted = [v for k, v in enumerate(valid) if k + 2 < len(valid) and valid[k + 2][0] - v[0] <= 3]
                    edge = (
                        None if not accepted else float(pts[accepted[0][0], m] + self.R[:, m] @ (guess - self.center))
                    )
                    table.append(dict(axis=m, side=side, line=float(line), points=len(valid), edge=edge))
        return table

    def compare(self, base, trial):
        sides = []
        errs = []
        means = []
        for m in range(2):
            for sign in (-1.0, 1.0):
                values = []
                for p, q in zip(base, trial):
                    if p["axis"] == m and p["side"] == sign and p["edge"] is not None and q["edge"] is not None:
                        values.append(q["edge"] - p["edge"])
                sides.append(len(values))
                if values:
                    med = np.median(values)
                    err = np.median(abs(np.array(values) - med))
                    means.append(float(med))
                    errs.append(float(err))
                else:
                    means.append(None)
                    errs.append(None)
        z = dict(count=sides, edges_m=means, median_error_m=errs, accepted=False)
        if min(sides) < 4 or max(errs) > 0.005:
            return z
        if np.max(abs(np.diff(np.reshape(means, (2, 2)), axis=1))) > 0.014:
            return z
        shift = np.array(means).reshape(2, 2).mean(1)
        z.update(accepted=True, delta_xy=(self.R @ shift).tolist())
        return z

    def assess(self, before, after, vector, confidence):
        delta = self.compare(before, after)
        check = dict(edge_motion=delta, contact_fraction=confidence, success=False)
        if delta["accepted"]:
            v = np.asarray(vector)
            e = v / np.linalg.norm(v)
            s = np.array(delta["delta_xy"])
            progress = float(s @ e)
            cross = float(np.linalg.norm(s - progress * e))
            check.update(
                forward_m=progress,
                lateral_m=cross,
                success=bool(0.004 <= progress <= 0.021 and cross < 0.013 and confidence >= 0.60),
            )
        return check
