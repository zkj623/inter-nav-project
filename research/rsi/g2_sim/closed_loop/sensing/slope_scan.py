"""Virtual near-field depth strips; no actor labels except suppression of robot returns.
Use matching edge segments on both sides of the upright basket. Do not require exposed handles.
"""

import math

import numpy as np

from .rim_delta import Compare as Curved


class Compare(Curved):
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
                    table.append(
                        dict(
                            axis=m,
                            side=side,
                            line=float(line),
                            points=len(valid),
                            edge=edge,
                            high=(float(np.quantile([z for j, z in valid], 0.88)) if len(valid) >= 5 else None),
                        )
                    )
        return table

    def compare(self, base, trial):
        out = super().compare(base, trial)
        if not out["accepted"]:
            return out
        xy = []
        dz = []
        for a, b in zip(base, trial):
            if None in (a.get("high"), b.get("high"), a["edge"], b["edge"]):
                continue
            v = [(a["edge"] + b["edge"]) * 0.5, a["line"]]
            xy.append(v if a["axis"] == 0 else v[::-1])
            dz.append(b["high"] - a["high"])
        out["accepted"] = False
        if len(xy) < 18:
            return out
        P = np.array(xy)
        A = np.c_[np.ones(len(xy)), P]
        z = np.array(dz)
        w = np.ones(len(z))
        for _ in range(10):
            delta = np.linalg.lstsq(A * w[:, None], z * w, rcond=1.0e-6)[0]
            err = A @ delta - z
            w = 1.0 / np.sqrt(1.0 + (err / 0.0028) ** 2)
        top = np.asarray(out["delta_xy"])
        floor = top + 0.36 * self.R @ delta[1:]
        inliers = float(np.mean(abs(err) < 0.006))
        out.update(
            accepted=bool(inliers > 0.60 and np.linalg.norm(delta[1:]) < 0.080),
            top_xy=top.tolist(),
            delta_xy=floor.tolist(),
            plane=delta.tolist(),
            peak_samples=len(xy),
            plane_inliers=inliers,
            pivot_estimate_m=float(np.linalg.norm(top - floor)),
        )
        return out
