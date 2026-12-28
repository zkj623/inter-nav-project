"""Wrist-relative range-strip measurer and physically bounded branch selector for the G2 basket.
Only public geometry, commanded/measured kinematics, impulses on the four physical fingertips and
anonymous rays enter the policy. The ranges approximate vertical optical depth; no segmentation ID.
"""

import math
import os
from pathlib import Path

import numpy as np

from .frozen_observer import nominal, relative, vector, walk


class Weigh:
    def __init__(self, kin, query, pose, angle, span, location):
        self.kin = kin
        self.query = query
        self.origin = np.array(pose, dtype=float)
        self.r = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        self.span = span
        self.frames = []
        self.out = Path(location)
        self.trees = dict(np.load(Path(os.environ["F"]) / "assets/forest.npz", allow_pickle=False))
        self.beams = []
        for sign in [1.0, -1.0]:
            for offset in [-0.112, 0.112]:
                points = np.array(
                    [[offset + s, sign * y] for s in [-0.012, 0.0, 0.012] for y in np.linspace(0.095, 0.208, 22)]
                )
                self.beams.append(points @ self.r.T + self.origin)

    def tools(self, q, T):
        mats = self.kin.fk(q, T)
        return np.array([(mats[f"arm_{side}_end_link"] @ np.array([0.0, 0.0, 0.13, 1.0]))[:3] for side in "lr"])

    def sample(self, t, bp, br, q, setpoint, pad_world):
        T = np.eye(4)
        T[:3, :3] = br
        T[:3, 3] = bp
        tool = self.tools(q, T)
        goal = self.tools(setpoint, T)
        ctrl = np.array([pad_world.get(side, [0.0, 0.0, 0.0]) for side in "lr"], dtype=float)
        ctrl[:, :2] = ctrl[:, :2] @ self.r
        delta = goal - tool
        delta[:, :2] = delta[:, :2] @ self.r
        # Sensor heads are virtual vertical strips on either side of the top rim.
        # Lower supports and robot returns are excluded by visible height or self identity.
        hits = []
        distances = []
        for j, band in enumerate(self.beams):
            z = float(tool[j // 2, 2] + 0.048)
            heights = []
            for x, y in band:
                d = self.query.raycast_closest((float(x), float(y), z), (0.0, 0.0, -1.0), 0.24)
                if not d.get("hit") or str(d.get("rigidBody", "")).startswith("/robot"):
                    continue
                h = z - float(d["distance"])
                if 0.29 <= h <= 0.408:
                    heights.append(h)
            hits.append(len(heights))
            distances.append(float((z - np.percentile(heights, 85)) * 1000.0) if heights else None)
        self.frames.append(
            dict(
                t=t,
                tcp_m=tool.tolist(),
                goal_m=goal.tolist(),
                range_mm=distances,
                points=hits,
                force_xyz=ctrl.tolist(),
                error_mm=(1000.0 * delta).tolist(),
            )
        )

    def decide(self, usable_transfer, mode):
        a = self.frames
        if len(a) != 50:
            raise ValueError(f"Expected 50 vertical-probe frames, got {len(a)}")
        xyz = np.array([r["tcp_m"] for r in a])
        counts = np.array([r["points"] for r in a])
        motor = np.array(
            [np.r_[np.array(r["force_xyz"]).ravel(), np.array(r["error_mm"]).ravel()] for r in a[-40:]], "f"
        )
        out = dict(
            measured=True,
            minimum_samples=int(counts.min()),
            mean_samples=float(counts.mean()),
            tcp_rise_mm=((xyz[-7:, :, 2].mean(0) - xyz[:10, :, 2].mean(0)) * 1000.0).tolist(),
            motion_unknown=False,
            usable_transfer=bool(usable_transfer),
        )
        if counts.min() < 3:
            out.update(action="defer", reason="inadequate anonymous rim returns", motion_unknown=True)
            return out
        distance = np.c_[1000 * xyz[:, :, 2], np.array([r["range_mm"] for r in a])]
        public = dict(layout="open", size=[0.395, 0.415, 0.432], travel=float(self.span))
        g = nominal(public)[None]
        inputs = dict(public=public, motor_history=motor.tolist(), ranges=distance.tolist())
        _, dz, slip = relative(distance[None].astype("f"))
        y = walk(self.trees, "mix_range", vector(g, motor[None], distance[None].astype("f"), True))[0]
        out.update(
            estimated_rise_mm=dz[0].tolist(),
            slip_mm=slip[0].tolist(),
            feasible=float(y[0]),
            carry_score=float(y[1]),
            inputs=inputs,
        )
        from .lift import classify

        action, confirmed = classify(dz[0], out["tcp_rise_mm"], float(y[1]), can_exit=usable_transfer, mode=mode)
        out.update(
            action=action,
            physical_agreement=confirmed,
            reason="range_and_load" if action == "carry" else "needs_contact_test_or_exit",
        )
        return out
