"""Local geometry verification from a calibrated synthetic range head.
Only depth, camera intrinsics, and base pose enter perception. The PhysX hit
actor is used solely to discard robot returns. Never supply primitive labels.
"""

import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["ROOT"])


def scan(query, packet_dir, frame, pos, R, pitch, width=256, height=160):
    # Calibrated virtual range camera mounted just ahead of the robot body.
    packet_dir.mkdir(parents=True, exist_ok=True)
    eye = pos + R @ np.array([0.40, 0.0, 1.33])
    down = np.deg2rad(pitch)
    look = R @ np.array([np.cos(down), 0.0, -np.sin(down)])
    right = R @ np.array([0.0, -1.0, 0.0])
    axes = np.column_stack((right, np.cross(look, right), look))
    f = width * 0.49
    cx = width * 0.5
    cy = height * 0.5
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    v, u = np.mgrid[:height, :width]
    optical = np.stack([(u + 0.5 - cx) / f, (v + 0.5 - cy) / f, np.ones_like(u)], axis=-1).reshape(-1, 3)
    lengths = np.linalg.norm(optical, axis=1)
    directions = (optical / lengths[:, None]) @ axes.T
    depth = np.full(len(directions), np.inf, "f4")
    origin = tuple(eye)
    for k, d in enumerate(directions):
        h = query.raycast_closest(origin, tuple(d), 3.25)
        if (
            not h.get("hit")
            or str(h.get("rigidBody", "")).startswith("/robot")
            or str(h.get("collision", "")).startswith("/robot")
        ):
            continue
        depth[k] = np.dot(np.array(h["position"]) - eye, look)
    dest = packet_dir / ("v%02d.npz" % frame)
    np.savez_compressed(dest, K=K, depth_m=depth.reshape(height, width), camera_to_world=axes, eye=eye)
    print("RANGE_SCAN", dest.name, pitch, int(np.isfinite(depth).sum()), flush=True)
    return dest
