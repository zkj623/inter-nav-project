"""Verticalized local two-hand controller initialized by live ACT in the clearance region.
Input is only measured chassis state, FK, range-registered center, wrist observations and calibration.
"""

import math

import numpy as np


def base_matrix():
    A = np.eye(4)
    A[2, 3] = 0.0404
    return A


def center_from_pose(xy, yaw_deg, bp, br):
    p = (np.asarray(xy) - np.asarray(bp[:2])) @ br[:2, :2]
    delta = (math.radians(float(yaw_deg)) - math.atan2(br[1, 0], br[0, 0])) % np.pi - np.pi * 0.5
    return p, delta


def fuse(points, anchor):
    correction = np.zeros(2)
    rec = dict(method="range head", anchor_mm=(1000.0 * anchor).tolist(), accepted_wrist=len(points))
    if len(points) >= 3:
        raw = np.array(points[-5:]) * 0.001
        mid = np.median(raw, axis=0)
        mad = np.median(np.abs(raw - mid), axis=0)
        rec.update(mad_mm=(1000.0 * mad).tolist(), wrist_mm=(1000.0 * mid).tolist())
        if mad[1] < 0.0017 and abs(mid[1] - anchor[1]) < 0.007:
            correction[1] = np.clip(0.74 * (mid[1] - anchor[1]), -0.004, 0.004)
            rec.update(method="depth and stable lateral wrist pair")
    rec.update(shift_mm=(correction * 1000.0).tolist())
    return anchor + correction, rec


def terminal(kin, seed, nominal, center, yaw, angle=-23.0, width=0.397, z=0.425):
    from scipy.spatial.transform import Rotation

    base = base_matrix()
    tcp = np.eye(4)
    tcp[2, 3] = 0.13
    B = kin.fk(nominal, base)
    alignment = Rotation.from_euler("z", yaw).as_matrix()
    goals = []
    for i, side in enumerate("lr"):
        sign = (-1) ** i
        current = B["arm_" + side + "_end_link"] @ tcp
        local = Rotation.from_euler("x", angle * sign, degrees=True).as_matrix()
        turn = np.diag([-1.0, -1.0, 1.0]) if side == "l" else np.eye(3)
        H = np.eye(4)
        H[:3, :3] = alignment @ local @ current[:3, :3] @ turn
        H[:2, 3] = center + alignment[:2, 1] * (sign * width * 0.5)
        H[2, 3] = z
        goals.append(H)
    report = []
    q = seed.copy()
    poses = []
    for offset in [0.080, 0.040, 0.0, *0.025 * np.arange(1, 9)]:
        for j, side in enumerate("lr"):
            h = goals[j].copy()
            h[2, 3] += offset
            q, e, r = kin.solve(side, h, q, base, tcp)
            report.append(dict(side=side, dz=float(offset), mm=float(e * 1000.0), angle=float(r)))
        poses.append(q.copy())
    detail = dict(
        tip_angle=angle,
        width=width,
        z=z,
        center=np.asarray(center).tolist(),
        yaw=float(yaw),
        max_ik_mm=max(w["mm"] for w in report),
        max_ik_rad=max(w["angle"] for w in report),
        approach_jump=max(abs(float(poses[0][k] - seed[k])) for k in q if "arm_" in k),
        residual=report,
    )
    return poses, detail


def fingers(q, s):
    v = q.copy()
    for n in ("idx31_gripper_l_inner_joint1", "idx71_gripper_r_inner_joint1"):
        v[n] = s
    return v
