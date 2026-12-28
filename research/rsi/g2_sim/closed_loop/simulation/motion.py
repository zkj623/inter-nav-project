"""Numerical primitives shared by the simulator and its controllers."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

DT = 1.0 / 120


class Stop(RuntimeError):
    """An anticipated safety or task stop. The caller must still flush evidence."""


def rot(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def tilt(r):
    return math.degrees(math.acos(float(np.clip(r[2, 2], -1, 1))))


def s7(u):
    return u**4 * (35 + u * (-84 + u * (70 - 20 * u)))


def d7(u):
    return 140 * u**3 * (1 - u) ** 3


def yawof(r):
    return math.atan2(r[1, 0], r[0, 0])


def vec(nums):
    return [float(k) for k in nums]


def bilateral(state):
    return all(any(t.startswith("gripper_" + s + "_") for t in state["fingers"]) for s in "lr")


def toward(start, target, distance):
    shift = np.subtract(target, start)[:2]
    return np.asarray(start)[:2] + distance * shift / np.linalg.norm(shift)


def wheel_command(drive, offset, current: float, lower: float, upper: float) -> tuple[float, float]:
    """Return steering radians and rolling rad/s at one wheel's base-frame offset.

    The same ground velocity can be realized by turning the steering axis by pi
    and reversing wheel direction. Choose the nearest feasible steering angle.
    """
    v, side, omega = drive
    x, y = offset
    vx, vy = v - omega * y, side + omega * x
    heading = math.atan2(vy, vx) if abs(vx) + abs(vy) > 1e-8 else current
    candidates = [heading + k * math.pi for k in range(-2, 3) if lower + 0.01 <= heading + k * math.pi <= upper - 0.01]
    if not candidates:
        raise Stop("no feasible steering angle")
    steering = min(candidates, key=lambda angle: abs(angle - current))
    rolling = math.hypot(vx, vy) / 0.07 * math.cos(steering - heading) * math.cos(steering - current)
    return float(steering), float(rolling)
