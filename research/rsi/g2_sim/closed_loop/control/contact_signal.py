"""Turnaround in vertical tracking residual during a commanded descent.
Input is 20 Hz measured TCP z, command z and remaining nominal stroke only.
"""

import numpy as np


class Landing:
    def __init__(self):
        self.values = []
        self.consecutive = 0

    def add(self, command_z, measured_z, remaining_mm):
        c = np.array(command_z)
        m = np.array(measured_z)
        dz = m - c
        avg = float(np.mean(dz))
        self.values.append((float(np.mean(c)), float(np.mean(m)), avg))
        row = dict(rise_error_mm=dz.tolist(), command_mm=c.tolist(), measured_mm=m.tolist(), remaining_mm=remaining_mm)
        positive = False
        if len(self.values) >= 5 and remaining_mm <= 32.0:
            cb, mb, old = self.values[-4]
            dc = cb - float(c.mean())
            dy = mb - float(m.mean())
            growth = avg - old
            near = min(v[2] for v in self.values[-9:])
            # Positive compression plus slower motion than commanded.
            positive = bool(dc > 0.30 and growth > 0.20 and dy < 0.86 * dc and avg > near + 0.24 and avg > 2.0)
            row.update(compression_mm=growth, command_descent_mm=dc, actual_descent_mm=dy, bias_mm=near)
        self.consecutive = self.consecutive + 1 if positive else 0
        row.update(vote=positive, stop=self.consecutive >= 2)
        return row
