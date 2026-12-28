"""Detect vertical slip from optical ranges and tool motion during a short lift."""

import numpy as np


class Following:
    def __init__(self, baseline):
        self.history = []
        self.hits = 0
        valid = [self.value(x) for x in baseline]
        self.bias = np.mean(valid, axis=0) if len(valid) == 10 and all(t is not None for t in valid) else None

    def value(self, data):
        if min(data["points"]) < 3 or None in data["range_mm"]:
            return
        z = 1000.0 * np.array(data["tcp_m"])[:, 2]
        d = np.array(data["range_mm"]).reshape(2, 2).mean(1)
        return np.stack([z, d])

    def step(self, data):
        v = self.value(data)
        if v is None or self.bias is None:
            self.history.append(dict(t=data["t"], valid=False, stop=True))
            return True
        tcp, slip = v - self.bias
        rim = tcp - slip
        # Repeated loss of more than 1 mm of common motion, or gross slip on both fingers.
        vote = bool(min(tcp) > 2.3 and np.mean(slip) > 1.10 and min(rim) < 0.63 * min(tcp) and max(rim) < 4.5)
        self.hits = self.hits + 1 if vote else 0
        stop = bool(self.hits >= 2 or min(tcp) > 2.5 and min(slip) > 2.55 and max(rim) < 4.5)
        self.history.append(
            dict(
                t=data["t"],
                valid=True,
                tcp_mm=tcp.tolist(),
                rim_mm=rim.tolist(),
                slip_mm=slip.tolist(),
                vote=vote,
                hits=self.hits,
                stop=stop,
            )
        )
        return stop
