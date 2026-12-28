"""Estimate an in-plane shift from crossings of a curved rim, not differences of bounding boxes.
A transverse shift also moves a profile crossing when the local tangent is not axis-aligned.
The Jacobian uses the nominal upright oval and measured crossings. Report residuals per side.
"""

import numpy as np

from .slide_scan import Compare as Original


class Compare(Original):
    def compare(self, base, trial):
        raw = super().compare(base, trial)
        A = []
        b = []
        groups = []
        n = [0] * 4
        for p, q in zip(base, trial, strict=True):
            m = p["axis"]
            g = m * 2 + int(p["side"] > 0)
            if p["edge"] is None or q["edge"] is None:
                continue
            assert (m, p["side"], p["line"]) == (q["axis"], q["side"], q["line"])
            u = (p["edge"] + q["edge"]) * 0.5
            if not (0.092 < abs(u) < 0.251 and p["side"] * u > 0.0):
                continue
            # Ellipse normalized local normal. At each profile the along-axis component is one.
            a = np.zeros(2)
            a[m] = 1.0
            aspect = 0.948 if m == 0 else 1 / 0.948
            a[1 - m] = p["line"] / u * aspect**2
            A.append(a)
            b.append(q["edge"] - p["edge"])
            groups.append(g)
            n[g] += 1
        out = dict(accepted=False, uncorrected=raw, count=n)
        if min(n) < 4:
            return out
        A = np.array(A)
        b = np.array(b)
        groups = np.array(groups)
        w = np.ones(len(b))
        for _ in range(8):
            dx = np.linalg.lstsq(A * w[:, None], b * w, rcond=1.0e-6)[0]
            err = A @ dx - b
            w = 1.0 / np.sqrt(1.0 + (err / 0.003) ** 2)
        resid = [float(np.median(np.abs(err[groups == j]))) for j in range(4)]
        agree = [float(np.median(err[groups == j])) for j in range(4)]
        match = float((abs(err) <= 0.006).mean())
        ok = max(resid) < 0.005 and max(abs(agree[0] - agree[1]), abs(agree[2] - agree[3])) < 0.007 and match >= 0.70
        out.update(
            accepted=bool(ok), residuals_m=resid, offsets_m=agree, inlier_ratio=match, delta_xy=(self.R @ dx).tolist()
        )
        return out
