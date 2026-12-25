"""Reproduce the original binary decisions on recorded image offsets, without ACT weights."""
import os
import sys

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
from verify import ROOT, protocol, read, rows

sys.path.insert(0, str(ROOT / "scripts"))
from grpo import check_derivative, design, optimize, predict


def payoffs(x, y):
    # Independent reconstruction of train.pay_align, preserving historical order.
    radii = np.linalg.norm(x, axis=1)
    center = np.flatnonzero(radii < 1.5)
    assert len(center) >= 3
    result = np.empty((len(y), 2, 60))
    for i, radius in enumerate(radii):
        result[i, 0] = y[i]
        prior = y[center[center != i]]
        result[i, 1] = np.resize(prior, 60) - (0.10 + 0.01 * min(radius, 10.0))
    return result


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    protocol()
    print("Max gradient error:", check_derivative())
    table = read("results/data01/matrix.json")
    assert table["skills"][0] == "wb19c"
    x = np.asarray(table["x_rgb_cm"])
    y = payoffs(x, np.asarray(table["success"], dtype=float)[:, 0])
    seeds = read("results/fit01/fit.json")["seeds"]
    assert seeds == list(range(201, 209))
    prior = [0.65, 0.35]
    fits = {k: [optimize(x, y, prior, seed, method=k) for seed in seeds]
            for k in ("grpo", "rloo")}
    h = design(x)
    ridge = np.linalg.solve(h.T @ h + np.diag([1e-6, 2, 2, 2, 2, 2]), h.T @ y.mean(axis=2))
    # New placements and both outcomes are held back until all coefficients are fixed.
    pairs = rows("results/final/pairs.csv")
    assert len(pairs) == 24
    z = np.array([[float(p["est_x_cm"]), float(p["est_y_cm"])] for p in pairs])
    d = np.linalg.norm(z, axis=1)
    active = d >= 1
    choose = {"direct": np.zeros(24, bool), "align_all": np.ones(24, bool),
              "distance5": d >= 5, "forward5": z[:, 0] >= 5,
              "ridge": active & ((design(z) @ ridge).argmax(axis=1) == 1)}
    for name, weights in fits.items():
        prob = np.mean([predict(w, z, prior) for w in weights], axis=0)[:, 1]
        choose[name] = active & (prob > 0.5)
        expected = np.array([float(p["p_" + name]) for p in pairs])
        print(name, "max probability difference:", np.max(np.abs(expected - prob)))
        np.testing.assert_allclose(prob, expected, rtol=0, atol=1e-7)
    for name, action in choose.items():
        np.testing.assert_array_equal(action, [int(p[name + "_move"]) for p in pairs])
        print(name, "24/24 decisions matched")


if __name__ == "__main__":
    main()
