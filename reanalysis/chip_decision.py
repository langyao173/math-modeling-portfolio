"""Bound the original preference decision for every rounding-compatible cubic in R."""
from fractions import Fraction as F
from math import ceil, floor, lcm
import csv

import numpy as np
import pandas as pd

from chip_rounding import SOURCE, RESULT, load, polynomial

FRONT = SOURCE.parents[1] / "competition_code/代码/p3_pareto_front.csv"
SCALE = 10**10  # outward rounding below. Weights in integer hundredths.


def left_inverse(points):
    """Compute (X'X)^-1 X' exactly. The Gram matrix is positive definite."""
    X = np.array([polynomial(x, 3) for x in points], dtype=object)
    m = X.shape[1]
    augmented = np.column_stack((X.T @ X, X.T))
    for i in range(m):
        assert augmented[i, i] > 0
        row = augmented[i] * F(1, augmented[i, i])
        augmented -= augmented[:, i, None] * row
        augmented[i] = row
    L = augmented[:, m:]
    assert np.array_equal(L @ X, np.eye(m, dtype=int))
    d = lcm(*(v.denominator for v in L.flat))
    return (L * d).astype(object), d


def project(designs, points, y):
    # Each row w maps the true grid values to the design's cubic prediction.
    # Use integer numerators for products and common denominators for each row.
    L, d = left_inverse(points)
    L = np.vectorize(int, otypes=[object])(L)
    rows, lower, upper = [], [], []
    for beta, gamma, n, *_ in designs:
        q = polynomial((100*beta-15, 2*gamma-7, n-4), 3)
        den = lcm(*(v.denominator for v in q))
        num = np.array([int(v*den) for v in q], dtype=object) @ L
        denom = d * den
        center = F(num @ y, denom)
        radius = F(sum(abs(num)), 2*denom)
        rows.append((num, denom))
        lower.append(center-radius)
        upper.append(center+radius)
    return rows, lower, upper


def normalise(values):
    low, high = min(values), max(values)
    return [(v-low)/(high-low) for v in values]


def score_bounds(low, high, pressure, phi, weights):
    # Multiplication stays in int64, each score is at most 100 * SCALE.
    lower = [[floor(v*SCALE) for v in a] for a in (low, pressure, phi)]
    upper = [[ceil(v*SCALE) for v in a] for a in (high, pressure, phi)]
    s = np.array(lower, dtype=np.int64).T @ weights.T
    t = np.array(upper, dtype=np.int64).T @ weights.T
    return s, t


def designs_and_responses():
    points, targets = load()
    y = np.array(targets["R"], dtype=object)
    with FRONT.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        assert next(reader) == ["beta", "gamma", "N", "R", "dP", "phi"]
        designs = [tuple(map(F, row)) for row in reader]
    assert len(designs) == 891
    R, P, T = [normalise([row[j] for row in designs]) for j in (3, 4, 5)]
    rows, low, high = project(designs, points, y)
    a, b = low.index(min(low)), high.index(max(high))
    assert high[a] < min(low[:a] + low[a+1:]) and low[b] > max(high[:b] + high[b+1:])
    zlo = [max(0, (v-high[a])/(high[b]-low[a])) for v in low]
    zhi = [min(1, (v-low[a])/(low[b]-high[a])) for v in high]
    return designs, (R, P, T), (zlo, zhi), (rows, y, a, b)


def analyse():
    designs, (R, P, T), (zlo, zhi), (rows, y, a, b) = designs_and_responses()
    weights = np.array([(i, j, 100-i-j) for i in range(10, 81) for j in range(10, 91-i)])
    assert weights.shape == (2556, 3) and weights.min() == 10
    s, t = score_bounds(R, R, P, T, weights)
    original = (t - s.min(0) <= 5*SCALE).sum(1)
    np.testing.assert_array_equal(original, (s - t.min(0) <= 5*SCALE).sum(1))
    s, t = score_bounds(zlo, zhi, P, T, weights)
    guaranteed = t - s.min(0) <= 5*SCALE
    possible = s - t.min(0) <= 5*SCALE
    initial_lo, initial_hi = guaranteed.sum(1), possible.sum(1)
    checks = []

    def projection(i):
        num, den = rows[i]
        return np.array([F(v, den) for v in num], dtype=object)

    # Tighten only unresolved comparisons that could affect the winner.
    # Multiply regret - .05 by 100*(R_max-R_min), a strictly positive factor.
    # The result is linear in the same 84 unknown true thermal responses.
    for i in np.flatnonzero(initial_hi >= initial_lo.max()):
        for h in np.flatnonzero(possible[i] & ~guaranteed[i]):
            u, v, w = map(int, weights[h])
            bounds = []
            for j in np.flatnonzero(t[i, h] - s[:, h] > 5*SCALE):
                c = v*(P[i]-P[j]) + w*(T[i]-T[j]) - 5
                q = u*(projection(i)-projection(j)) + c*(projection(b)-projection(a))
                mid, radius = q @ y, sum(abs(q))/2
                bounds.append((mid-radius, mid+radius))
                checks.append(dict(candidate=i, rival=j, w_R=u, w_dP=v, w_phi=w,
                                   lower=str(mid-radius), upper=str(mid+radius)))
            if all(hi <= 0 for lo, hi in bounds):
                guaranteed[i, h] = True
            if any(lo > 0 for lo, hi in bounds):
                possible[i, h] = False
    frame = pd.DataFrame([[float(v) for v in row[:3]] for row in designs], columns=["beta", "gamma", "N"])
    frame["original"] = original
    frame["coarse_lower"], frame["coarse_upper"] = initial_lo, initial_hi
    frame["lower"], frame["upper"] = guaranteed.sum(1), possible.sum(1)
    assert (frame.lower <= frame.upper).all()
    return frame.rename_axis("candidate").reset_index(), pd.DataFrame(checks)


if __name__ == "__main__":
    frame, contrasts = analyse()
    frame.to_csv(RESULT.parent / "chip_decision.csv", index=False, lineterminator="\n")
    contrasts.to_csv(RESULT.parent / "chip_contrasts.csv", index=False, lineterminator="\n")
    print(frame[frame.upper >= frame.lower.max()].to_string(index=False))
    print(contrasts[["candidate", "rival", "w_R", "w_dP", "w_phi"]])
