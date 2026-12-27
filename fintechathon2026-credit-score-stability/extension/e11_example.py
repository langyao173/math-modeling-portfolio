"""Public integer examples for the band theorem and the depth-constrained flow."""
from itertools import product

import numpy as np

from e10_corridor import R, GAP, commit, individual
from e11_insurance import exposures, depth, schedules


def crossing():
    old = np.array([10*R, 10*R+GAP, 5*R, 5*R, 3*R])
    raw = np.array([10*R, 10*R+GAP, 3*R, 8*R, 11*R])
    gate = np.array([False, False, True, True, True])
    top = np.array([False, True, False, False, True])
    band = (5*R-R//5, 5*R+R//5)
    x, forced, t = commit(old, raw, gate, top, band)
    assert forced == 1 and t == 10*R
    left, right, _ = individual(old, raw, gate, top)
    for z in (*band, 5*R-GAP, 5*R, 5*R+1):
        for roles in product((-1, 0, 1), repeat=len(raw)):
            errors = best = forced
            for i, role in enumerate(roles):
                if role > 0:
                    errors += int(x[i] < z+GAP-R)
                    best += int(right[i] < z+GAP-R)
                if role < 0:
                    errors += int(x[i] > z+R)
                    best += int(left[i] > z+R)
            assert errors == best
    print("Five rows, 243 successor assignments at each of five cutoffs")


def small_flow():
    # One tick is 1e-12. Use narrow bands so that all movements can be enumerated.
    a = 5*R
    band = a, a+5
    cases = [
        [(0, 4, 1), (2, 6, -1), (1, 5, 1), (3, 6, 1)],
        [(-2, 3, 1), (1, 8, -1), (0, 3, -1), (3, 6, 1)],
        [(-1, 6, 1), (0, 7, -1), (1, 4, -1), (3, 5, 1)],
        [(0, 1, -1), (0, 1, 1), (0, 1, -1), (1, 6, 1)]]
    for spans in cases:
        x, lo, hi = [], [], []
        for l, h, sign in spans:
            base = a-R+GAP-1 if sign == 1 else a+R
            x.append(base+(l if sign == 1 else h))
            lo.append(base+l)
            hi.append(base+h)
        x, lo, hi = map(np.array, (x, lo, hi))
        rows = exposures(x, lo, hi, band)
        choices = [range(l, h+1) for l, h in zip(lo, hi)]
        direct = []
        for values in product(*choices):
            v = np.array(values)
            worst = max(int(np.sum(((v < z+GAP-R) & (hi >= z+GAP-R)) |
                                   ((v > z+R) & (lo <= z+R)))) for z in range(a, a+6))
            direct.append((worst, int(np.sum(x != v)), int(np.abs(x-v).sum())))
        for count_first in (True, False):
            for cap, v in schedules(x, rows, count_first):
                assert depth(exposures(v, lo, hi, band)) <= cap
                optimum = min((n if count_first else 0, d) for k, n, d in direct if k <= cap)
                assert (int(np.sum(x != v)) if count_first else 0, int(np.abs(x-v).sum())) == optimum
        print(len(direct), "integer assignments, peak depth", depth(rows))


if __name__ == "__main__":
    crossing()
    small_flow()
