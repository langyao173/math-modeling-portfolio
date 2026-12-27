"""Area of near-optimal preferences on the continuous, truncated weight simplex."""
from fractions import Fraction as F
from math import ceil, floor, gcd
import json

import numpy as np
import pandas as pd

from chip_decision import RESULT, SCALE, designs_and_responses

# A vertex (x,y,d) denotes thermal weight x/d, pressure weight y/d.
TRIANGLE = [(1, 1, 10), (8, 1, 10), (1, 8, 10)]


def clip(poly, a, b, c):
    """Intersect a counterclockwise polygon with a*x + b*y + c <= 0."""
    values = [a*x + b*y + c*d for x, y, d in poly]
    if max(values) <= 0:
        return poly
    out = []
    for k, v in enumerate(values):
        u = values[k-1]
        if (u < 0 < v) or (v < 0 < u):
            q = [v*r-u*s for r, s in zip(poly[k-1], poly[k])]
            factor = gcd(*q) * (1 if q[2] > 0 else -1)
            out.append(tuple(t//factor for t in q))
        if v <= 0:
            out.append(poly[k])
    return out


def share(poly):
    twice = F(0)
    for k, (x, y, d) in enumerate(poly):
        u, v, h = poly[k-1]
        twice += F(u*y-v*x, d*h)
    share = twice * F(100, 49)
    assert 0 <= share <= 1
    return share


def region(gaps):
    """Outward-rounded gaps use integers in units of 1/SCALE."""
    # Sort by the most restrictive triangle corner. The sort affects only time.
    corner = 7*gaps.max(axis=1) + gaps.sum(axis=1)
    poly = TRIANGLE
    for j in np.argsort(-corner):
        if corner[j] <= SCALE//2:
            break
        r, p, t = map(int, gaps[j])
        poly = clip(poly, r-t, p-t, t-SCALE//20)
        if not poly:
            break
    return share(poly), poly


def difference(rows, y, i, j):
    """Bound a contrast using the same rounding error at every input row."""
    m, d = rows[i]
    n, e = rows[j]
    q = m*e - n*d
    mid, radius = 2*int(q @ y), int(sum(abs(q)))
    return F(mid-radius, 2*d*e), F(mid+radius, 2*d*e)


def bounds(lo, hi, data=None):
    # Lower gaps give an outer polygon, upper gaps give an inner polygon.
    low = np.array([[floor(v*SCALE) for v in axis] for axis in lo], dtype=np.int64).T
    high = np.array([[ceil(v*SCALE) for v in axis] for axis in hi], dtype=np.int64).T
    upper = [region(row-high) for row in low]
    lower = [region(row-low) for row in high]
    if data is not None:
        rows, y, a, b = data
        dlo, dhi = difference(rows, y, b, a)
        assert dlo > 0
        incumbent = max(area for area, _ in lower)
        for i, (area, _) in enumerate(upper):
            if area < incumbent:
                continue
            outer, inner = low[i]-high, high[i]-low
            for j in range(len(rows)):
                left, right = difference(rows, y, i, j)
                outer[j, 0] = max(outer[j, 0], floor(SCALE * min(left/dlo, left/dhi)))
                inner[j, 0] = min(inner[j, 0], ceil(SCALE * max(right/dlo, right/dhi)))
            lower[i], upper[i] = region(inner), region(outer)
    assert all(l[0] <= u[0] for l, u in zip(lower, upper))
    return lower, upper


def main():
    designs, original, (zlo, zhi), data = designs_and_responses()
    _, pressure, phi = original
    table = pd.DataFrame([[float(v) for v in row[:3]] for row in designs],
                         columns=["beta", "gamma", "N"]).rename_axis("candidate")
    evidence = {}
    for name, (left, right) in [
        ("archive", bounds(original, original)),
        ("cubic", bounds((zlo, pressure, phi), (zhi, pressure, phi), data))
    ]:
        i = max(range(len(designs)), key=lambda k: left[k][0])
        j = max((k for k in range(len(designs)) if k != i), key=lambda k: right[k][0])
        assert left[i][0] > right[j][0]
        evidence[name] = {}
        for label, k in [("winner", i), ("largest_other_upper_bound", j)]:
            evidence[name][label] = dict(candidate=k, lower=str(left[k][0]), upper=str(right[k][0]),
                                         inner=left[k][1], outer=right[k][1])
            print(name, label, k, float(left[k][0]), float(right[k][0]), flush=True)
        table[name+"_lower"] = [float(l[0]) for l in left]
        table[name+"_upper"] = [float(u[0]) for u in right]
    table.to_csv(RESULT.parent/"chip_area.csv", float_format="%.15g", lineterminator="\n")
    (RESULT.parent/"chip_polygons.json").write_text(
        json.dumps(evidence, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
