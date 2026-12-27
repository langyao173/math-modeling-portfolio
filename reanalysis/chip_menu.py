"""How many geometries suffice when only a noisy thermal weight is reported?"""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import json
from math import ceil, floor
from typing import NamedTuple

import numpy as np

from chip_decision import designs_and_responses
from chip_rounding import load, polynomial, RESULT

LEFT, RIGHT, TOL = F(1, 10), F(4, 5), F(1, 20)
OUTPUT = RESULT.with_name("chip_menu.json")


class Interval(NamedTuple):
    low: F
    high: F
    row: int


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def subtract(x, y):
    return [a-b for a, b in zip(x, y, strict=True)]


def extremum(X, y, numer, denom):
    """Maximise a ratio of two linear functionals with positive denominator.

    Fit in residual units. The numerical LP only proposes a basis. At the
    proposed vertex v, solve for the signed weights of numer - v * denom.
    """
    import sympy as sp
    from scipy.optimize import linprog

    c = list(map(F, json.loads(RESULT.read_text())["R_d3"]["coefficients"]))
    A = np.asarray(X, float)
    scale = np.max(np.abs(A), axis=0)
    A /= scale
    residual = np.array([float(t-dot(row, c)) for t, row in zip(y, X)])
    ratio = dot(numer, c) / dot(denom, c)
    n = len(y)
    while True:
        objective = subtract(numer, [ratio*d for d in denom])
        fit = linprog(-np.asarray(objective, float)/scale,
                      np.vstack([A, -A]), np.r_[residual, -residual]+.5,
                      bounds=(None, None), method="highs-ds")
        if not fit.success:
            raise RuntimeError(fit.message)
        tight = sorted(np.flatnonzero(fit.slack < 1e-6),
                       key=lambda i: -abs(fit.ineqlin.marginals[i]))
        basis = sp.Matrix([X[i % n] for i in tight])
        ids = [int(tight[j]) for j in basis.T.rref()[1]]
        inv = sp.Matrix([X[i % n] for i in ids]).inv()
        rhs = sp.Matrix([y[i % n] + (1 if i < n else -1)*sp.S.Half for i in ids])
        c = list(map(F, inv * rhs))
        v = dot(numer, c) / dot(denom, c)
        assert v >= ratio
        functional = subtract(numer, [v*d for d in denom])
        dual = list(map(F, inv.T * sp.Matrix(functional)))
        if all((i < n and w >= 0) or (i >= n and w <= 0) for i, w in zip(ids, dual)):
            return dict(value=str(v), coefficients=list(map(str, c)),
                        weights={str(i % n + 1): str(w) for i, w in zip(ids, dual) if w})
        assert v > ratio
        ratio = v


def certified_value(X, y, numer, denom, certificate):
    v = F(certificate["value"])
    c = list(map(F, certificate["coefficients"]))
    w = [F(certificate["weights"].get(str(i+1), 0)) for i in range(len(y))]
    assert max(abs(dot(row, c)-t) for row, t in zip(X, y)) <= F(1, 2)
    assert dot(denom, c) > 0 and dot(numer, c) == v*dot(denom, c)
    assert [dot(col, w) for col in zip(*X)] == subtract(numer, [v*d for d in denom])
    assert dot(y, w)+sum(map(abs, w))/2 == 0
    return v


def relaxation(R, P, T, lo, hi):
    """Outer intervals. Round each candidate down and each rival up.

    With weight 0.1 on P, the constraint is
    10 (dR - dT) x <= 0.5 - dP - 9 dT. Enforce it again with P and T swapped.
    """
    unit = 10**10
    ans = []
    for low, high in ((R, R), (lo, hi)):
        candidates = list(zip(*[[floor(v*unit) for v in z] for z in (low, P, T)]))
        rivals = list(zip(*[[ceil(v*unit) for v in z] for z in (high, P, T)]))
        result = []
        for ri, pi, ti in candidates:
            l, u = LEFT, RIGHT
            for rj, pj, tj in rivals:
                dr, dp, dt = ri-rj, pi-pj, ti-tj
                for p, t in ((dp, dt), (dt, dp)):
                    a, b = 10*(dr-t), unit//2-p-9*t
                    if a > 0 and b*u.denominator < a*u.numerator:
                        u = F(b, a)
                    elif a < 0 and b*l.denominator < a*l.numerator:
                        l = F(b, a)
                    elif not a and b < 0:
                        u = -1
                if l > u:
                    break
            result.append((l, u))
        ans.append(result)
    return {i: Interval(max(l, a), min(u, b), i)
            for i, ((l, u), (a, b)) in enumerate(zip(*ans)) if max(l, a) <= min(u, b)}


def refine(i, R, P, T, lo, hi, ratio):
    """Find exact robust endpoints. Solve only contrasts the box cannot settle."""
    l, u = LEFT, RIGHT

    def clip(r, p, t):
        nonlocal l, u
        a, b = r-t, TOL-LEFT*p-(1-LEFT)*t
        if a > 0:
            u = min(u, b/a)
        elif a < 0:
            l = max(l, b/a)
        else:
            assert b >= 0

    for j in range(len(R)):
        p, t = P[i]-P[j], T[i]-T[j]
        clip(R[i]-R[j], p, t)
        clip(R[i]-R[j], t, p)
    for j in range(len(R)):
        p, t, r = P[i]-P[j], T[i]-T[j], hi[i]-lo[j]
        for a, b in ((p, t), (t, p)):
            x = u if r >= b else l
            if x*(r-b)+LEFT*a+(1-LEFT)*b > TOL:
                r = ratio(i, j)
                clip(r, a, b)
    assert l <= u
    return Interval(l, u, i)


def best(intervals, three):
    # Remove contained intervals. Both endpoints now increase strictly.
    front = []
    for z in sorted(intervals, key=lambda z: (z.low, -z.high, z.row)):
        if not front or z.high > front[-1].high:
            front.append(z)
    first, last = front[0], front[-1]
    if first.low > LEFT or last.high < RIGHT:
        return F(-1), []
    assert first.high < last.low
    if three:
        rho = max(min(first.high-z.low, z.high-last.low) for z in front)/2
    else:
        rho = min(a.high-b.low for a, b in zip(front, front[1:]))/2
    if rho < 0:
        return F(-1), []
    # Shortest cover at this radius, greedily extending the right endpoint.
    path = [first]
    while path[-1] != last:
        z = max((z for z in front if z.low+2*rho <= path[-1].high), key=lambda z: z.high)
        assert z.high > path[-1].high
        path.append(z)
    assert not three or len(path) == 3
    return rho, path


def information_limits(R, P, T):
    regrets = []
    for weights in [(8, 1, 1), (1, 8, 1), (1, 1, 8), (6, 1, 3)]:
        s = [dot(weights, z)/10 for z in zip(R, P, T)]
        v = min(s)
        regrets.append([x-v for x in s])
    usable = [{i for i, x in enumerate(r) if x <= TOL} for r in regrets]
    assert not (usable[0] & usable[1] or usable[0] & usable[3] or usable[1] & usable[3])
    return dict(disjoint_set_sizes=[len(usable[i]) for i in (0, 1, 3)],
                pressure_only=float(min(map(max, zip(regrets[0], regrets[2])))),
                uniformity_only=float(min(map(max, zip(regrets[0], regrets[1])))))


def tick_scales(designs, boxes, exact, menus):
    """A tick stands for its whole nearest-neighbour cell, including both ties."""
    reports = {}
    for scope in ("free", "common_width"):
        groups = defaultdict(list)
        for i, z in boxes.items():
            groups[designs[i][0] if scope == "common_width" else 0].append(z)
        radius = F(menus[scope+"_three"]["radius"])
        threshold = ceil((RIGHT-LEFT)/(2*radius))
        decisions = {}
        for m in range(1, threshold):
            cuts = [LEFT]+[LEFT+(RIGHT-LEFT)*F(2*j+1, 2*m) for j in range(m)]+[RIGHT]
            cells = list(zip(cuts, cuts[1:]))
            # Even the outer intervals must admit some row for every cell.
            possible = any(all(any(z.low <= x and y <= z.high for z in g) for x, y in cells)
                           for g in groups.values())
            rows = []
            if possible:
                # A three-design witness using only previously certified intervals.
                for mid in [91, 100, 93]:
                    ids = [312, mid, 558]
                    if scope == "common_width" and len({designs[i][0] for i in ids}) > 1:
                        continue
                    rows = [next((i for i in ids if exact[i].low <= x and y <= exact[i].high), None)
                            for x, y in cells]
                    if None not in rows:
                        break
                assert len(rows) == m+1 and set(rows) == set(ids)
            decisions[str(m+1)] = rows
        reports[scope] = dict(all_ticks_from=threshold+1, finite_cases=decisions)
    return reports


def solve(saved=None):
    designs, (R, P, T), (lo, hi), (_, _, a, b) = designs_and_responses()
    points, targets = load()
    X, y = [polynomial(p, 3) for p in points], targets["R"]
    basis = [polynomial((100*r-15, 2*d-7, n-4), 3) for r, d, n, *_ in designs]
    denom = subtract(basis[b], basis[a])
    witnesses, exact, menus = {}, {}, {}

    def ratio(i, j):
        key = f"{i}-{j}"
        numer = subtract(basis[i], basis[j])
        if key not in witnesses:
            witnesses[key] = (saved[key] if saved is not None else extremum(X, y, numer, denom))
        return certified_value(X, y, numer, denom, witnesses[key])

    boxes = relaxation(R, P, T, lo, hi)
    for scope in ("free", "common_width"):
        for cap in ("three", "unlimited"):
            while True:
                groups = defaultdict(list)
                for i, z in boxes.items():
                    groups[designs[i][0] if scope == "common_width" else 0].append(z)
                rho, path = max((best(group, cap == "three") for group in groups.values()),
                                key=lambda x: x[0])
                missing = [z.row for z in path if z.row not in exact]
                if not missing:
                    break
                for i in missing:
                    exact[i] = boxes[i] = refine(i, R, P, T, lo, hi, ratio)
            cuts = [(p.high+q.low)/2 for p, q in zip(path, path[1:])]
            print(scope, cap, float(rho), [z.row for z in path], list(map(float, cuts)))
            menus[f"{scope}_{cap}"] = dict(radius=str(rho), rows=[z.row for z in path],
                                            cutoffs=list(map(str, cuts)))

    # A short lookup rule uses rounded switch points and a slightly smaller radius.
    tol = F(1, 50)
    for i, l, u in [(312, LEFT, F(".578")), (93, F(".578"), F(".627")), (558, F(".627"), RIGHT)]:
        assert exact[i].low <= max(LEFT, l-tol) and exact[i].high >= min(RIGHT, u+tol)
    info = information_limits(R, P, T)
    print(info)
    ticks = tick_scales(designs, boxes, exact, menus)
    return dict(limits=info, menus=menus, ticks=ticks,
                intervals={str(i): dict(low=str(z.low), high=str(z.high),
                                        geometry=list(map(float, designs[i][:3])))
                           for i, z in sorted(exact.items())}, contrasts=witnesses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--percent", type=int, choices=range(10, 81, 5),
                        help="Thermal weight rounded to the nearest 5 percentage points")
    parser.add_argument("--check", action="store_true", help="Read rational witnesses without an LP solver")
    args = parser.parse_args()
    if args.percent is not None:
        record = json.loads(OUTPUT.read_text())
        i = record["ticks"]["common_width"]["finite_cases"]["15"][(args.percent-10)//5]
        beta, gamma, n = record["intervals"][str(i)]["geometry"]
        print(f"Row {i}, width ratio {beta}, depth ratio {gamma}, {int(n)} pin rows")
    elif args.check:
        record = json.loads(OUTPUT.read_text())
        assert solve(record["contrasts"]) == record
    else:
        study = solve()
        OUTPUT.write_text(json.dumps(study, indent=2)+"\n", encoding="utf-8", newline="\n")
