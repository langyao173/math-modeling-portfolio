"""Exact witnesses for uniform polynomial error on the 84 printed microchannel rows."""
from fractions import Fraction
from itertools import combinations_with_replacement
from math import prod
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "apmcm2026-b-chip-microchannel/data/attachment2.tsv"
RESULT = ROOT / "reanalysis/results/chip_rounding.json"
TARGETS = ["R", "dP", "phi"]
QUERY = (22 - 15, 9 - 7, 4 - 4)  # beta=.22, gamma=4.5, N=4
HALF = Fraction(1, 2)


def load():
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))[2:]
    x, y = [], []
    for row in rows:
        if not any(row):
            continue
        i, beta, gamma, n, *values = map(Fraction, row)
        inputs = (100 * beta - 15, 2 * gamma - 7, n - 4)
        targets = [v * 10**6 for v in values]
        assert i == len(x) + 1 and len(targets) == 3
        assert all(z.denominator == 1 for z in [*inputs, *targets])
        x.append(tuple(map(int, inputs)))
        y.append(list(map(int, targets)))
    assert len(x) == 84
    return x, dict(zip(TARGETS, zip(*y)))


def polynomial(x, degree):
    return [prod(x[i] for i in indices) for d in range(degree + 1)
            for indices in combinations_with_replacement(range(3), d)]


def solve(points, target, degree, job):
    import numpy as np
    import sympy as sp
    from scipy.optimize import linprog

    # Centre the response on a least-squares fit. Optimise the remaining
    # discrepancy in units of 10^-6 to avoid using the LP tolerance as evidence.
    X = [polynomial(p, degree) for p in points]
    A = np.asarray(X, float)
    scale = np.max(np.abs(A), axis=0)
    A /= scale
    c0 = np.linalg.lstsq(A, target, rcond=None)[0]
    residual = np.asarray(target) - A @ c0
    n, m = A.shape
    minimax = job == "minimax"
    if minimax:
        left, right = np.c_[np.vstack([A, -A]), -np.ones(2*n)], np.r_[residual, -residual]
        obj = np.r_[np.zeros(m), 1.]
    else:
        left, right = np.vstack([A, -A]), np.r_[residual, -residual] + .5
        obj = np.array(polynomial(QUERY, degree)) / scale * (1 if job == "lower" else -1)
    fit = linprog(obj, left, right, method="highs-ds", bounds=(None, None))
    if not fit.success:
        raise RuntimeError(fit.message)

    # Put constraints with nonzero dual weight first. Complete the basis
    # with tight constraints if the optimum is degenerate. No floating-point
    # coefficient or tolerance is used when checking the resulting certificate.
    tight = np.flatnonzero(fit.slack < 1e-6)
    order = sorted(tight, key=lambda i: -abs(fit.ineqlin.marginals[i]))
    ids = [int(i % n) for i in order]
    signs = [1 if i < n else -1 for i in order]
    system = sp.Matrix([X[i] + ([-s] if minimax else []) for i, s in zip(ids, signs)])
    pivots = system.T.rref()[1]
    square = system[list(pivots), :]
    assert square.is_square
    rhs = sp.Matrix([target[ids[j]] + (0 if minimax else sp.Rational(signs[j], 2)) for j in pivots])
    functional = sp.Matrix([0] * m + [1] if minimax else polynomial(QUERY, degree))
    inverse = square.inv()
    primal, dual = inverse * rhs, inverse.T * functional
    return dict(degree=degree, job=job, coefficients=list(map(str, list(primal)[:m])),
                value=str(functional.dot(primal)),
                weights={str(ids[j] + 1): str(w) for j, w in zip(pivots, dual) if w})


def verify(item, points, y):
    """Check a primal solution and matching dual bound with standard-library rationals."""
    degree, job = item["degree"], item["job"]
    X = [polynomial(p, degree) for p in points]
    beta = list(map(Fraction, item["coefficients"]))
    value = Fraction(item["value"])
    w = [Fraction(item["weights"].get(str(i+1), 0)) for i in range(len(y))]

    def dot(u, v):
        return sum(a*b for a, b in zip(u, v, strict=True))

    errors = [abs(dot(row, beta) - actual) for row, actual in zip(X, y, strict=True)]
    moment = [dot(w, column) for column in zip(*X)]
    norm = sum(map(abs, w))
    if job == "minimax":
        assert not any(moment) and norm == 1
        assert max(errors) == value == dot(w, y)
    else:
        query = polynomial(QUERY, degree)
        assert job in {"lower", "upper"} and moment == query and max(errors) <= HALF
        sign = 1 if job == "upper" else -1
        assert dot(query, beta) == value == dot(w, y) + sign * HALF * norm
    return value


def check():
    points, targets = load()
    study = json.loads(RESULT.read_text(encoding="utf-8"))
    assert len(study) == 8
    for key, item in study.items():
        target = key.split("_")[0]
        value = verify(item, points, targets[target])
        print(key, str(value), float(value / 10**6))
        if item["job"] == "minimax":
            assert (value <= HALF) == (key == "R_d3")
    assert Fraction(study["R_lower"]["value"]) < Fraction(study["R_upper"]["value"])


if __name__ == "__main__":
    points, targets = load()
    study = {f"{name}_d{degree}": solve(points, y, degree, "minimax")
             for name, y in targets.items() for degree in (2, 3)}
    for endpoint in ("lower", "upper"):
        study[f"R_{endpoint}"] = solve(points, targets["R"], 3, endpoint)
    for key, item in study.items():
        verify(item, points, targets[key.split("_")[0]])
    RESULT.write_text(json.dumps(study, indent=2) + "\n", encoding="utf-8", newline="\n")
    check()
