"""Exact trade between mean detections and the minimum over all style partitions."""
from fractions import Fraction as F
import json
from math import lcm

import numpy as np
import pandas as pd
from scipy.optimize import linprog
import sympy as sp

from style_game import RESULTS, by_split, inputs, partitions, recover


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def guarantee(h, splits, x):
    scale = lcm(*(a.denominator for a in x))
    counts = [sum(int(z*scale)*int(v) for z, v in zip(x, row)) for row in h]
    dtype = np.int64 if 5*max(counts) < 2**63 else object
    return F(int(by_split(np.array(counts, dtype=dtype), splits).min()), scale)


def supporting_point(h, splits, average, start, price):
    """Maximise mean plus price times the guaranteed count."""
    avg = np.array(average, float)
    n = len(average)
    rows = list(start)
    while True:
        a = h[splits[rows]].sum(1)
        fit = linprog(-np.r_[avg, float(price)], A_ub=np.c_[-a, np.ones(len(rows))],
                      b_ub=np.zeros(len(rows)), A_eq=[np.r_[np.ones(n), 0]], b_eq=[1.],
                      bounds=[(0, None)]*n+[(None, None)], method="highs-ds",
                      options={"dual_feasibility_tolerance": 1e-10,
                               "primal_feasibility_tolerance": 1e-10})
        if not fit.success:
            raise RuntimeError(fit.message)
        p, v = fit.x[:-1], fit.x[-1]
        scores = by_split(h@p, splits)
        k = int(scores.argmin())
        if scores[k] >= v-1e-8:
            break
        assert k not in rows
        rows.append(k)
    support, g = recover(a, p, v)
    x = [support.get(i, F(0)) for i in range(n)]
    assert guarantee(h, splits, x) == g
    mean = dot(average, x)
    # Dual weights on binding partitions sum to the price.
    active = np.flatnonzero(-fit.ineqlin.marginals > 1e-9)
    upper = mean+price*g
    tight = np.flatnonzero(abs(avg-fit.ineqlin.marginals@a-float(upper)) < 1e-7)
    lhs = sp.Matrix([[1]*len(active)]+a[np.ix_(active, tight)].T.tolist())
    rhs = sp.Matrix([price]+[upper-average[j] for j in tight])
    pivots = list(lhs.T.rref()[1])
    multipliers = list(map(F, lhs[pivots, :].inv()*rhs[pivots, :]))
    assert min(multipliers) >= 0 and sum(multipliers) == price
    assert all(av+dot(multipliers, map(int, column)) <= upper
               for av, column in zip(average, a[active].T))
    dual = dict(price=str(price), upper=str(upper),
                witnesses=[dict(batches=splits[rows[j]].tolist(), weight=str(w))
                           for j, w in zip(active, multipliers) if w])
    return (g, mean, x), dual


def frontier(h, splits, average, start, maximin):
    first = [F(int(v == max(average))) for v in average]
    assert sum(first) == 1
    ends = [(guarantee(h, splits, x), dot(average, x), x) for x in [first, maximin]]
    tasks, lines = [tuple(ends)], []
    while tasks:
        left, right = tasks.pop()
        price = (left[1]-right[1])/(right[0]-left[0])
        mid, dual = supporting_point(h, splits, average, start, price)
        if mid[1]+price*mid[0] == left[1]+price*left[0]:
            lines.append(dict(low=str(left[0]), high=str(right[0]), **dual))
        else:
            assert left[0] < mid[0] < right[0]
            ends.append(mid)
            tasks.extend([(left, mid), (mid, right)])
    return sorted(ends), sorted(lines, key=lambda row: F(row["low"]))


def compulsory(a, names):
    """A lower bound on each assay probability at a five-hit guarantee."""
    proof = {}
    for field, c in zip(names, np.eye(len(names), dtype=int)):
        fit = linprog(c, A_ub=-a, b_ub=np.full(len(a), -5), A_eq=[np.ones(len(c))],
                      b_eq=[1.], method="highs-ds")
        assert fit.success
        if fit.fun > 1e-9:
            w = [F(float(z)).limit_denominator(100000) for z in -fit.ineqlin.marginals]
            intercept = F(float(fit.eqlin.marginals[0])).limit_denominator(100000)
            assert min(w) >= 0 and 5*sum(w)+intercept > 0
            assert all(dot(w, map(int, row))+intercept <= int(b) for row, b in zip(a.T, c))
            proof[field] = dict(weights=list(map(str, w)), intercept=str(intercept),
                                lower=str(5*sum(w)+intercept))
    return proof


def main():
    _, splits, _ = partitions(inputs()[-1])
    data = pd.read_csv(RESULTS/"holdout_hits.csv.gz", index_col="batch").filter(regex=r"^field[0-9]+_25$")
    h, names = data.to_numpy(), data.columns.tolist()
    average = [F(int(z), len(splits)) for z in np.bincount(splits.ravel())@h]
    game = json.loads((RESULTS/"games.json").read_text())["hits_25"]
    strategy = [F(game["policy"].get(k, 0)) for k in names]
    start = [int(np.flatnonzero(np.all(splits == z["batches"], axis=1))[0]) for z in game["adversary"]]
    a = h[splits[start]].sum(1)
    dual = [F(z["weight"]) for z in game["adversary"]]
    value = F(game["value"])
    # Strict exclusion off support and a nonsingular equal-payoff system give uniqueness.
    active = [j for j, column in enumerate(a.T) if dot(dual, map(int, column)) == value]
    assert active == [j for j, v in enumerate(strategy) if v] and all(w > 0 for w in dual)
    determinant = int(sp.Matrix(a[:, active]).det())
    assert determinant and guarantee(h, splits, strategy) == value
    ends, lines = frontier(h, splits, average, start, strategy)
    vertices = []
    for low, mean, policy in ends:
        vertices.append(dict(guarantee=str(low), mean=str(mean), lower=float(low), expected=float(mean),
                             policy={k: str(v) for k, v in zip(names, policy) if v}))
        print(float(low), float(mean), vertices[-1]["policy"])
    proof = compulsory(a, names)
    for (lo, _, p), (hi, _, q) in zip(ends, ends[1:]):
        if lo < 5 <= hi:
            t = (5-lo)/(hi-lo)
            x = [u+t*(v-u) for u, v in zip(p, q)]
            assert guarantee(h, splits, x) == 5
            five = {k: str(v) for k, v in zip(names, x) if v}
            assert set(five) == set(proof)
            break
    result = dict(vertices=vertices, lines=lines, determinant=determinant,
                  support_matrix=a[:, active].tolist(), compulsory=proof, five=five)
    (RESULTS/"trade.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
