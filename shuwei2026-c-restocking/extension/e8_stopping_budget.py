"""Optimal stopping plans for every expected simulation budget on ten conditions."""
from itertools import combinations_with_replacement, product
from math import comb

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from e7_stop_on_agreement import NAMES, OUT, cases

PAIRS = list(combinations_with_replacement(range(3), 2))
PLANS = np.array(list(product([0, 1], repeat=len(PAIRS))))
LABELS = NAMES + ["".join(map(str, row)) for row in PLANS]
TOL = 1e-9


def signals(x):
    """Probability and unnormalised value of a third seed for each winner pair."""
    n = len(x)
    wins = x.argmax(axis=1)
    pair = np.empty((3, 3), int)
    for i, (a, b) in enumerate(PAIRS):
        pair[a, b] = pair[b, a] = i
    signal = pair[wins[:, None], wins]
    total = x.sum(axis=0)
    a, b = np.triu_indices(n, 1)
    sums = x[a]+x[b]
    rule = sums.argmax(axis=1)
    u2 = (total[rule]-sums[np.arange(len(rule)), rule])/(n-2)
    prob = np.bincount(signal[a, b], minlength=6)/comb(n, 2)
    stop = np.bincount(signal[a, b], weights=u2, minlength=6)/comb(n, 2)
    extend = np.zeros(6)
    # Three choices for the initial unordered pair of an unordered triple.
    for i in range(n-2):
        j, k = np.triu_indices(n-i-1, 1)
        j, k = j+i+1, k+i+1
        sums = x[i]+x[j]+x[k]
        rule = sums.argmax(axis=1)
        u3 = (total[rule]-sums[np.arange(len(rule)), rule])/(n-3)
        for first in (signal[i, j], signal[i, k], signal[j, k]):
            extend += np.bincount(first, weights=u3, minlength=6)
    extend /= 3*comb(n, 3)
    assert abs(prob.sum()-1) < 1e-12
    return prob, stop, extend


def menu(data):
    rows, regret, calls = [], [], []
    for meta, values in data:
        means = values.mean(0)
        p, stop, extend = signals(values[:, :3])
        pilots = stop.sum() + PLANS@(extend-stop)
        regret.append(means.max()-np.r_[means, pilots])
        calls.append(np.r_[np.zeros(5), 18+9*(PLANS@p)])
        for (a, b), mass, left, right in zip(PAIRS, p, stop, extend, strict=True):
            rows.append(dict(**meta, pair=f"{a}{b}", probability=mass, stop_mass=left, extend_mass=right))
    return np.array(regret), np.array(calls), pd.DataFrame(rows)


def solve(r, c, budget):
    """A distribution over plans and a lower supporting line for any budget."""
    n, m = r.shape
    nc = len(c)
    lp = linprog(np.r_[np.zeros(m), 1.],
                 A_ub=np.block([[r, -np.ones((n, 1))], [c, np.zeros((nc, 1))]]),
                 b_ub=np.r_[np.zeros(n), np.full(nc, budget)],
                 A_eq=np.array([np.r_[np.ones(m), 0.]]), b_eq=[1.],
                 bounds=[(0., None)]*m+[(None, None)], method="highs",
                 options={"dual_feasibility_tolerance": 1e-10, "primal_feasibility_tolerance": 1e-10})
    assert lp.success, lp.message
    x = lp.x[:-1]
    w, v = np.split(-lp.ineqlin.marginals, [n])
    intercept, price = min(w@r+v@c), v.sum()
    assert min(*x, *w, *v) >= -1e-10 and abs(x.sum()-1) < TOL and abs(w.sum()-1) < TOL
    assert max(c@x) <= budget+TOL and abs(max(r@x)-lp.fun) < TOL
    assert abs(intercept-price*budget-lp.fun) < TOL
    return dict(budget=budget, regret=lp.fun, intercept=intercept, price=price,
                mean_calls=(c@x).mean(), max_calls=max(c@x), x=x, w=w, v=v)


def boundary(r, c, optimise=solve):
    # At the intersection of two lower supporting lines, the upper and lower
    # envelopes can be farthest apart. A solve there either closes both sides
    # by interpolation or finds a new supporting line.
    first, last = optimise(r, c, 0.), optimise(r, c, 27.)
    queue, points = [(first, last)], [first, last]
    while queue:
        a, b = queue.pop()
        if a["regret"] - a["price"]*(b["budget"]-a["budget"]) >= b["regret"]-TOL:
            continue
        if b["regret"] + b["price"]*(b["budget"]-a["budget"]) >= a["regret"]-TOL:
            continue
        budget = (a["intercept"]-b["intercept"])/(a["price"]-b["price"])
        assert a["budget"] < budget < b["budget"]
        mid = optimise(r, c, budget)
        points.append(mid)
        if mid["regret"] > a["intercept"]-budget*a["price"]+TOL:
            queue.extend([(a, mid), (mid, b)])
    return sorted(points, key=lambda row: row["budget"])


def main():
    data = list(cases())
    meta = pd.DataFrame([m for m, _ in data])
    r, c, signals_table = menu(data)
    panels = [meta.assign(plan=label, regret=r[:, i], calls=c[:, i]) for i, label in enumerate(LABELS)]
    menu_table = pd.concat(panels, ignore_index=True)
    points = boundary(r, c)
    frontier, decisions, dual = [], [], []
    for point in points:
        budget = point["budget"]
        x, w, v = (point.pop(k) for k in ("x", "w", "v"))
        frontier.append(point)
        decisions.extend(dict(budget=budget, plan=LABELS[j], probability=x[j]) for j in np.flatnonzero(x))
        dual.append(meta.assign(budget=budget, regret_weight=w, cost_weight=v))
    scores, omitted = [], []
    for budget in (0, 6, 12, 18, 21, 24, 27):
        fitted = solve(r, c, budget)
        scores.append({k: fitted[k] for k in ("budget","regret","mean_calls","max_calls")})
        for keys in [["split"], ["alpha", "beta"]]:
            for ids in meta.groupby(keys).indices.values():
                train = ~meta.index.isin(ids)
                x = solve(r[train], c[train], budget)["x"]
                omitted.append(meta.iloc[ids].assign(budget=budget, omit="+".join(keys),
                                                     regret=r[ids]@x, calls=c[ids]@x))
    output = dict(signals=signals_table, plans=menu_table, frontier=pd.DataFrame(frontier),
                  choices=pd.DataFrame(decisions), dual=pd.concat(dual), scores=pd.DataFrame(scores),
                  transfer=pd.concat(omitted))
    for label, frame in output.items():
        frame.to_csv(OUT/f"e8_{label}.csv", index=False, float_format="%.16g", lineterminator="\n")
    print(len(points), "support points")
    print(output["scores"].to_string(index=False))
    print(output["transfer"].groupby(["omit", "budget"])[["regret", "calls"]].max().to_string())


if __name__ == "__main__":
    main()
