"""Minimax readout questions when only one answer is guaranteed truthful."""
from itertools import permutations

import numpy as np
import pandas as pd

from e19_alarms import OUT, catalogue, constraints, inspect_cell, reduce_candidates

TOL = 1e-8


def split_prices(lines):
    """Directed cost of using rank i below a cut and rank j above it."""
    price = np.empty((len(lines), len(lines)))
    for i, left in enumerate(lines):
        a, b = left[left[:, 1] > left[:, 0]].T
        slope = (b-a)[:, None]
        for j, right in enumerate(lines):
            c, d = right[right[:, 0] > right[:, 1]].T
            # Every increasing prefix constraint must meet every decreasing
            # suffix constraint. The endpoint costs cover exterior crossings.
            cross = (a[:, None]*(c-d)+slope*c)/(slope+(c-d))
            price[i, j] = max(left[:, 0].max(), right[:, 1].max(), cross.max(initial=0.))
    return price


def threshold(lines, low, high, risk):
    """Midpoint of all cuts keeping the listed groups safe on their sides."""
    bottom, top = 0., 1.
    for i in low:
        a, b = lines[i].T
        assert a.max() <= risk+1e-12
        up = b > a
        top = min(top, ((risk-a[up])/(b[up]-a[up])).min(initial=1.))
    for j in high:
        c, d = lines[j].T
        assert d.max() <= risk+1e-12
        down = c > d
        bottom = max(bottom, ((c[down]-risk)/(c[down]-d[down])).max(initial=0.))
    assert bottom <= top+1e-10
    return (bottom+top)/2


def two_questions(price, none):
    """Four distinct leaves. Also retain every improving four-route subset."""
    n = price.shape[1]
    modes = ("fixed", "locations", "adaptive")
    best = {method: (none, None) for method in modes}
    winning = {}
    if n < 4 or price.min() >= none-TOL:
        return best, winning
    orders = np.array(list(permutations(range(n), 4)))
    a, b, c, d = orders.T
    # Each branch by itself must beat the constant, even if the first reply lies.
    one = price.min(0)
    orders = orders[np.maximum(one[a, b], one[c, d]) < none-TOL]
    if not len(orders):
        return best, winning
    a, b, c, d = orders.T
    first = np.maximum.reduce([price[:, a, c], price[:, a, d],
                               price[:, b, c], price[:, b, d]])
    left, right = price[:, a, b], price[:, c, d]
    locations = np.maximum(left, right)
    fixed = np.maximum.reduce([locations, price[:, a, d], price[:, c, b]])
    second = [fixed.min(0), locations.min(0), np.maximum(left.min(0), right.min(0))]
    for mode, value in zip(modes, second):
        risk = np.maximum(first.min(0), value)
        k = risk.argmin()
        if risk[k] >= none-TOL:
            continue
        if mode == "adaptive":
            lo, hi = left[:, k].argmin(), right[:, k].argmin()
            for idx in np.flatnonzero(risk < none-TOL):
                ids = tuple(sorted(orders[idx]))
                winning[ids] = min(winning.get(ids, none), risk[idx])
        else:
            lo = hi = (fixed if mode == "fixed" else locations)[:, k].argmin()
        best[mode] = risk[k], (*orders[k], first[:, k].argmin(), lo, hi)
    return best, winning


def three_questions(price, none, winning):
    """Either child of an improving eight-leaf tree must be an improving quartet."""
    best, pairs = none, 0
    for low, high in permutations(winning, 2):
        if set(low).isdisjoint(high):
            pairs += 1
            root = price[:, low][:, :, high].max((1, 2)).min()
            best = min(best, max(root, winning[low], winning[high]))
    return best, pairs


def policy(mode, risk, plan, groups, scores, wires, keep):
    a, b, c, d, root, lo, hi = plan
    t = threshold(groups[root], (a, b), (c, d), risk)
    if mode == "fixed":
        u = v = threshold(groups[lo], (a, c), (b, d), risk)
    else:
        u = threshold(groups[lo], (a,), (b,), risk)
        v = threshold(groups[hi], (c,), (d,), risk)

    def value(i, w, start, end):
        return inspect_cell(scores, i, {w: (start, end)})[0]

    # At least one reply is true. Price the union of the two corresponding
    # half-boxes directly on the original corners, independently of split_prices.
    actual = []
    for j, (i, w, cut) in enumerate([(a, lo, u), (b, lo, u), (c, hi, v), (d, hi, v)]):
        first = value(i, root, 0., t) if j < 2 else value(i, root, t, 1.)
        second = value(i, w, 0., cut) if j % 2 == 0 else value(i, w, cut, 1.)
        actual.append(max(first, second))
    assert abs(max(actual)-risk) < 1e-10
    assert all(0. < x < 1. for x in (t, u, v)) and root not in (lo, hi)
    return dict(method=mode, bound=risk, first=wires[root], cut=t,
                below_wire=wires[lo], below_cut=u, above_wire=wires[hi], above_cut=v,
                **{f"rank_{i:02b}": keep[k]+1 for i, k in enumerate((a, b, c, d))},
                **{f"risk_{i:02b}": loss for i, loss in enumerate(actual)})


def main():
    reference = pd.read_csv(OUT/"e19_alarms.csv").set_index(["seed", "family"])
    rows, policies, sets = [], [], []
    for seed, family, data, _ in catalogue():
        key = dict(seed=seed, family=family)
        wires, scores, keep, raw = reduce_candidates(data)
        groups = [constraints(scores, (w,)) for w in range(len(wires))]
        price = np.array([split_prices(lines) for lines in groups])
        none = raw.min()
        assert abs(price.min()-reference.loc[(seed, family), "one"]) < TOL
        best, winning = two_questions(price, none)
        three, disjoint = three_questions(price, none, winning)
        rows.append(dict(**key, retained=len(keep), none=none, truthful=price.min(),
                         **{name: v for name, (v, _) in best.items()},
                         quartets=len(winning), disjoint_pairs=disjoint, three=three))
        for ids, risk in sorted(winning.items()):
            sets.append(dict(**key, risk=risk, **{f"rank_{j+1}": keep[i]+1 for j, i in enumerate(ids)}))
        for mode, (risk, plan) in best.items():
            if plan is not None:
                row = policy(mode, risk, plan, groups, scores, wires, keep)
                policies.append(dict(**key, **row))
    table = pd.DataFrame(rows)
    for label, frame in [("limits", table), ("policies", pd.DataFrame(policies)),
                         ("quartets", pd.DataFrame(sets))]:
        frame.to_csv(OUT/f"e22_{label}.csv", index=False, float_format="%.17g", lineterminator="\n")
    for method in ("truthful", "fixed", "locations", "adaptive", "three"):
        delta = table.none-table[method]
        print(method, (delta > TOL).sum(), "improvements, largest gain", 100*delta.max(), "points")


if __name__ == "__main__":
    main()
