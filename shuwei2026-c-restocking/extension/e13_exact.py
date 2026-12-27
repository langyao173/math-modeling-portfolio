"""Exact saddle point of the 24-call rank experiment, from archived decimal utilities."""
from fractions import Fraction as F
from functools import lru_cache
import json
from math import factorial, lcm, perm, prod

import numpy as np
import pandas as pd
import sympy as sp

from e11_comparisons import Histories, NAMES, RULES, partitions, ranking_mask
from e12_decisions import HERE, OUT


def decimal_pools():
    pools = []
    for split in ["validation", "test"]:
        df = pd.read_csv(OUT/f"e1_trials_{split}.csv.gz", dtype={"utility": str})
        group = df[df.policy.isin(NAMES)].copy()
        group["utility"] = group.utility.map(F)
        for _, rows in group.groupby(["alpha", "beta"]):
            sums = rows.groupby(["seed", "policy"]).utility.sum().unstack()[NAMES]
            assert sums.shape == (300, 5) and len(rows) == 4500
            pools.append(sums.to_numpy().tolist())
    unit = lcm(*(x.denominator for table in pools for row in table for x in row))
    return [[[int(x*unit) for x in row] for row in table] for table in pools], 3*unit


def blocks(depth):
    return [(b, (-1)**(depth-len(b))*prod(factorial(len(z)-1) for z in b))
            for b in partitions(depth)]


def terminal(data, symbols):
    """Return five regret numerators for one specified chronological history.

    The denominator for every duration and every leaf is
    n * (n)_5 * utility_unit. The last of the at most five draws scores
    deployment on a uniformly chosen unused seed.
    """
    n = len(data)
    totals = list(map(sum, zip(*data)))
    best = max(totals)
    ranks = [ranking_mask(sorted(RULES, key=lambda i: -row[i])) for row in data]
    cases = [blocks(d) for d in range(5)]

    @lru_cache(None)
    def pool(code):
        selected = [row for j, row in zip(ranks, data) if j & code == code]
        return len(selected), list(map(sum, zip(*selected)))

    @lru_cache(None)
    def intersection(orders):
        code = 0
        for o in orders:
            code |= symbols[o]
        return pool(code)

    def loss(h):
        length = len(h)
        count = 0
        used = [0]*5
        for parts, factor in cases[length]:
            groups = [intersection(tuple(h[i] for i in b)) for b in parts]
            mass = factor*prod(m for m, _ in groups)
            if not mass:
                continue
            count += mass
            for b, (m, sums) in zip(parts, groups):
                weight = mass//m*len(b)
                for j, z in enumerate(sums):
                    used[j] += weight*z
        assert count >= 0
        scale = perm(n-length-1, 4-length)
        return [scale*(count*((n-length)*best-n*total)+n*u) for total, u in zip(totals, used)]
    return loss


def leaves(tree, ids, prefix=()):
    if isinstance(tree, int):
        yield prefix, tree
        return
    menu = sorted(next(iter(tree)))
    assert len(menu) == len(set(menu)) and len(tree) == factorial(len(menu))
    for order, node in tree.items():
        assert sorted(order) == menu
        yield from leaves(node, ids, tuple(sorted((*prefix, ids[order]))))


def equalise(matrix):
    """Positive mixture equalising the rows, and its common value."""
    x = matrix.inv()*sp.ones(matrix.rows, 1)
    mass = sum(x)
    weights = [F(v/mass) for v in x]
    assert min(weights) > 0 and sum(weights) == 1
    return weights, F(1/mass)


def backward(H, functions, prior):
    """Bellman values in integers for every history under the binding prior."""
    scale = lcm(*(a.denominator for a in prior))
    weights = [int(a*scale) for a in prior]
    values, choices = [0]*len(H.histories), {}
    # Ten further lower bounds with the same prior. Separately prohibit a
    # rule from comparisons or from final deployment.
    restricted = [[0]*len(values) for _ in range(10)]
    for i in reversed(range(len(values))):
        h = H.histories[i]
        terminal_loss = [sum(a*z for a, z in zip(weights, column))
                         for column in zip(*(f(h) for f in functions))]
        best = min(terminal_loss)
        for k in RULES:
            restricted[k][i] = best
            restricted[k+5][i] = min(z for j, z in enumerate(terminal_loss) if j != k)
        remaining = H.units-int(H.layers[i])
        actions = {f"deploy_{k}": z for k, z in enumerate(terminal_loss)} if len(h) <= 1 else None
        for d, (menus, children) in H.transitions.items():
            if d <= remaining:
                for j, group in zip(menus, children[i]):
                    cost = sum(values[k] for k in group)
                    best = min(best, cost)
                    for k, scores in enumerate(restricted):
                        if k not in H.menus[j]:
                            scores[i] = min(scores[i], sum(scores[m] for m in group))
                    if actions is not None:
                        actions["".join(map(str, H.menus[j]))] = cost
        values[i] = best
        if actions is not None:
            choices[h] = actions
    return F(values[0], scale), choices, scale, [F(v[0], scale) for v in restricted]


def main():
    H = Histories()
    data, unit = decimal_pools()
    n = len(data[0])
    den = n*perm(n, 5)*unit
    symbols = list(map(ranking_mask, H.orders))
    ids = {"".join(map(str, o)): i for i, o in enumerate(H.orders)}
    candidate = json.loads((HERE/"policies.json").read_text())["static_final_24"]
    support = [tree for _, tree in candidate["draw"]]
    active = [j for j, w in enumerate(candidate["prior"]) if w > 1e-9]
    functions = [terminal(rows, symbols) for rows in data]
    risks = []
    for loss in functions:
        risks.append([sum(loss(h)[j] for h, j in leaves(tree, ids)) for tree in support])
    core = sp.Matrix([risks[j] for j in active])
    draw, upper = equalise(core)
    prior, lower = equalise(core.T)
    assert all(sum(w*x for w, x in zip(draw, row)) <= upper for row in risks)
    best, decisions, scale, bounds = backward(H, [functions[j] for j in active], prior)
    assert best == lower == upper

    first_steps = {}
    for order in ("", "03", "30"):
        h = () if not order else (ids[order],)
        actions = sorted(decisions[h].items(), key=lambda item: item[1])
        assert actions[0][1] < actions[1][1]
        first_steps[order or "start"] = dict(best=actions[0][0], next=actions[1][0],
                                            weighted_gap=str(F(actions[1][1]-actions[0][1], scale*den)))
    assert all(x > best for x in bounds[:8]) and bounds[8:] == [best, best]
    proof = dict(value=str(upper/den), decimal=float(upper/den), active=active, prior=list(map(str, prior)),
                 weights=list(map(str, draw)), denominator=str(den),
                 numerators=[list(map(str, row)) for row in risks],
                 first_steps=first_steps, trees=support,
                 without_probe=[str(x/den) for x in bounds[:5]],
                 without_deploy=[str(x/den) for x in bounds[5:]])
    (HERE/"exact.json").write_text(json.dumps(proof, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(proof["decimal"], active, list(map(float, prior)), list(map(float, draw)))
    print({k: (v["best"], v["next"], float(F(v["weighted_gap"]))) for k, v in first_steps.items()})


if __name__ == "__main__":
    main()
