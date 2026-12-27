"""Least extra loss needed to keep every sector promise as funding increases.

Build the exact mixed-radix lattice of local offers. Compare the sorted
vector at every point to all unconstrained leximin records. A path uses
only one-coordinate upgrades, so a price is never refunded along the path.
"""
from csv import DictWriter
from fractions import Fraction
from math import prod

import numpy as np
from numba import njit

from fair_prices import OUT, groups, frontier, money


def key(vector):
    return sum(x*101**i for i, x in enumerate(sorted(vector, reverse=True)))


@njit(cache=True)
def classify(size, step, loss, levels, keys):
    n = size[0]*step[0]
    price = np.empty(n, np.int64)
    next_record = np.empty(n, np.int16)
    ordered = np.empty(7, np.int64)
    for v in range(n):
        cost = 0
        for j in range(7):
            a = (v//step[j]) % size[j]
            cost += loss[j, a]
            x = levels[j, a]
            k = j
            while k > 0 and ordered[k-1] > x:
                ordered[k] = ordered[k-1]
                k -= 1
            ordered[k] = x
        rank = 0
        for x in ordered:
            rank = 101*rank+x
        price[v] = cost
        next_record[v] = np.searchsorted(keys, rank, side="right")
    return price, next_record


@njit(cache=True)
def bottlenecks(size, step, price, nxt, caps):
    """Exact additive optimum and a candidate for the proportional optimum."""
    n = len(price)
    cash = np.zeros(n, np.int64)
    ratio = np.zeros(n)
    take = np.full(n, -1, np.int8)
    for v in range(n-2, -1, -1):
        due = caps[nxt[v]]
        floor, rate = price[-1], np.inf
        for j in range(7):
            if (v//step[j]) % size[j] == size[j]-1:
                continue
            w = v+step[j]
            floor = min(floor, max(cash[w], price[w]-due))
            r = max(ratio[w], price[w]/due)
            if r < rate:
                rate, take[v] = r, j
        cash[v], ratio[v] = floor, rate
    return cash[0], take


@njit(cache=True)
def refine(size, step, price, nxt, allowance, strict):
    """Minimise total cost over all frontier records at the optimal ceiling.

    In the same pass, ask whether the ceiling can be strictly reduced.
    Both tests are integer comparisons. Unreachable states have value -1.
    """
    n = len(price)
    better = np.zeros(n, np.bool_)
    better[-1] = True
    total = np.full(n, -1, np.int64)
    total[-1] = 0
    take = np.full(n, -1, np.int8)
    for v in range(n-2, -1, -1):
        i = nxt[v]
        if price[v] > allowance[i]:
            continue
        for j in range(7):
            if (v//step[j]) % size[j] == size[j]-1:
                continue
            w = v+step[j]
            if price[w] > allowance[i] or total[w] < 0:
                continue
            if better[w] and price[w] <= strict[i]:
                better[v] = True
            cost = total[w]+price[w]*(nxt[w]-i)
            if total[v] < 0 or cost < total[v]:
                total[v], take[v] = cost, j
    return total[0], better[0], take


def chain(step, take):
    v = 0
    while v != len(take)-1:
        assert take[v] >= 0
        w = v+int(step[take[v]])
        yield v, w
        v = w


def solve(d):
    # A free increase weakly improves every continuation. Retain its last level.
    choices = [list(dict(g).items()) for g in groups(d)]
    assert all(a < b and i < j for g in choices for (a, i), (b, j) in zip(g, g[1:]))
    benchmark = frontier(choices)
    assert benchmark == frontier(groups(d))
    caps = np.array([c for c, _ in benchmark], np.int64)
    keys = np.array([key(x) for _, x in benchmark], np.int64)
    size = np.array(list(map(len, choices)), np.int64)
    step = np.array([prod(map(int, size[j+1:])) for j in range(7)], np.int64)
    loss = np.zeros((7, max(size)), np.int64)
    levels = np.zeros_like(loss)
    for j, offers in enumerate(choices):
        loss[j, :len(offers)], levels[j, :len(offers)] = zip(*offers)
    assert np.all(np.diff(keys)>0) and np.all(np.diff(caps)>0)
    assert int(caps[-1])*len(caps) < 2**63
    price, nxt = classify(size, step, loss, levels, keys)
    assert nxt[0] == 1 and nxt[-1] == len(caps) and np.max(nxt[:-1]) < len(caps)
    cash, trial = bottlenecks(size, step, price, nxt, caps)
    rate = max(Fraction(int(price[w]), int(caps[nxt[v]])) for v, w in chain(step, trial))

    def vector(v):
        return tuple(choices[j][(v//step[j]) % size[j]][1] for j in range(7))

    panel, steps = [], []
    for policy in ("cash", "rate"):
        bounds = [Fraction(int(c)+cash) if policy == "cash" else rate*int(c) for c in caps]
        allow = np.array([x.numerator//x.denominator for x in bounds], np.int64)
        strict = np.array([(x.numerator-1)//x.denominator for x in bounds], np.int64)
        total, better, take = refine(size, step, price, nxt, allow, strict)
        assert total >= 0 and not better
        rows = [(0, vector(0))]
        for h, (u, v) in enumerate(chain(step, take), 1):
            a, b = int(nxt[u]), int(nxt[v])
            x = vector(v)
            assert len(rows) == a and price[v] <= allow[a]
            assert all(i <= j for i, j in zip(rows[-1][1], x))
            steps.append(dict(count=d, rule=policy, number=h,
                              sector=int(take[u]), first_record=a, records=b-a,
                              price=money(int(price[v])), **{f"sector_{i}": x[i] for i in range(7)}))
            rows.extend([(int(price[v]), x)]*(b-a))
        assert len(rows) == len(benchmark) and sum(c for c, _ in rows) == total
        over = [c-b for (c, _), (b, _) in zip(rows, benchmark)]
        ratios = [Fraction(c, b) for (c, _), (b, _) in zip(rows, benchmark) if b]
        assert (max(over) == cash if policy == "cash" else max(ratios) == rate)
        ceiling = [0]*7
        menu = [dict((level, value) for value, level in g) for g in choices]
        for i, ((c, x), (b, target)) in enumerate(zip(rows, benchmark)):
            assert key(x) >= key(target) and c == sum(g[z] for g, z in zip(menu, x))
            ceiling = list(map(max, ceiling, target))
            history = sum(g[z] for g, z in zip(menu, ceiling))
            panel.append(dict(count=d, rule=policy, record=i, benchmark=money(b), price=money(c),
                              extra=money(c-b), multiplier=str(Fraction(c, b)) if b else "1",
                              preserve_every_component=money(history),
                              **{f"sector_{j}": x[j] for j in range(7)}))
        print(d, len(price), len(rows), policy, money(max(over)), float(max(ratios)),
              money(total-sum(b for b, _ in benchmark)), flush=True)
    return panel, steps


if __name__ == "__main__":
    results = [solve(d) for d in (1, 2)]
    for name, blocks in zip(("pledges", "upgrades"), zip(*results)):
        with (OUT/f"{name}.csv").open("w", encoding="utf8", newline="") as stream:
            writer = DictWriter(stream, fieldnames=list(blocks[0][0]), lineterminator="\n")
            writer.writeheader()
            for block in blocks:
                writer.writerows(block)
