"""Minimax inventory across fitted models, with or without one initial loss."""
from functools import reduce
from itertools import combinations

import numpy as np
import pandas as pd

from stock import MASKS, ORDERS, TRIPLES, indices, solve, write


def bits(v):
    return [j for j in range(v.bit_length()) if (v >> j) & 1]


def find(table, threshold, capacity, after_loss=False, ceilings=None):
    """Feasibility by branching on a currently unsupported fit and loss.

    A state is a set of stocked types and its subset with a spare. For a
    specified failure every feasible extension must either protect the failed
    type or complete one qualifying triple that avoids it.
    """
    must = 0
    if after_loss:
        must = sum(1 << int(j) for j in np.flatnonzero(ceilings < threshold))
        if 2*must.bit_count() > capacity:
            return None, 0
    offers = sorted((MASKS[row >= threshold].tolist() for row in table), key=len)
    if not offers[0]:
        return None, 0
    seen = set()

    def search(stock, spare):
        if (stock, spare) in seen:
            return None
        seen.add((stock, spare))
        room = capacity-stock.bit_count()-spare.bit_count()
        branch = None
        for group in offers:
            covered = [u for u in group if u & stock == u]
            if covered:
                if not after_loss:
                    continue
                # Only types common to all covered triples can break this fit.
                exposed = reduce(int.__and__, covered) & ~spare
                if not exposed:
                    continue
            if room == 0:
                return None
            add = [u for u in group if (u & ~stock).bit_count() <= room]
            if not add:
                return None
            if covered:
                lost = min((1 << j for j in bits(exposed)),
                           key=lambda v: sum(not (u & v) for u in add))
                choices = [(stock, spare | lost)]+[(stock | u, spare) for u in add if not u & lost]
            else:
                choices = [(stock | u, spare) for u in add]
            if branch is None or len(choices) < len(branch):
                branch = choices
                if len(branch) == 1:
                    break
        if branch is None:
            return stock, spare
        order = sorted(set(branch), key=lambda v: (v[0].bit_count()+v[1].bit_count(), v))
        tried = []
        for x, y in order:
            if any(x & u == u and y & v == v for u, v in tried):
                continue
            found = search(x, y)
            if found is not None:
                return found
            tried.append((x, y))
        return None

    return search(must, must), len(seen)


def nominal(table):
    candidates = np.unique(table)
    ceiling = table.max(1).min()
    worst = table.min(0)
    level, mask = worst.max(), int(MASKS[worst.argmax()])
    frontier = [(3, mask, level)]
    while level < ceiling:
        capacity = frontier[-1][0]+1
        lo, hi = np.searchsorted(candidates, [level, ceiling])
        hi += 1
        while hi-lo > 1:
            mid = (lo+hi)//2
            offer, _ = find(table, candidates[mid], capacity)
            if offer is None:
                hi = mid
            else:
                lo, mask = mid, offer[0]
        level = candidates[lo]
        frontier.append((capacity, mask, level))
    return frontier


def four_types(table, complete):
    # With exactly four types a failure leaves precisely one available triple.
    stocks = np.array(list(combinations(range(47), 4)))
    lookup = np.zeros((47, 47, 47), int)
    lookup[tuple(TRIPLES.T)] = np.arange(len(TRIPLES))
    affected = np.column_stack([lookup[tuple(np.delete(stocks, j, axis=1).T)] for j in range(4)])
    limits = table.min(0)[affected]
    worst = limits.min(1)
    records = worst == worst.max()
    eligible = np.flatnonzero(records & complete[stocks].all(1))
    best = eligible[table[:, affected[eligible]].max(2).min(0).argmax()]
    four = sum(1 << int(i) for i in stocks[best])
    # With five units and one duplicate, protect the most damaging loss.
    # Five distinct types are bounded by the all-types outage ceiling.
    remaining = np.sort(limits, axis=1)[:, 1]
    j = remaining.argmax()
    five = sum(1 << int(i) for i in stocks[j])
    spare = 1 << int(stocks[j, limits[j].argmin()])
    return four, five, spare, int(records.sum()), len(eligible)


def main():
    q, fields, complete = solve()
    table = q.max(2)
    all_types = (1 << len(fields))-1
    ceilings = np.array([table[:, MASKS & (1 << j) == 0].max(1).min() for j in range(47)])
    write(pd.DataFrame(dict(assay=fields, after_loss=ceilings)), "outages")
    installations, paths = [], []

    def describe(stock):
        return " ".join(str(fields[j]) for j in bits(stock))

    def record(scenario, capacity, stock, spare=0, loss=False, upper=None, nodes=None):
        first = table[:, MASKS & stock == MASKS].max(1).min()
        worst = first
        for failed in [-1]+(bits(stock & ~spare) if loss else []):
            active = stock if failed == -1 else stock ^ (1 << failed)
            menu = np.flatnonzero(MASKS & active == MASKS)
            subset = table[:, menu]
            best = menu[subset.argmax(1)]
            for h, ix in enumerate(best):
                path = fields[TRIPLES[ix, ORDERS[q[h, ix].argmax()]]]
                worst = min(worst, table[h, ix])
                paths.append(dict(scenario=scenario, capacity=capacity, fit=h,
                                  lost=-1 if failed < 0 else fields[failed],
                                  first=path[0], second=path[1], third=path[2], ratio=table[h, ix]))
        assert stock.bit_count()+spare.bit_count() <= capacity
        if upper is not None:
            assert abs(worst-upper) < 1e-12
        installations.append(dict(scenario=scenario, capacity=capacity, stock=describe(stock),
                                  backup=describe(spare), intact=first, guaranteed=worst,
                                  search_nodes=nodes))
        return worst

    ordinary = nominal(table)
    for k, stock, limit in ordinary:
        record("intact", k, stock, upper=limit)
    keep = complete[TRIPLES].all(1)
    for k, stock, limit in nominal(table*keep[None, :]):
        record("complete_fields", k, stock, upper=limit)

    four, five, spare, ties, complete_ties = four_types(table, complete)
    assert table[:, MASKS & four == MASKS].max(1).min() == ordinary[1][2]
    record("single_loss", 4, four, loss=True, upper=ceilings.min())
    assert record("single_loss", 5, five, spare, loss=True) > ceilings.min()
    # Duplicating each optimal k-type stock attains its intact value at 2k.
    # Ruling out any improvement at 2k+1 also proves optimality at 2k.
    for k, stock, limit in ordinary:
        if limit < table.max(1).min():
            better, nodes = find(table, np.nextafter(limit, np.inf), 2*k+1, True, ceilings)
            assert better is None
            record("single_loss", 2*k+1, stock, stock, True, limit, nodes)
        record("single_loss", 2*k, stock, stock, True, limit)
    record("all_types_no_spares", 47, all_types, loss=True, upper=ceilings.min())
    # A common order cannot change when the fitted model changes.
    fixed = q.min(0)
    print("One fixed order", fields[indices(fixed)], fixed.max())
    print("Optimal four-type stocks", ties, "with no historical blanks", complete_ties)
    result = pd.DataFrame(installations).sort_values(["scenario", "capacity"])
    write(result, "frontier")
    write(pd.DataFrame(paths), "paths")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
