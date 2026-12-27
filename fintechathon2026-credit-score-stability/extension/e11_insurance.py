"""Cost of limiting the number of promises exposed at any second cutoff.

An account has one vulnerable interval. A partial first-score adjustment
shortens it from one side. A flow of k units keeps at most k intervals active.
"""
from collections import defaultdict
from heapq import heappop, heappush
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from e10_corridor import R, GAP, OUT, individual, commit, forecast, inputs, respond, limits, hindsight


def exposures(x, left, right, band):
    """Return (account, start, stop, direction, ticks to remove) on half-open intervals."""
    a, b = band
    assert b-a <= 2*R-GAP
    rows = []
    for i in range(len(x)):
        raw = int(x[i])+R-GAP+1
        l, h = max(a, raw), min(b+1, int(right[i])+R-GAP+1)
        if l < h:
            rows.append((i, l, h, 1, h-raw))
        raw = int(x[i])-R
        l, h = max(a, int(left[i])-R), min(b+1, raw)
        if l < h:
            rows.append((i, l, h, -1, raw-l))
    assert len({r[0] for r in rows}) == len(rows)
    return rows


def depth(rows):
    steps = defaultdict(int)
    for _, l, h, _, _ in rows:
        steps[l] += 1
        steps[h] -= 1
    active = peak = 0
    for t in sorted(steps):
        active += steps[t]
        peak = max(peak, active)
    return peak


def schedules(x, rows, count_first):
    """Yield exact minimum movements for every depth, starting at zero.

    The private node for each row permits only one retained suffix or prefix.
    Edge fields are destination, residual capacity, unit cost and reverse index.
    """
    full = x.copy()
    for i, _, _, sign, amount in rows:
        full[i] += sign*amount
    yield 0, full
    if not rows:
        return
    weight = 1+sum(row[-1] for row in rows) if count_first else 0
    times = sorted({t for _, l, h, _, _ in rows for t in (l, h)})
    idx = {t: i for i, t in enumerate(times)}
    sink = len(times)-1
    graph = [[] for _ in range(len(times)+len(rows))]
    variants = []

    def arc(u, v, cap, cost):
        forward = [v, cap, cost, len(graph[v])]
        graph[v].append([u, 0, -cost, len(graph[u])])
        graph[u].append(forward)
        return forward

    for t in range(sink):
        arc(t, t+1, len(rows)+1, 0)
    for j, (i, l, h, sign, amount) in enumerate(rows, len(times)):
        if sign > 0:
            arc(j, idx[h], 1, 0)
        else:
            arc(idx[l], j, 1, 0)
        for u in range(idx[l], idx[h]):
            a, b = (u, j) if sign > 0 else (j, u+1)
            saved = h-times[u] if sign > 0 else times[u+1]-l
            bonus = 0
            if saved == h-l:
                saved = amount
                bonus = weight
            edge = arc(a, b, 1, -saved-bonus)
            variants.append((edge, i, sign*saved))

    # Initial residual graph is acyclic. Every private node lies strictly
    # between the two endpoint nodes of any of its variants.
    order = [2*i for i in range(len(times))]
    order += [2*idx[h]-1 if sign > 0 else 2*idx[l]+1 for _, l, h, sign, _ in rows]
    potential = [0]*len(graph)
    for u in sorted(range(len(graph)), key=order.__getitem__):
        for v, cap, cost, _ in graph[u]:
            if cap:
                potential[v] = min(potential[v], potential[u]+cost)

    for k in range(1, depth(rows)+1):
        dist = [None]*len(graph)
        prev = [None]*len(graph)
        dist[0], todo = 0, [(0, 0)]
        while todo:
            d, u = heappop(todo)
            if d != dist[u]:
                continue
            for edge in graph[u]:
                v, cap, cost, _ = edge
                if not cap:
                    continue
                alt = d+cost+potential[u]-potential[v]
                assert alt >= d
                if dist[v] is None or dist[v] > alt:
                    dist[v], prev[v] = alt, (u, edge)
                    heappush(todo, (alt, v))
        potential = [a+b for a, b in zip(potential, dist)]
        v = sink
        while v:
            u, edge = prev[v]
            edge[1] -= 1
            graph[v][edge[3]][1] += 1
            v = u
        y = full.copy()
        for edge, i, shift in variants:
            if not edge[1]:
                y[i] -= shift
        yield k, y


def main(paths):
    data = inputs(paths)
    results = []
    for key, (old, p, y, g, h, top, above, parent) in data.items():
        centre = forecast(data, key)
        band = centre-R//2, centre+R//2
        left, right, _ = individual(old, p, g, top)
        x, forced, cut = commit(old, p, g, top)
        full, _, t = commit(old, p, g, top, band)
        lo, hi = limits(y, h, above)
        assert t == cut and band[0] <= lo <= hi <= band[1]
        optimum = hindsight(*key)
        rows = exposures(x, left, right, band)
        peak = depth(rows)
        for count_first in (True, False):
            for k, z in schedules(x, rows, count_first):
                assert np.all((left <= z) & (z <= right))
                assert np.all(np.where(top, z >= cut+GAP, z <= cut))
                assert np.all((z == x) | g) and np.sum(g & (np.abs(z-old) > R)) == forced
                assert depth(exposures(z, left, right, band)) <= k
                assert (k or np.array_equal(z, full)) and (k < peak or np.array_equal(z, x))
                losses = forced+respond(z, y, h, above, parent)
                assert optimum <= losses <= optimum+k
                results.append(dict(cohort=key[0], model=key[1], fold=key[2],
                                    priority="count" if count_first else "distance", cap=k,
                                    changed=int(np.sum(z != x)), displacement_ticks=int(np.abs(z-x).sum()),
                                    from_raw_ticks=int(np.abs(z-p).sum()), exceptions=losses,
                                    hindsight=optimum))
        print(key, len(rows), "exposures, peak", peak, flush=True)
    df = pd.DataFrame(results)
    df.to_csv(OUT/"e11_insurance.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main(list(map(Path, sys.argv[1:])))
