"""Reduce total changes on an increasing sweep without sacrificing either ramp bound."""
from bisect import bisect_left
from fractions import Fraction as F
from math import floor

import numpy as np

from e11_quote import CENT, job_data, records, rows
from e14_revisions import INF, ORIGIN, SCALE, network, small_stage, step64, viable
from e15_ramps import LONG, SHORT, load, publish, write


def subproblem(space, cap, budget):
    """Remove states that no assignment can use within the given cost limit."""
    stages, _, _, _, _, nets = space
    active = list(viable(cap, budget, stages))
    return [small_stage(s, active[i], active[i+1], nets[i], stages[i-1][1] if i else 1)
            for i, s in enumerate(stages)]


def candidates(stages, cap, dist, size, limit):
    """Least lower tariff for each accumulated distance to the count box."""
    levels = np.full((size, 1), INF, dtype=np.int64)
    levels[0] = 0
    parents = []
    for anchor, blocks, lines, ids, coords, idx, project in stages:
        loss = dist[np.array(ids, int), coords].sum(axis=1)
        steps = np.full(max(idx)+1, size, dtype=np.int64)
        np.minimum.at(steps, idx, loss)
        add = steps[project]
        minimum = np.full((size, len(add)), INF, dtype=np.int64)
        previous = np.full(minimum.shape, -1, dtype=np.int32)
        for paid in np.flatnonzero((levels < INF).any(axis=1)):
            for left, right, slot in blocks:
                costs, back = step64(levels[paid], len(slot), cap-anchor, left, right, ORIGIN, lines)
                next_row = paid+add[slot]
                keep = (costs < INF) & (next_row < size)
                minimum[next_row[keep], slot[keep]] = costs[keep]
                previous[next_row[keep], slot[keep]] = back[keep]
        levels = minimum
        parents.append((previous, add, loss))
    for level in np.flatnonzero(levels[:, 0] <= limit):
        x = np.zeros(len(dist), dtype=np.int64)
        pos, row = 0, level
        for stage, (previous, add, loss) in zip(reversed(stages), reversed(parents)):
            ids, coords, idx, project = stage[3:]
            selected = np.flatnonzero((idx == project[pos]) & (loss == add[pos]))[0]
            x[ids] = coords[selected]
            pos, row = previous[row, pos], row-add[pos]
            assert pos >= 0
        assert pos == row == 0 and dist[np.arange(len(x)), x].sum() == level
        yield x


def main():
    _, groups, _, hours = job_data()
    space = network(groups, hours)
    path = load("e15_ramps")
    bounds = {cap: lb for cap, _, _, lb in records()}
    bounds.update({int(r["cap"]): F(r["lower"]) for r in rows("e15_bounds")})
    ticks = sorted(bounds)
    first = np.array([t for t, _ in path])
    last = np.r_[first[1:]-1, ticks[-1]]
    limits = [bounds[ticks[bisect_left(ticks, b)]]+CENT for b in last]
    plans = np.array([x for _, x in path])
    levels = np.arange(max(int(g["size"]) for g in groups)+1)
    active = {}
    history = []
    while True:
        moved = rejected = 0
        # All neighbours are read from the current path, including newly changed rows.
        order = range(len(path)) if len(history) % 2 == 0 else reversed(range(len(path)))
        for i in order:
            a, b = first[i], last[i]
            left, right = plans[max(0, i-1)], plans[min(len(path)-1, i+1)]
            if i == 0:
                left = right
            if i == len(path)-1:
                right = left
            lo, hi = np.minimum(left, right), np.maximum(left, right)
            dist = np.maximum(lo[:, None]-levels, 0)+np.maximum(levels-hi[:, None], 0)
            size = int(dist[np.arange(len(groups)), plans[i]].sum())
            if not size:
                continue
            if i not in active:
                active[i] = subproblem(space, int(a), floor(limits[i]*SCALE))
            # Round outwards for the graph and inwards for accepting new schedules.
            limit = floor((limits[i]-space[4])*SCALE)
            sep = np.maximum(first-b, a-last)
            near = (sep > 0) & (sep <= LONG)
            allowed = np.where(sep[near] <= SHORT, 99, 100)
            for x in candidates(active[i], int(a), dist, size, limit):
                if (abs(plans[near]-x).sum(axis=1) <= allowed).all():
                    plans[i] = x
                    moved += 1
                    break
                rejected += 1
            if not history and i % 40 == 0:
                print("Interval", i, "of", len(path), flush=True)
        history.append(dict(sweep=len(history)+1, improved=moved, rejected=rejected,
                            total_edits=int(abs(np.diff(plans, axis=0)).sum())))
        print(history[-1], flush=True)
        if not moved:
            break
    write("e17_iterations", history)
    starts = np.r_[True, (plans[1:] != plans[:-1]).any(axis=1)]
    publish([(int(t), tuple(map(int, x))) for t, x in zip(first[starts], plans[starts])],
            bounds, "e17_sweep")


if __name__ == "__main__":
    main()
