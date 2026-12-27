"""Minimum possible largest revision between adjacent power ticks on the E12 catalogue."""
from bisect import bisect_right
from csv import DictWriter
from heapq import heapify, heappop, heappush

from e12_reschedule import (BUDGETS, OUT, CENT, catalogue, records, job_data,
                             changes, recover, trace)


def graph(data, by_peak, cents):
    offers = []
    lower = [-row[3] for row in data]
    for peak, (cost, _, alternatives) in sorted(by_peak.items()):
        j = bisect_right(lower, cents*CENT-cost)-1
        if j >= 0 and data[j][0] >= peak:
            for x in alternatives:
                offers.append((data[j][0], peak, x, cost, cost-data[j][3]))
    start = [a[1] for a in offers]
    stop = [a[0] for a in offers]
    edges = [[] for _ in offers]
    for i, (_, _, x, _, _) in enumerate(offers):
        for j in range(i+1, bisect_right(start, stop[i]+1)):
            d = changes(x, offers[j][2])
            edges[i].append((j, d))
            edges[j].append((i, d))
    return start, stop, edges, offers


def furthest(start, stop, edges, limit):
    """At the same schedule an earlier arrival can always wait for a later one."""
    last = max(stop)
    q = [(a, i) for i, a in enumerate(start) if a == start[0]]
    heapify(q)
    reached = start[0]
    seen = [False]*len(edges)
    while q:
        t, i = heappop(q)
        if seen[i]:
            continue
        seen[i] = True
        reached = max(reached, stop[i])
        if reached == last:
            break
        for j, d in edges[i]:
            if seen[j] or d > limit:
                continue
            u = max(t+1, start[j])
            if u <= stop[j] and u <= stop[i]+1:
                heappush(q, (u, j))
    return reached


def cheapest(start, stop, edges, limit):
    """Minimise total edits at the bottleneck. Keep an earlier but more costly arrival."""
    last = max(stop)
    q = [(0, 1, a, i, -1) for i, a in enumerate(start) if a == start[0]]
    heapify(q)
    earliest = [last+1]*len(edges)
    labels = []
    while q:
        cost, n, t, i, parent = heappop(q)
        if t >= earliest[i]:
            continue
        earliest[i] = t
        here = len(labels)
        labels.append((t, i, parent))
        if stop[i] == last:
            seq = []
            while here >= 0:
                tick, node, here = labels[here]
                seq.append((tick, node))
            return cost, n, seq[::-1]
        for j, d in edges[i]:
            if d > limit:
                continue
            u = max(t+1, start[j])
            if u < earliest[j] and u <= stop[j] and u <= stop[i]+1:
                heappush(q, (cost+d, n+1, u, j, here))
    raise RuntimeError("No path at the estimated bottleneck")


def build():
    _, groups, jobs, hours = job_data()
    data = records()
    _, by_peak = catalogue(data, groups)
    summary, paths = [], []
    checked = set()
    for cents in BUDGETS:
        a, b, edges, offers = graph(data, by_peak, cents)
        lo, hi = -1, max(d for adj in edges for _, d in adj)
        while hi-lo > 1:
            mid = (lo+hi)//2
            if furthest(a, b, edges, mid) == data[-1][0]:
                hi = mid
            else:
                lo = mid
        fail = furthest(a, b, edges, lo)
        assert fail < data[-1][0]
        edits, size, seq = cheapest(a, b, edges, hi)
        # Truncating an offer leaves its earlier cost guarantee valid.
        path = []
        for (t, node), (nxt, _) in zip(seq, seq[1:]+[(data[-1][0]+1, -1)]):
            end, peak, x, value, gap = offers[node]
            assert peak <= t <= nxt-1 <= end
            if x not in checked:
                _, load, risk = recover({f"g{i}": k for i, k in enumerate(x)}, groups, jobs, hours)
                assert max(load) == peak and risk == value
                checked.add(x)
            path.append((nxt-1, peak, x, value, gap))
        rows_out = list(trace(data, path, cents, True, "largest"))
        assert sum(r["edits"] for r in rows_out) == edits and max(r["edits"] for r in rows_out) == hi
        assert len(rows_out) == size
        paths.extend(rows_out)
        summary.append(dict(cents=cents, largest=hi, edits=edits, plans=size, lower_limit=lo,
                            lower_last_tick=fail, gap_usd=max(r["gap_usd"] for r in rows_out)))
        print(summary[-1], flush=True)
    for name, table in [("bottleneck", summary), ("paths", paths)]:
        with (OUT/f"e13_{name}.csv").open("w", encoding="utf8", newline="") as f:
            out = DictWriter(f, fieldnames=table[0], lineterminator="\n")
            out.writeheader()
            out.writerows(table)


if __name__ == "__main__":
    build()
