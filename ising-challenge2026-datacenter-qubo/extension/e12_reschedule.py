"""Cover the power range with small changes between consecutive schedules."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import defaultdict
from csv import DictWriter, writer
from fractions import Fraction
from itertools import product
from math import floor
import sys

from e11_quote import CENT, TICKS, OUT, rows, records, job_data, recover

BUDGETS = (1, 2, 3, 5, 10)


def transfer_layers(groups):
    """Bucket count choices by required net flow out of each earlier hour."""
    layers = [[] for _ in range(24)]
    for i, g in enumerate(groups):
        a, b = int(g["origin"]), int(g["destination"])
        weight = int(g["power_ticks"])*(1 if a < b else -1)
        layers[min(a,b)].append((i, max(a,b), weight, int(g["size"])))
    for layer in layers:
        possible = defaultdict(list)
        for counts in product(*(range(n+1) for _,_,_,n in layer)):
            incoming = defaultdict(int)
            for (_,late,w,_), k in zip(layer, counts):
                incoming[late] += w*k
            possible[sum(incoming.values())].append((tuple(incoming.items()),counts))
        yield [row[0] for row in layer], possible


def equivalent(counts, groups, layers):
    """All class counts with the specified 24 hourly loads, allowing different link flows."""
    required = [0]*24
    for g, k in zip(groups, counts):
        power = int(g["power_ticks"])*k
        required[int(g["origin"])] += power
        required[int(g["destination"])] -= power
    state = [0]*len(groups)

    def walk(h):
        if h == len(layers):
            yield tuple(state)
            return
        ids, bucket = layers[h]
        for incoming, x in bucket.get(required[h], ()):
            for i, k in zip(ids, x):
                state[i] = k
            for v, power in incoming:
                required[v] += power
            yield from walk(h+1)
            for v, power in incoming:
                required[v] -= power
    yield from walk(0)


def changes(a, b):
    # Group members use the same order at every cap. Prefixes attain the lower bound.
    return sum(abs(i-j) for i, j in zip(a, b, strict=True))


def catalogue(data, groups):
    plans = {int(r["cap"]): tuple(int(r[f"g{i}"]) for i in range(len(groups))) for r in rows("e10_plans")}
    layers = list(transfer_layers(groups))
    by_peak = {}
    for cap, peak, cost, _ in data:
        x = plans[cap]
        if peak in by_peak:
            assert (cost, x) == by_peak[peak][:2]
        else:
            alternatives = tuple(equivalent(x, groups, layers))
            assert x in alternatives
            by_peak[peak] = cost, x, alternatives
    return plans, by_peak


def cover(data, by_peak, cents, expand):
    """Paths in order of strictly increasing right endpoints, using the E11 lower bounds."""
    lower = [-row[3] for row in data]
    choices = []
    for peak, (value, original, alternatives) in by_peak.items():
        j = bisect_right(lower, cents*CENT-value)-1
        if j >= 0 and data[j][0] >= peak:
            for x in alternatives if expand else [original]:
                choices.append((data[j][0], peak, x, value, value-data[j][3]))
    choices.sort()
    ends = [a[0] for a in choices]
    # Two lexicographic criteria share the very same feasible edges.
    size_first, edits_first = [], []
    for i, (end, peak, x, _, _) in enumerate(choices):
        if peak == data[0][0]:
            size_first.append((1, 0, -1))
            edits_first.append((0, 1, -1))
            continue
        left = bisect_left(ends, peak-1)
        right = bisect_left(ends, end)
        edges = [(j, changes(x, choices[j][2])) for j in range(left, right) if size_first[j] is not None]
        size_first.append(min(((size_first[j][0]+1, size_first[j][1]+d, j)
                               for j, d in edges), default=None))
        edits_first.append(min(((edits_first[j][0]+d, edits_first[j][1]+1, j)
                                for j, d in edges), default=None))

    for name, score in [("size", size_first), ("edits", edits_first)]:
        _, i = min((score[j], j) for j in range(bisect_left(ends, data[-1][0]), len(ends))
                   if score[j] is not None)
        path = []
        while i != -1:
            path.append(choices[i])
            i = score[i][2]
        yield name, path[::-1]


def trace(data, path, cents, expand, priority):
    start, prev = data[0][0], None
    for end, peak, x, cost, gap in path:
        assert peak <= start <= end and 0 <= gap <= cents*CENT
        yield dict(cents=cents, expanded=int(expand), priority=priority, first_tick=start,
                   last_tick=end if end < data[-1][0] else "", peak=peak, risk_usd=float(cost),
                   gap_usd=float(gap), edits=0 if prev is None else changes(x, prev),
                   counts=" ".join(map(str, x)))
        start, prev = end+1, x
    assert start == data[-1][0]+1


def build():
    data = records()
    _, groups, jobs, hours = job_data()
    plans, by_peak = catalogue(data, groups)
    print(len(by_peak), "load profiles,", sum(len(a[2]) for a in by_peak.values()), "count vectors")
    old = [plans[int(r["plan"])] for r in rows("e11_offers")]
    print("Original menu", len(old), sum(changes(a, b) for a, b in zip(old, old[1:])))
    summary, paths = [], []
    checked = set()
    for cents in BUDGETS:
        for expand in (False, True):
            for priority, path in cover(data, by_peak, cents, expand):
                panel = list(trace(data, path, cents, expand, priority))
                edits = [a["edits"] for a in panel]
                summary.append(dict(cents=cents, expanded=int(expand), priority=priority,
                                    plans=len(path), edits=sum(edits), largest=max(edits),
                                    gap_usd=max(a["gap_usd"] for a in panel)))
                if expand:
                    paths.extend(panel)
                    for _, peak, x, value, _ in path:
                        if x not in checked:
                            _, load, risk = recover({f"g{i}": k for i, k in enumerate(x)}, groups, jobs, hours)
                            assert max(load) == peak and risk == value
                            checked.add(x)
                print(cents, int(expand), priority, len(path), sum(edits), max(edits), flush=True)
    for name, table in [("changes", summary), ("paths", paths)]:
        with (OUT/f"e12_{name}.csv").open("w", encoding="utf8", newline="") as f:
            out = DictWriter(f, fieldnames=table[0], lineterminator="\n")
            out.writeheader()
            out.writerows(table)


def select(kw, cents, priority):
    cap = floor(kw*TICKS)
    table = "e13_paths" if priority == "largest" else "e12_paths"
    candidates = [r for r in rows(table) if int(r["cents"]) == cents and r["priority"] == priority
                  and int(r["first_tick"]) <= cap and (not r["last_tick"] or cap <= int(r["last_tick"]))]
    if not candidates:
        raise ValueError("Insufficient power for all jobs")
    row, = candidates
    base, groups, jobs, hours = job_data()
    x = {f"g{i}": int(k) for i, k in enumerate(row["counts"].split())}
    chosen, load, _ = recover(x, groups, jobs, hours)
    assert max(load) == int(row["peak"]) <= cap
    out = writer(sys.stdout, lineterminator="\n")
    out.writerow(["job_id", "action_id"])
    out.writerows((job, chosen.get(job, action)) for job, action in base.items())


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("cap_kw", nargs="?", type=Fraction, help="Print job assignments at this capacity")
    cli.add_argument("--cents", type=int, choices=BUDGETS, default=1)
    cli.add_argument("--priority", choices=["size", "edits", "largest"], default="edits")
    args = cli.parse_args()
    if args.cap_kw is None:
        build()
    else:
        select(args.cap_kw, args.cents, args.priority)
