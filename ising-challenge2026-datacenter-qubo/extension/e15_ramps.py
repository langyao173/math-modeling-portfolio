"""Capacity-dependent dispatch for the 588-job instance. Python standard library."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from csv import DictWriter, writer
from fractions import Fraction as F
from math import floor
import sys

from e11_quote import CENT, TICKS, OUT, job_data, recover, records, rows
from e12_reschedule import changes

SHORT = 4416
LONG = 10000


def load(name):
    return [(int(r["first_tick"]), tuple(map(int, r["counts"].split()))) for r in rows(name)]


def check(path, bounds):
    """An interval uses its leftmost capacity and its rightmost cost requirement."""
    base, groups, jobs, hours = job_data()
    first = min(bounds)
    last = max(bounds)
    assert path[0][0] == first and path[-1][0] <= last
    ticks = sorted(bounds)
    intervals = []
    frontier = {}
    running = 0
    for i, ((a, x), (nxt, _)) in enumerate(zip(path, path[1:]+[(last+1, None)])):
        b = nxt-1
        limit = ticks[bisect_left(ticks, b)]
        assert a <= b and len(x) == len(groups)
        chosen, load, cost = recover({f"g{k}": v for k, v in enumerate(x)}, groups, jobs, hours)
        assert max(load) <= a and 0 <= cost-bounds[limit] <= CENT
        actions = {**base, **chosen}
        if i:
            edits = changes(x, path[i-1][1])
            assert edits == sum(previous[j] != act for j, act in actions.items())
        else:
            edits = 0
        previous = actions
        intervals.append(dict(first_tick=a, last_tick=b if i+1 < len(path) else "",
                              peak=max(load), risk_usd=float(cost), bound_at=limit,
                              excess_usd=float(cost-bounds[limit]), edits=edits, counts=" ".join(map(str, x))))

        # The smallest separation of two ordered intervals is attained at
        # their inward endpoints. A jump can skip multiple intervening offers.
        for j in range(i-1, -1, -1):
            gap = a-path[j+1][0]+1
            if gap > LONG:
                break
            d = changes(x, path[j][1])
            if gap not in frontier or frontier[gap][0] < d:
                frontier[gap] = d, path[j+1][0]-1, a
    jumps = []
    for gap, (d, a, b) in sorted(frontier.items()):
        if d > running:
            running = d
            jumps.append(dict(step_ticks=gap, largest=d, from_tick=a, to_tick=b))
    return intervals, jumps


def write(name, data):
    with (OUT/(name+".csv")).open("w", encoding="utf8", newline="") as f:
        output = DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(data)


def publish(path, bounds, name):
    intervals, jumps = check(path, bounds)
    assert [(r["step_ticks"], r["largest"]) for r in jumps] == [(1, 99), (SHORT+1, 100)]
    print(name, len(intervals), "intervals,", sum(r["edits"] for r in intervals),
          "edits over an increasing sweep,", max(r["excess_usd"] for r in intervals), "USD",
          file=sys.stderr)
    write(name, intervals)
    write(name+"_jumps", jumps)


def quote(path, cap, previous):
    base, groups, jobs, hours = job_data()
    ticks = [u for u, _ in path]

    def schedule(kw):
        tick = floor(kw*TICKS)
        if tick < ticks[0]:
            raise ValueError("Insufficient power to complete every job")
        _, x = path[bisect_right(ticks, tick)-1]
        chosen, load, risk = recover({f"g{k}": v for k, v in enumerate(x)}, groups, jobs, hours)
        assert max(load) <= tick
        return {**base, **chosen}, max(load), risk

    new, peak, cost = schedule(cap)
    old = schedule(previous)[0] if previous is not None else {}
    out = writer(sys.stdout, lineterminator="\n")
    out.writerow(["job", "previous_action", "new_action"])
    for job, action in new.items():
        if old.get(job) != action:
            out.writerow([job, old.get(job, ""), action])
    print("Rows", sum(old.get(k) != v for k, v in new.items()), "peak kW", peak/TICKS,
          "risk USD", float(cost), file=sys.stderr)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cap_kw", type=F, nargs="?")
    parser.add_argument("--previous", type=F, help="Only return assignments changed since this cap (kW)")
    parser.add_argument("--sweep", action="store_true", help="Use the lower total revision path from E17")
    args = parser.parse_args()
    name = "e17_sweep" if args.sweep else "e15_ramps"
    path = load(name)
    if args.cap_kw is not None:
        quote(path, args.cap_kw, args.previous)
    else:
        if args.previous is not None:
            parser.error("--previous requires a new cap")
        bounds = {a: lb for a, _, _, lb in records()}
        bounds.update({int(r["cap"]): F(r["lower"]) for r in rows("e15_bounds")})
        publish(path, bounds, name)
