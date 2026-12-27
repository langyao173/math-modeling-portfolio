"""Build dispatch paths for every quota, with exact costs and limited withdrawals.

Without arguments, regenerate the paths from the frozen snapshots. With
a policy and a quota, print that allocation using only the two sparse tables.
"""
import argparse
import csv
from fractions import Fraction
from itertools import product
from math import ceil, floor
import sys

from e8_commitments import OUT, envelope, menus, reference, write

# This pair covers all 47 exceptional quotas and saves two withdrawals.
PAIR = ["f16_e300_s11/1", "f48_e60_s11/46"]


def nested(periods):
    """Merge the lower-hull edges of the chosen local paths in slope order."""
    blocks = []
    for key, case in periods.items():
        order = case.nested()
        cost = {j: (case.cost[m],) for j, m in enumerate(order)}
        hull = envelope(cost)
        for a, b in zip(hull, hull[1:]):
            p = Fraction(cost[b][0]-cost[a][0], b-a)
            blocks.append((p, key, order[a+1:b+1]))
    for _, key, states in sorted(blocks):
        for m in states:
            yield None, {key: m}


def departures(old, new):
    return sum((m & ~new[i]).bit_count() for i, m in old.items())


def borrow(periods, current, key, new, price):
    """Split a noninteger-price jump using a single predesignated period.

    At each interior quota the main jump may already have happened.
    The second period then temporarily carries fewer requests.
    """
    case = periods[key]
    old = current[key]
    width = new.bit_count()-old.bit_count()
    for partner in PAIR:
        if partner == key:
            continue
        other = periods[partner]
        origin = current[partner]
        start = {key: old, partner: origin}
        finish = {key: new, partner: origin}
        choices = []
        for j in range(1, width):
            options = []
            for m in (old, new):
                k = origin.bit_count()+old.bit_count()+j-m.bit_count()
                if 0 <= k <= other.n:
                    for y in other.cheapest[k]:
                        cost = case.cost[m]-case.cost[old]+other.cost[y]-other.cost[origin]
                        if cost == ceil(price*j):
                            options.append({key: m, partner: y})
            choices.append(options)
        for seq in product(*choices):
            chain = [start, *seq, finish]
            lost = [departures(a, b) for a, b in zip(chain, chain[1:])]
            if max(lost) <= 2 and sum(lost) == (new & ~old).bit_count()-1:
                return chain[1:]
    raise AssertionError((key, price, old, new))


def alternatives(periods):
    """Local changes along the face where one minute buys one withdrawal."""
    first, switches = {}, []
    for key, case in periods.items():
        path = first[key] = case.checkpoints(True, single=True)
        other = case.checkpoints(True, single=True, save=True)
        def billed(seq):
            return sum((m & ~s).bit_count()-1 for s, m in zip(seq, seq[1:]))
        gain = billed(path)-billed(other)
        if gain:
            switches.append((gain, key, other))
    assert sorted(x[0] for x in switches) == [1]*15+[2]
    for saving in range(18):
        choice = first.copy()
        need = saving
        for gain, key, other in sorted(switches, reverse=True):
            if need >= gain:
                choice[key] = other
                need -= gain
        assert need == 0
        yield saving, choice
    yield 18, choice


def joint_move():
    """A nonmonotone exchange across the seven- and eight-minute blocks.

    Extend A from five to eight, then drop one as B adds two. This reuses
    a withdrawal that B needed anyway. Return to the usual states by q=521.
    """
    a, b = "f48_e300_s11/5", "f32_e60_s11/72"
    yield Fraction(7), {a: 24080}
    yield Fraction(7), {a: 24208}
    yield Fraction(15, 2), {a: 24212}
    yield Fraction(15, 2), {a: 23700, b: 34}


def priced(periods, designated=None, choice=None, exchange=False):
    single = choice is not None
    blocks = []
    singles = {}
    for key, case in periods.items():
        path = choice[key] if single else case.checkpoints(key in designated)
        for old, new in zip(path, path[1:]):
            a, b = old.bit_count(), new.bit_count()
            p = case.lower[b]-case.lower[b-1]
            assert p == case.lower[a+1]-case.lower[a]
            rank = int(key in PAIR or case.n == 1)
            if single and case.n == 1 and p not in singles:
                rank = -1
            if exchange:
                if key == "f48_e300_s11/5" and p == 7:
                    continue
                if key == "f32_e60_s11/72" and p == Fraction(15, 2):
                    rank = -2
            blocks.append((p, rank, key, a, old, new))
            if case.n == 1:
                singles.setdefault(p, []).append((key, new))
    current = dict.fromkeys(periods, 0)
    for p, rank, key, a, old, new in sorted(blocks):
        assert current[key] == old
        width = new.bit_count()-a
        if rank == -2:
            assert current["f48_e300_s11/5"] == 19984 and new == 34
            for price, patch in joint_move():
                current.update(patch)
                yield price, patch
            continue
        if width == 1:
            states = [{key: new}]
        elif not single and p.denominator > 1:
            states = borrow(periods, current, key, new, p)
        elif single and periods[key].cost[new]-floor(p) < periods[key].cost[old]+ceil(p):
            i, m = singles[floor(p)][0]
            assert current[i] == m and width == 2
            states = [{key: new, i: 0}, {i: m}]
        else:
            guests = singles[ceil(p)][1:width] if single else singles[ceil(p)][:width-1]
            assert len(guests) == width-1 and not any(current[i] for i, _ in guests)
            states = [{i: m} for i, m in guests]
            states.append({key: new, **{i: 0 for i, _ in guests}})
        for updates in states:
            patch = {k: m for k, m in updates.items() if current[k] != m}
            current.update(patch)
            yield p, patch


def collect(periods, paths, name, sequence, optimal, routes, designated=None):
    current = dict.fromkeys(periods, 0)
    cost = count = total = peak = worst = exceptions = paid = 0
    at_price = None
    used = set()
    for q, (price, changes) in enumerate(sequence, 1):
        if price is not None and price != at_price:
            at_price = price
            a, b = price.numerator, price.denominator
            floors = {i: min(b*t-a*k for k, t in enumerate(case.best)) for i, case in periods.items()}
            off = {i for i, m in current.items() if b*periods[i].cost[m]-a*m.bit_count() > floors[i]}
        lost = 0
        for i, m in changes.items():
            case = periods[i]
            old = current[i]
            lost += (old & ~m).bit_count()
            count += m.bit_count()-old.bit_count()
            cost += case.cost[m]-case.cost[old]
            current[i] = m
            if price is not None:
                off.discard(i)
                if b*case.cost[m]-a*m.bit_count() > floors[i]:
                    off.add(i)
            if m:
                routes.add((i, m))
        assert q == count and cost >= optimal[q]
        if designated is not None:
            assert off <= designated and len(off) <= 1
            exceptions += bool(off)
            used.update(off)
        paid += cost-optimal[q]
        total += lost
        peak = max(peak, lost)
        worst = max(worst, cost-optimal[q])
        paths.append(dict(rule=name, quota=q, minutes=cost, extra=cost-optimal[q], dropped=lost,
                          price=price if designated is not None else "",
                          exception=" ".join(off) if designated is not None else "",
                          updates=" ".join(f"{i}={m}" for i, m in changes.items())))
    assert count+1 == len(optimal)
    print(name, worst, peak, total, paid, len(used), exceptions, flush=True)
    return dict(rule=name, worst_extra=worst, total_extra=paid, worst_dropped=peak, total_dropped=total,
                locations=len(used) if designated is not None else "",
                exceptions=exceptions if designated is not None else "",
                periods=" ".join(sorted(used)))


def build():
    periods, optimal = menus(), reference()
    with (OUT/"e9_bounds.csv").open(encoding="utf8") as f:
        bounds = list(csv.DictReader(f))
    special = {r["period"] for r in bounds if int(r["saving"])}
    base = sum(int(r["supported_only"]) for r in bounds)
    assert len(special) == 11 and set(PAIR) <= special
    order = PAIR+sorted(special-set(PAIR))
    paths, summaries, routes = [], [], set()
    for h in range(2, 12):
        designated = set(order[:h])
        stream = priced(periods, designated)
        r = collect(periods, paths, f"exact_{h}", stream, optimal, routes, designated)
        assert r["worst_extra"] == 0 and r["worst_dropped"] == 2
        assert r["total_dropped"] == base-h and r["locations"] == h and r["exceptions"] == 47
        summaries.append(r)
    def bound(column):
        return sum(int(b[column]) for b in bounds)

    assert bound("forced_minute") == 6 and bound("withdrawal")+1 == 75
    assert bound("one_to_one") == 99 and bound("two_to_one") == 175
    for saving, choice in alternatives(periods):
        stream = priced(periods, choice=choice, exchange=saving == 18)
        w = 93-saving
        r = collect(periods, paths, f"single_{w}", stream, optimal, routes)
        assert r["worst_extra"] == r["worst_dropped"] == 1
        assert r["total_dropped"] == w and r["total_extra"] == max(6, 99-w, 175-2*w)
        summaries.append(r)
    r = collect(periods, paths, "nested", nested(periods), optimal, routes)
    assert (r["worst_extra"], r["worst_dropped"]) == (11, 0)
    summaries.append(r)
    table = []
    for i, mask in sorted(routes):
        case = periods[i]
        requests = [r for j, r in enumerate(case.requests) if mask & (1 << j)]
        table.append(dict(period=i, mask=mask, count=len(requests), minutes=case.cost[mask],
                          requests=" ".join(map(str, requests)),
                          routes=" ".join(map(str, case.route[mask]))))
    write("e10_options", table)
    write("e10_paths", paths)
    write("e10_summary", summaries)


def export(rule, q):
    active = {}
    with (OUT/"e10_paths.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            if rule == r["rule"] and int(r["quota"]) <= q:
                active.update(s.split("=") for s in r["updates"].split())
    total = 0
    with (OUT/"e10_options.csv").open(encoding="utf8") as f:
        reader = csv.DictReader(f)
        w = csv.DictWriter(sys.stdout, fieldnames=reader.fieldnames, lineterminator="\n")
        w.writeheader()
        for r in reader:
            if active.get(r["period"]) == r["mask"]:
                w.writerow(r)
                total += int(r["count"])
    assert total == q


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("quota", nargs="?", type=int)
    cli.add_argument("--rule", choices=["nested", *[f"single_{j}" for j in range(75, 94)],
                                       *[f"exact_{j}" for j in range(2, 12)]],
                     default="exact_11")
    args = cli.parse_args()
    if args.quota is None:
        build()
    elif not 0 <= args.quota <= 1407:
        cli.error("Choose an integer quota between 0 and 1407")
    else:
        export(args.rule, args.quota)
