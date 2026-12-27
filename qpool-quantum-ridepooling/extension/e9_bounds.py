"""Additive bounds on withdrawals at exact cost and on cost with limited withdrawals."""
from collections import defaultdict
from heapq import heappop, heappush
from math import ceil

from e8_commitments import menus, reference, write


def layers(periods, optimal):
    """At each pooled quota, allow each period to spend the full rounding slack."""
    events = defaultdict(int)
    for case in periods.values():
        for p, a, b in case.edges:
            events[p] += b-a
    allowed = {k: [(0,)] for k in periods}
    q = 0
    for price, width in sorted(events.items()):
        a, b = price.numerator, price.denominator
        reduced = {}
        base = left = right = 0
        for key, case in periods.items():
            z = [b*c-a*k for k, c in enumerate(case.best)]
            floor = min(z)
            base += floor
            reduced[key] = [v-floor for v in z]
            left += z.index(floor)
            right += len(z)-1-z[::-1].index(floor)
        assert (left, right) == (q, q+width)
        for j in range(1, width+1):
            q += 1
            gap = b*optimal[q]-a*q-base
            assert 0 <= gap < b
            for key, values in reduced.items():
                counts = tuple(k for k, v in enumerate(values) if v <= gap)
                # At the right endpoint the total of the tied maxima is required.
                allowed[key].append((max(counts),) if j == width else counts)
    assert q+1 == len(optimal)
    return allowed


def price_bound(case, layers, unrestricted):
    """The first addition in each period is free in this relaxation."""
    cost = {0: 0}
    for counts in layers[1:]:
        next_cost = {}
        for k in counts:
            if not unrestricted and case.best[k] != case.lower[k]:
                continue
            for m in case.cheapest[k]:
                next_cost[m] = min(z+max(0, (m & ~s).bit_count()-1) for s, z in cost.items())
        cost = next_cost
    return min(cost.values())


def single_bound(case, weight, minute):
    """Shortest path on the relaxed local graph under both unit caps."""
    fees = {m: c-ceil(case.lower[m.bit_count()]) for m, c in case.cost.items()
            if c-case.lower[m.bit_count()] < 2}
    costs = {0: 0}
    todo = [(0, 0)]
    while todo:
        c, s = heappop(todo)
        if c != costs[s]:
            continue
        if s.bit_count() == case.n:
            return c
        for m, fee in fees.items():
            plus, minus = (m & ~s).bit_count(), (s & ~m).bit_count()
            if plus > 2 or minus > 1:
                continue
            # At most one period can make either kind of charged move.
            charge = int(plus == 2 or (plus == 1 and minus == 1))
            value = c+weight*charge+minute*fee
            if m not in costs or value < costs[m]:
                costs[m] = value
                heappush(todo, (value, m))
    raise AssertionError("No path under the two unit caps")


def collision(periods):
    """Two zero-charge paths cannot coexist on either side of price 14."""
    a = periods["f16_e300_s11/4"]
    b = periods["f32_e300_s11/9"]
    assert single_bound(a, 1, 0) == single_bound(b, 1, 0) == 0
    live = {0}
    while True:
        new = {m for m, c in a.cost.items() if c-a.lower[m.bit_count()] < 2
               and any((m ^ s).bit_count() <= 1 for s in live)}
        if new == live:
            break
        live = new
    assert all(a.cost[m]-a.lower[m.bit_count()] >= 1 for m in live if m.bit_count() >= 4)
    assert a.lower[4]-a.lower[3] == 12 and b.lower[7]-b.lower[6] == 17
    # At p >= 14, A needs at least four. At p <= 14, B can have at most six.
    # B must then cross from seven to eight below a unit gap, with a single bit.
    seven, eight = [[m for m in b.masks[k] if b.cost[m]-b.lower[k] < 1] for k in (7, 8)]
    assert seven == [367] and eight == [509] and (367 ^ 509).bit_count() > 1


def bounds(periods, optimal):
    collision(periods)
    groups = layers(periods, optimal)
    rows = []
    for key, case in periods.items():
        strict = price_bound(case, groups[key], False)
        free = price_bound(case, groups[key], True)
        assert strict-free in (0, 1)
        rows.append(dict(period=key, feasible_masks=len(case.cost), capacity=case.n,
                         supported_only=strict, unrestricted=free, saving=strict-free,
                         forced_minute=single_bound(case, 0, 1),
                         withdrawal=single_bound(case, 1, 0),
                         one_to_one=single_bound(case, 1, 1),
                         two_to_one=single_bound(case, 2, 1)))
    return rows


if __name__ == "__main__":
    data = bounds(menus(), reference())
    print("Lower bounds", sum(r["supported_only"] for r in data), sum(r["unrestricted"] for r in data))
    for name in ("forced_minute", "withdrawal", "one_to_one", "two_to_one"):
        print(name, sum(r[name] for r in data))
    write("e9_bounds", data)
