"""Build a one-cent schedule for a changing power limit, starting from E13."""
from itertools import product
import json

import numpy as np

from e11_quote import CENT, OUT, job_data, records, rows
from e14_find import oracle
from e14_revisions import SCALE, network, restricted, solve
from e15_ramps import LONG, SHORT, changes, publish, write


def penalised(case, limit, distance, fixed=None):
    """Trace supported choices at the edge of the interval's cost allowance."""
    a, b = 0, 2*SCALE if fixed is None else SCALE//100
    for iteration in range(24 if fixed is None else 19):
        rate = (a+b)//2 if iteration else 0
        terms = np.rint(rate*distance).astype(np.int64)
        if fixed is not None:
            terms[72] += fixed*SCALE
        _, x, c = oracle(case, terms)
        if c <= limit:
            a = rate
            yield tuple(map(int, x))
        else:
            b = rate


def closest(banks):
    return min((changes(x, y), x, y) for x, y in product(*banks))


def earlier(cases, limit, left, right, levels):
    """Move between the two load profiles before 33.252768 kW."""
    banks = [{left}, {right}]
    # Encourage opposite sides of the observed change on the 11-to-12 link.
    # These penalties generate candidates. All constraints are checked separately.
    for j in (0, 1, 0, 1):
        _, x, y = closest(banks)
        target = np.array([y, x][j])[:, None]
        near = penalised(cases[j], limit, abs(target-levels), [levels < 14, levels >= 14][j])
        banks[j].update(q for q in near if changes([left, right][j], q) <= 99)
        distance, u, v = closest(banks)
        if distance <= 99 and v != right:
            return u, v
    raise ValueError("Could not connect the early schedules")


def blend(left, right, levels):
    a, b = np.array([left, right])[:, :, None]
    for p in [.5, .4, .6, .3, .7, .2, .8, .1, .9, 0, 1]:
        distance = abs((1-p)*a+p*b-levels)
        yield distance
        yield distance**2


def straddle(cases, limits, left, right, levels):
    """Keep a plan on each side of the 42.054432 kW drop."""
    banks = [{left}, {right}]
    for obj in blend(left, right, levels):
        for j, candidate in enumerate((left, right)):
            plans = penalised(cases[j], limits[j], obj)
            banks[j].update(x for x in plans if changes(x, candidate) <= 99)
        d, x, y = closest(banks)
        if d <= 99:
            return x, y
    raise ValueError("No pair of interpolating plans")


def middle(case, limit, left, right, near, levels):
    for obj in blend(left, right, levels):
        best = None
        for x in penalised(case, limit, obj):
            distances = [changes(x, p) for p in near]
            score = max(distances), sum(distances)
            if best is None or score < best[0]:
                best = score, x
        if best and best[0][0] <= 99:
            return best[1]
    raise ValueError(f"No intermediate plan at {case[0]}")


def initial(space, groups):
    bounds = {cap: low for cap, _, _, low in records()}
    existing = set(bounds)
    schedules = {int(r["first_tick"]): tuple(map(int, r["counts"].split()))
                 for r in rows("e13_paths") if r["cents"] == "1"}
    ticks = sorted(schedules)
    levels = np.arange(max(int(r["size"]) for r in groups)+1)
    original = schedules.copy()
    exact = json.loads((OUT/"e14_witness.json").read_text(encoding="utf8"))
    critical = exact["threshold"]
    error = space[4]

    def ceiling(cap):
        if cap not in bounds:
            bounds[cap] = solve(cap, *space[:5])[0]
        return int((bounds[cap]+CENT-error)*SCALE)

    for i in range(1, len(ticks)):
        t = ticks[i]
        left, right = original[ticks[i-1]], original[t]
        if changes(left, right) <= 99:
            continue
        first = t-LONG
        limit = ceiling(t-1)
        print("Connecting", t, flush=True)
        if t == critical:
            schedules[first] = tuple(exact["before"])
            schedules[t] = tuple(exact["after"])
            assert ticks[i+1] == t+SHORT
            schedules[t+LONG] = original[t+SHORT]
            case = restricted(t+SHORT, space)
            trial = penalised(case, ceiling(t+LONG-1), abs(np.array(exact["before"])[:, None]-levels))
            schedules[t+SHORT] = min(trial, key=lambda x: changes(x, exact["before"]))
        elif t == 33252768:
            cases = [restricted(a, space) for a in (t-2*LONG, first)]
            schedules[t-2*LONG], schedules[first] = earlier(cases, limit, left, right, levels)
        elif t == 42054432:
            cases = [restricted(a, space) for a in (first, t)]
            limits = [limit, ceiling(t+LONG-1)]
            schedules[first], schedules[t] = straddle(cases, limits, left, right, levels)
            schedules[t+LONG] = right
        else:
            near = [original[a] for a, b in zip(ticks, ticks[1:])
                    if a <= t-1+LONG and b > first-LONG]
            schedules[first] = middle(restricted(first, space), limit, left, right, near, levels)
    write("e15_bounds", [dict(cap=cap, lower=str(bounds[cap])) for cap in sorted(bounds.keys()-existing)])
    return sorted(schedules.items()), bounds


if __name__ == "__main__":
    _, groups, _, hours = job_data()
    path, bounds = initial(network(groups, hours), groups)
    publish(path, bounds, "e15_ramps")
