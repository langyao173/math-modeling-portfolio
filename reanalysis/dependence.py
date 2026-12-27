"""The entire shared reserve frontier for all caps on pairing probabilities."""
from fractions import Fraction
from heapq import heappop, heappush

from numba import njit
import numpy as np
import pandas as pd

from capacity import OUT, boxes, cut, fields, scenarios


@njit
def dispatch(u, sink, amount, cap, cost, level, cursor, price):
    """Send a blocking flow using only arcs of zero reduced cost."""
    if u == sink:
        return amount
    sent = 0
    for v in range(cursor[u], len(level)):
        if (level[v] == level[u]+1 and cap[u, v] > 0
                and price[v] == price[u]+cost[u, v]):
            f = dispatch(v, sink, min(amount-sent, cap[u, v]), cap, cost, level, cursor, price)
            cap[u, v] -= f
            cap[v, u] += f
            sent += f
            if sent == amount:
                return sent
        cursor[u] = v+1
    return sent


@njit
def transport(bad, rows, cols, p, q, partial):
    """Send a maximum bad flow, then minimise the cost of completing both marginals."""
    n, m = bad.shape
    s, t = n+m, n+m+1
    cap = np.zeros((t+1, t+1), dtype=np.int64)
    cost = np.zeros_like(cap)
    nr, nc = rows.sum(), cols.sum()
    for j in range(m):
        cap[n+j, t] = nr*cols[j]*q
    for i in range(n):
        cap[s, i] = nc*rows[i]*q
        for j in range(m):
            cap[i, n+j] = p*rows[i]*cols[j]
            cost[i, n+j] = 1-int(bad[i, j])
            cost[n+j, i] = -cost[i, n+j]

    total = nr*nc*q
    sent = expense = 0
    price = np.zeros(t+1, dtype=np.int64)
    queue = np.zeros_like(price)
    level = np.zeros_like(price)
    cursor = np.zeros_like(price)
    while sent < total:
        level.fill(-1)
        queue[0] = s
        level[s] = 0
        begin, end = 0, 1
        while begin < end:
            u = queue[begin]
            begin += 1
            for v in range(t+1):
                if cap[u, v] and level[v] < 0 and price[v] == price[u]+cost[u, v]:
                    level[v] = level[u]+1
                    queue[end] = v
                    end += 1
        if level[t] < 0:
            # Integral costs leave at least one unit of slack across this cut.
            for v in range(t+1):
                if level[v] < 0:
                    price[v] += 1
            if partial:
                # At the first price increase the zero-cost phase gives a minimum cut.
                return sent, price, cap[n:n+m, :n].T
        else:
            cursor.fill(0)
            f = dispatch(s, t, total-sent, cap, cost, level, cursor, price)
            assert f > 0
            sent += f
            expense += price[t]*f
    return total-expense, price, cap[n:n+m, :n].T


def groups(z):
    """Merge identical neighbourhoods. Any block flow can be spread uniformly."""
    bits = np.ascontiguousarray(np.packbits(z, axis=1))
    keys = bits.view("V"+str(bits.shape[1])).ravel()
    return np.unique(keys, return_index=True, return_counts=True)[1:]


def risk(bad, bound, line=False, partial=False):
    assert bound >= 1
    p, q = bound.numerator, bound.denominator
    i, rows = groups(bad)
    j, cols = groups(bad.T)
    block = bad[i][:, j]
    value, price, flow = transport(block, rows, cols, p, q, partial)
    if not line:
        return value

    n, m = bad.shape
    size = rows[:, None]*cols
    assert (flow.sum(0) <= n*cols*q).all() and (flow.sum(1) <= m*rows*q).all()
    assert flow.sum() == (value if partial else n*m*q)
    assert (flow >= 0).all() and (flow <= size*p).all() and flow[block].sum() == value
    u, v = price[:len(rows)], price[len(rows):-2]
    intercept = int(n*m + m*(u @ rows) - n*(v @ cols))
    slope = int((size*np.maximum(v-u[:, None]-(~block), 0)).sum())
    assert slope >= 0 and intercept*q+slope*p == value
    return intercept, slope


def segments(bad):
    """Recover the lower envelope of affine dual upper bounds on failure mass."""
    def cross(a, b):
        return Fraction(b[0]-a[0], a[1]-b[1])

    def join(a, b):
        if a == b:
            return [a]
        x = cross(a, b)
        c = risk(bad, x, line=True)
        if c[0]+c[1]*x == a[0]+a[1]*x:
            return [a, b]
        assert a[1] > c[1] > b[1]
        return join(a, c)[:-1]+join(c, b)

    start, end = Fraction(1), Fraction(min(bad.shape))
    lines = join(risk(bad, start, True), risk(bad, end, True))
    for i, (intercept, slope) in enumerate(lines):
        stop = end if i+1 == len(lines) else cross(lines[i], lines[i+1])
        assert start <= stop <= end
        if start < stop:
            yield start, stop, intercept, slope
        start = stop


def expiry(bad, start, partial=False):
    """Extend a feasible plan until its supporting line meets the failure budget."""
    budget = Fraction(bad.size, 10)
    while True:
        intercept, slope = risk(bad, start, line=True, partial=partial)
        assert intercept+slope*start <= budget
        if not slope or start == min(bad.shape):
            return Fraction(min(bad.shape))
        bound = (budget-intercept)/slope
        if bound == start:
            return bound
        start = min(bound, Fraction(min(bad.shape)))


def separate(a, b):
    """Every price interval of two dedicated lines, including the right endpoint."""
    n, m = len(a), len(b)
    candidates = []
    first, second = boxes(a), boxes(b)
    for i, u in enumerate(first):
        for j, v in enumerate(second):
            high, low = sorted([Fraction(i, n), Fraction(j, m)], reverse=True)
            if high+low <= Fraction(1, 10):
                end = Fraction(min(n, m))
            else:
                end = (Fraction(1, 10)-high)/(low*(1-high))
            if end >= 1:
                candidates.append((int(u.sum()+v.sum()), -end, i, j, u, v))
    last = Fraction(0)
    for total, negative, i, j, u, v in sorted(candidates):
        if -negative > last:
            yield -negative, total, i, j, u, v
            last = -negative


def frontier(paths, guard, partial=False):
    """Settle all prices in one search, in ascending order of total reserve."""
    n, m, _ = paths.shape
    assert (n*m) % 10  # Equality to 10% cannot persist at unrestricted pairing.
    planes = np.ascontiguousarray(paths.transpose(2, 0, 1))
    # Every design must already cover 90% at independence in each year.
    axes = [np.unique(np.sort(q.ravel())[-(n*m//10+1):]) for q in planes]
    assert all(x[0] > 0 for x in axes)
    x, y, z = axes
    heap = []

    def push(lo, hi):
        price = int(x[lo[0]]+y[lo[1]]+z[lo[2]])
        if price <= guard:
            heappush(heap, (price, lo, hi))

    push((0, 0, 0), (len(x)-1, len(y)-1, len(z)-1))
    records = []
    reached = Fraction(1)
    while heap and reached < min(n, m):
        price, lo, hi = heappop(heap)
        # A cheaper plan already works through 'reached'. Even the most
        # generous reserve in this box must strictly extend that interval.
        best = (x[hi[0]], y[hi[1]], z[hi[2]])
        bad = (planes[0] > best[0]) | (planes[1] > best[1]) | (planes[2] > best[2])
        if 10*int(bad.sum()) > n*m:
            continue
        if records and 10*risk(bad, reached, partial=partial) >= n*m*reached.denominator:
            continue
        if lo == hi:
            new = expiry(bad, reached, partial=partial)
            assert new > reached
            if records and records[-1][0] == price:
                records.pop()
            records.append((price, new, best, int(bad.sum())))
            reached = new
        else:
            j = max(range(3), key=lambda i: axes[i][hi[i]]-axes[i][lo[i]])
            axis = axes[j]
            value = (axis[hi[j]]+axis[lo[j]])//2
            split = int(axis.searchsorted(value, side="right"))-1
            push(lo, hi[:j]+(split,)+hi[j+1:])
            push(lo[:j]+(split+1,)+lo[j+1:], hi)
    assert reached == min(n, m) and records[-1][0] == guard
    return records


def shared_table(shared, scale):
    left = Fraction(1)
    schedule = []
    for price, right, plan, count in shared:
        schedule.append(dict(dog_units=scale, start=str(left), start_included=left == 1,
                             end=str(right), pooled=price, **fields("reserve", plan),
                             independent_bad=count))
        left = right

    return schedule


def analyse(a, b, scale):
    b = b*scale
    paths = a[:, None, :]+b[None, :, :]
    prices = list(separate(a, b))
    shared = frontier(paths, prices[-1][1])
    intervals = []
    left = Fraction(1)
    for end, dedicated, i, j, u, v in prices:
        # Within a constant dedicated price, the shared optimum can only rise.
        k = next(k for k, item in enumerate(shared) if item[1] > left)
        first, through, best, _ = shared[k]
        final, _, last, _ = next(item for item in shared if item[1] >= end)
        row = dict(dog_units=scale, start=str(left), start_included=left == 1, end=str(end),
                   omit_cat=i, omit_dog=j, dedicated=dedicated, **fields("cat", u), **fields("dog", v),
                   first_shared=first, **fields("first", best), through=str(min(through, end)),
                   end_shared=final, **fields("end", last))
        if through < end:
            row.update(next_shared=shared[k+1][0], **fields("next", shared[k+1][2]))
        intervals.append(row)
        left = end

    initial = (paths > shared[0][2]).any(2)
    forced = initial.size-cut(~initial, Fraction(min(initial.shape)))
    envelopes = []
    for x, y, intercept, slope in segments(initial):
        if x == 1:
            assert intercept == forced and slope == int(initial.sum())-forced
            assert y >= Fraction(min(initial.shape), min(initial.shape)-1)
        envelopes.append(dict(dog_units=scale, start=str(x), end=str(y),
                              intercept=intercept, slope=slope, scale=initial.size))
    print(scale, len(shared), "shared prices,", len(prices), "dedicated prices,", len(envelopes), "risk segments")
    return intervals, envelopes, shared_table(shared, scale)


if __name__ == "__main__":
    a, b, *_ = scenarios()
    results = [analyse(a, b, d) for d in (1, 2, 4)]
    for name, group in zip(("capacity_prices", "capacity_risk", "capacity_shared"), zip(*results)):
        table = pd.DataFrame([row for part in group for row in part])
        table.to_csv(OUT/f"{name}.csv", index=False, lineterminator="\n")
