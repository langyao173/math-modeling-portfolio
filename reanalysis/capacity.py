"""Three-year production reserves with two unpaired empirical error laws."""
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from trend import DATA, OUT, arrays, weight


def scenarios():
    tables = [pd.read_csv(DATA/f"e3_demographic_L{k}_windows.csv.gz") for k in (5, 7)]
    truth = tables[1].query("method=='naive'").pivot(index="sid", columns="h", values="actual")
    y = truth.to_numpy()
    last, (step, _), pattern = arrays(tables, truth.index)
    folds = np.random.default_rng(20261227).permutation(len(y)) % 5
    china = []
    for size in (5, 7):
        table = pd.read_csv(DATA/f"e3_china_L{size}.csv").query("origin==2025")
        china.append(table.assign(sid=table.species, h=table.year-table.origin))
    level, (delta, _), category = arrays(china, ["cat", "dog"])
    assert list(category) == ["slower", "slower"] and list(np.sign(delta[:, 0])) == [1, -1]

    use = pattern == "slower"
    forecast = level + weight(y[use], last[use], step[use])*delta
    error = np.empty_like(y)
    for k in range(5):
        train = use & (folds != k) & (folds != (k+1) % 5)
        test = use & (folds == k)
        alpha = weight(y[train], last[train], step[train])
        error[test] = (y[test]-last[test]-alpha*step[test])/last[test]
    # Preserve signed errors and the time order of each full path.
    out, groups = [], []
    for i, sign in enumerate((1, -1)):
        take = use & (step[:, 0]*sign > 0)
        ppm = np.ceil(np.round(error[take]*1e6, 6)).astype(np.int64)
        paths = ppm*int(level[i, 0])
        assert (paths+forecast[i]*1e6 > 0).all()
        groups.append(paths)
        out.append(pd.DataFrame(dict(sid=truth.index[take], fold=folds[take],
                                     group=("rising", "falling")[i],
                                     **{f"ppm{j+1}": ppm[:, j] for j in range(3)})))
    return *groups, forecast, pd.concat(out, ignore_index=True)


def boxes(paths):
    """Minimum total marginal reserve for each admissible number of omissions."""
    n = len(paths)
    limit = n//10
    top = np.sort(paths, axis=0)[::-1][:limit+1]
    assert np.all(top > 0)
    costs = np.full(limit+1, np.iinfo(np.int64).max)
    result = np.empty((limit+1, 3), dtype=np.int64)
    for x in np.unique(top[:, 0]):
        for y in np.unique(top[:, 1]):
            keep = (paths[:, 0] <= x) & (paths[:, 1] <= y)
            removed = n-int(keep.sum())
            if removed > limit:
                continue
            z = np.sort(paths[keep, 2])[::-1][:limit-removed+1]
            ids = np.arange(removed, limit+1)
            improve = costs[ids] > x+y+z
            ids, z = ids[improve], z[improve]
            result[ids, 0], result[ids, 1], result[ids, 2] = x, y, z
            costs[ids] = x+y+z
    return result


def dedicated(a, b, independent):
    n, m = len(a), len(b)
    left, right = boxes(a), boxes(b)
    candidates = ((int(u.sum()+v.sum()), i, j) for i, u in enumerate(left)
                  for j, v in enumerate(right)
                  if 10*(i*m+j*n-(i*j if independent else 0)) <= n*m)
    _, i, j = min(candidates)
    return left[i], right[j]


def cut(bad, cap, details=False):
    """Scale the network by nm times the denominator of the density bound."""
    n, m = bad.shape
    p, q = cap.numerator, cap.denominator
    if cap == 1:
        cells = int(bad.sum())
        return (0, 0, cells, cells) if details else cells
    assert cap >= 2 and n*m*q < 2**31
    row, col = np.nonzero(bad)
    s, t = n+m, n+m+1
    tails = np.r_[np.full(n, s), row, np.arange(m)+n]
    heads = np.r_[np.arange(n), col+n, np.full(m, t)]
    size = np.r_[np.full(n, m*q), np.full(len(row), p), np.full(m, n*q)]
    graph = csr_matrix((size, (tails, heads)), shape=(t+1, t+1))
    flow = maximum_flow(graph, s, t)
    if not details:
        return int(flow.flow_value)
    residual = graph-flow.flow
    residual.eliminate_zeros()
    reached = np.zeros(t+1, dtype=bool)
    reached[breadth_first_order(residual, s, return_predecessors=False)] = True
    i, j = int((~reached[:n]).sum()), int(reached[n:s].sum())
    cells = int(bad[reached[:n]][:, ~reached[n:s]].sum())
    value = (i*m+j*n)*q+cells*p
    assert value == flow.flow_value
    return i, j, cells, value


def first(left, right, test):
    while left < right:
        middle = (left+right)//2
        if test(middle):
            right = middle
        else:
            left = middle+1
    return left


def pooled(paths, cap, incumbent):
    """Prove a minimum over all shapes, with no proportionality restriction."""
    n, m, _ = paths.shape
    limit = n*m*cap.denominator//10
    z1, z2, z3 = np.ascontiguousarray(paths.transpose(2, 0, 1))
    best = incumbent
    calls = 0

    def feasible(x, y, z):
        nonlocal calls
        calls += 1
        return cut((z1 > x) | (z2 > y) | (z3 > z), cap) <= limit

    def thresholds(z):
        # Independence belongs to every uncertainty set.
        values = np.unique(np.sort(z.ravel())[-(n*m//10+1):])
        lo = first(0, len(values)-1, lambda k: cut(z > values[k], cap) <= limit)
        return values[lo:]

    x, y, z = map(thresholds, (z1, z2, z3))

    def search(a, b, c, d):
        nonlocal best
        budget = best.sum()-1
        upper = budget-x[a]-y[c]
        if upper < z[0]:
            return
        b = min(b, x.searchsorted(budget-y[c]-z[0], side="right")-1)
        d = min(d, y.searchsorted(budget-x[a]-z[0], side="right")-1)
        # All plans improving on the incumbent are dominated by this corner.
        if not feasible(x[b], y[d], upper):
            return
        if a == b and c == d:
            end = z.searchsorted(upper, side="right")-1
            h = first(0, end, lambda t: feasible(x[a], y[c], z[t]))
            best = np.array([x[a], y[c], z[h]])
        elif x[b]-x[a] >= y[d]-y[c]:
            mid = (a+b)//2
            search(a, mid, c, d)
            search(mid+1, b, c, d)
        else:
            mid = (c+d)//2
            search(a, b, c, mid)
            search(a, b, mid+1, d)

    assert feasible(*best)
    search(0, len(x)-1, 0, len(y)-1)
    return best, calls


def breakpoints(n, m):
    # The last saving must leave at least one uncovered cell in a feasible cut.
    caps = {Fraction(2), Fraction(min(n, m))}
    for i in range(n//10+1):
        for j in range(m//10+1):
            r = n*m-10*(i*m+j*n)
            for cells in range(1, r//20+1):
                cap = Fraction(r, 10*cells)
                if cap < min(n, m):
                    caps.add(cap)
    return sorted(caps)


def fields(prefix, values):
    return {f"{prefix}{h+1}": v for h, v in enumerate(values)}


def analyse():
    left, right, forecast, residuals = scenarios()
    n, m = len(left), len(right)
    assert (n, m) == (277, 128)
    caps = breakpoints(n, m)
    rows, switches = [], []
    for scale in (1, 2, 4):
        b = scale*right
        pair = left[:, None, :]+b[None, :, :]
        prices = {flag: dedicated(left, b, flag) for flag in (True, False)}
        robust = sum(prices[False]).sum()
        solutions = {}

        def solve(cap):
            if cap not in solutions:
                u, v = prices[cap == 1]
                r, calls = pooled(pair, cap, u+v)
                bad = (pair > r).any(axis=2)
                i, j, cells, value = cut(bad, cap, details=True)
                den = n*m*cap.denominator
                assert 10*value <= den
                solutions[cap] = dict(dog_units=scale, cap=str(cap), checks=calls,
                                      dedicated=(u+v).sum(), pooled=r.sum(), **fields("cat", u),
                                      **fields("dog", v), **fields("reserve", r),
                                      independent_bad=int(bad.sum()), unrestricted_bad=cut(bad, Fraction(m)),
                                      cut_rows=i, cut_cols=j,
                                      cut_cells=cells, bad_numerator=value, bad_denominator=den)
            return solutions[cap]

        for k in (1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128):
            rows.append(solve(Fraction(k)))
        index = first(0, len(caps)-1, lambda t: solve(caps[t])["pooled"] == robust)
        assert index > 0 and solve(caps[-1])["pooled"] == robust
        last, after = solve(caps[index-1]), solve(caps[index])
        assert last["pooled"] < after["pooled"] == robust
        assert last["cut_cells"] > 0 and last["bad_numerator"]*10 == last["bad_denominator"]
        switches.extend([dict(case="last saving", **last), dict(case="next candidate", **after)])
        print(scale, "last saving", last["cap"], last["pooled"]/1e8, robust/1e8, flush=True)
    points = pd.DataFrame(dict(year=np.arange(2026, 2029), cat=forecast[0], dog=forecast[1]))
    return dict(capacity_paths=residuals, capacity_forecasts=points,
                capacity=pd.DataFrame(rows), capacity_switch=pd.DataFrame(switches))


if __name__ == "__main__":
    for name, table in analyse().items():
        table.to_csv(OUT/f"{name}.csv", index=False, lineterminator="\n", float_format="%.12g")
