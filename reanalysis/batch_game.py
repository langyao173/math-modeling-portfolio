"""A finite-horizon minimax log-loss game on two frozen expert boards.

Each public action is a positive triple per match. Results in a batch are
observed together. The one-dimensional state is the experts' log wealth ratio.
"""
from itertools import product

import numpy as np
import pandas as pd

from tournament import OUT, YEARS, inputs


class Batch:
    def __init__(self, forecasts):
        self.p = forecasts
        self.n = m = len(forecasts)
        self.outcomes = np.array(list(product(range(3), repeat=m)))
        self.mask = np.eye(3)[self.outcomes]
        self.design = self.mask[:, :, :2].reshape(len(self.mask), 2*m)
        self.matrix = np.column_stack((self.design, np.ones(len(self.mask))))
        ratios = np.log(forecasts[:, 1, :]/forecasts[:, 0, :])
        self.order = ratios.argsort(axis=1, kind="stable")
        self.matches = np.arange(m)
        self.powers = 3**np.arange(m-1, -1, -1)
        self.shift = ratios[self.matches, self.outcomes].sum(axis=1)
        self.log_base = np.log(forecasts[:, 0, :])[self.matches, self.outcomes].sum(axis=1)

    def coupled(self, q):
        """A law on at most 2m+1 joint outcomes with these ordered marginals."""
        cdf = q[self.matches[:, None], self.order].cumsum(axis=1)[:, :2]
        cuts = np.r_[0., np.sort(cdf.ravel()), 1.]
        uniform = .5*(cuts[:-1]+cuts[1:])
        ranks = (uniform[:, None, None] > cdf).sum(axis=-1)
        support = self.order[self.matches, ranks] @ self.powers
        prob = np.diff(cuts)
        # Recompute the true marginals. Entropy supplies the dual lower bound
        # even if optimisation stopped early or the coupling is suboptimal.
        marginals = np.einsum("j,jik->ik", prob, self.mask[support])
        assert np.all(marginals > 0)
        return support, prob, -(marginals*np.log(marginals)).sum()

    def proposal(self, rhs, slopes):
        from scipy.optimize import minimize
        from scipy.special import softmax

        if self.n == 1:
            return softmax(rhs)[None, :]
        if np.ptp(slopes) < 1e-13:
            t = slopes[0]
            return softmax((1-t)*np.log(self.p[:, 0])+t*np.log(self.p[:, 1]), axis=1)

        def decode(z):
            h = np.zeros((self.n, 3))
            h[:, :2] = z[:-1].reshape(self.n, 2)
            return h

        def objective(z):
            h = decode(z)
            high = h.max(1, keepdims=True)
            u = np.exp(h-high)
            v = u.sum(1)
            grad = np.empty(len(z))
            grad[:-1] = (u[:, :2]/v[:, None]).ravel()
            grad[-1] = 1.
            return high.sum()+np.log(v).sum()+z[-1], grad

        t = slopes.mean()
        seed = (1-t)*self.p[:, 0]+t*self.p[:, 1]
        z = np.log(seed[:, :2]/seed[:, 2:]).ravel()
        start = np.r_[z, (rhs-self.design @ z).max()]
        constraints = {"type": "ineq", "fun": lambda x: self.matrix @ x-rhs, "jac": lambda x: self.matrix}
        result = minimize(objective, start, jac=True, method="SLSQP", constraints=constraints,
                          options={"ftol": 5e-14, "maxiter": 200})
        # The primal and dual values below decide whether this proposal suffices.
        return softmax(decode(result.x), axis=1)


def envelope(lines):
    """Max of the supplied affine functions, with active slopes for propagation."""
    stack, starts = [], []
    for slope, intercept in sorted(lines):
        if stack and slope == stack[-1][0]:
            stack.pop()
            starts.pop()
        while stack:
            a, b = stack[-1]
            t = (b-intercept)/(slope-a)
            if t > starts[-1]:
                break
            stack.pop()
            starts.pop()
        starts.append(t if stack else -np.inf)
        stack.append((slope, intercept))
    a, b = np.array(stack).T
    starts = np.array(starts)

    def value(x):
        j = np.searchsorted(starts, x, side="right")-1
        return a[j]*x+b[j], a[j]
    return value


def terminal():
    return envelope([(0., 0.), (1., 0.)]), lambda x: np.maximum(0., x)


def measure(batch, continuation, x, q=None):
    lower, upper = continuation
    z = x+batch.shift
    low, slope = lower(z)
    rhs = batch.log_base+low
    if q is None:
        q = batch.proposal(rhs, slope)
    assert q.shape == (batch.n, 3) and q.min() > 0 and np.abs(q.sum(1)-1).max() < 1e-12
    q = q/q.sum(1, keepdims=True)
    ids, prob, entropy = batch.coupled(q)
    loss = np.log(q[batch.matches, batch.outcomes]).sum(axis=1)
    attained = (batch.log_base+upper(z)-loss).max()
    return (rhs-loss).max(), entropy+prob @ rhs[ids], prob @ slope[ids], attained, q

def stage(batch, continuation, tolerance=1.e-5, saved=None):
    """Refine until the new error on the lower continuation is small.

    The reported upper value propagates the previous upper curve, separately.
    Thus interpolation accuracy affects resolution, never the validity of a
    bracket. Passing saved knots bypasses optimisation.
    """
    table = {}
    if saved is None:
        stack = [(-32., 0.), (0., 32.)]
        while stack:
            left, right = stack.pop()
            for x in (left, right):
                if x not in table:
                    table[x] = measure(batch, continuation, x)
            a, c, s, _, _ = table[left]
            b, d, t, _, _ = table[right]
            gap = max(a-c, b-d)
            if gap >= tolerance:
                raise ArithmeticError(f"Unresolved knot at {left}, {right} with gap {gap}")
            # Maximum gap between a chord and two supporting lines.
            if t > s:
                dx = (c-d+t*(right-left))/(t-s)
                if 0 < dx < right-left:
                    gap = max(gap, a-c+dx*((b-a)/(right-left)-s))
            if gap > tolerance:
                mid = (left+right)/2
                stack.extend([(left, mid), (mid, right)])
    else:
        for row in saved:
            table[row[0]] = measure(batch, continuation, row[0], row[1:].reshape(batch.n, 3))
    grid = np.array(sorted(table))
    lower = envelope([(0., 0.), (1., 0.)]+[(s, v-s*x) for x, (_, v, s, _, _) in table.items()])
    ceiling = np.array([table[x][3] for x in grid])
    def upper(x):
        return np.interp(x, grid, ceiling)+np.maximum(0., x-grid[-1])
    knots = np.column_stack((grid, np.stack([table[x][-1].ravel() for x in grid])))
    return (lower, upper), knots


def bracket(pair, x=0.):
    lo, hi = pair[0](x)[0], pair[1](x)
    assert hi >= lo-1e-9
    return float(lo), float(hi)


def announce(knots, x):
    """Normalised geometric interpolation between neighbouring strategies."""
    g = knots[:, 0]
    j = np.clip(np.searchsorted(g, x), 1, len(g)-1)
    weight = np.clip((x-g[j-1])/(g[j]-g[j-1]), 0., 1.)
    logits = (1-weight)*np.log(knots[j-1, 1:])+weight*np.log(knots[j, 1:])
    z = np.exp(logits.reshape(-1, 3))
    return z/z.sum(axis=1, keepdims=True)


def board(year):
    cal, _, p = inputs()
    games = cal[cal.year == year].reset_index(drop=True)
    forecasts = p[cal.year == year, :2]
    days = [(date, part.index.to_numpy()) for date, part in games.groupby("date")]
    return games, forecasts, days


def standard(year, replay=False):
    games, forecasts, days = board(year)
    name = OUT/f"minimax_{year}.npz"
    supplied = dict(np.load(name)) if replay else {}
    values, strategy, rows = terminal(), {}, []
    for date, ix in reversed(days):
        values, knots = stage(Batch(forecasts[ix]), values, saved=supplied[date] if replay else None)
        strategy[date] = knots
        rows.append((year, date, len(ix), len(knots), *bracket(values)))
    if not replay:
        np.savez_compressed(name, **strategy)
    x = regret0 = 0.
    trace = []
    for date, ix in days:
        q = announce(strategy[date], x)
        y = games.y.to_numpy()[ix]
        old = x
        x += np.log(forecasts[ix, 1, y]/forecasts[ix, 0, y]).sum()
        regret0 += np.log(forecasts[ix, 0, y]/q[np.arange(len(q)), y]).sum()
        for i, row in zip(ix, q):
            trace.append((year, date, i, old, *row, regret0+max(0., x)))
    lo, hi = bracket(values)
    assert regret0+max(0., x) <= hi+1.e-8 and hi-lo < .0005
    print(year, lo, hi, hi-lo, name.stat().st_size, flush=True)
    return rows[::-1], trace


if __name__ == "__main__":
    import sys
    replay = "--check" in sys.argv
    records, predictions = [], []
    for year in YEARS:
        values, trace = standard(year, replay)
        records.extend(values)
        predictions.extend(trace)
    tables = [("bounds", records, ["year", "date", "batch", "knots", "lower", "upper"]),
              ("predictions", predictions, ["year", "date", "match", "lead", "home", "draw",
                                             "away", "regret_at_close"])]
    for name, rows, columns in tables:
        path = OUT/f"minimax_{name}.csv"
        result = pd.DataFrame(rows, columns=columns)
        if replay:
            pd.testing.assert_frame_equal(result, pd.read_csv(path), atol=1e-9, rtol=1e-10)
        else:
            result.to_csv(path, index=False, float_format="%.14g", lineterminator="\n")
