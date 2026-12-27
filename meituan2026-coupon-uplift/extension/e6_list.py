"""Commit a Hillstrom contact list before learning the two message quotas."""
from fractions import Fraction
from heapq import heapify, heappop, heappush
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from e5_message_mix import OUT, ROOT, best, fitted

SCALE = 10**6


def sweep(values, total):
    """Change one B slot to A at a time. Column zero holds integer uplift scores."""
    a, b = values[:, 0, 0].astype(np.int64), values[:, 1, 0].astype(np.int64)
    order = np.argsort(-b, kind="stable")
    assigned_b = np.zeros(len(a), dtype=bool)
    assigned_b[order[:total]] = True
    direct = [(b[i]-a[i], i) for i in order[:total]]
    exit_b = [(b[i], i) for i in order[:total]]
    free = [(-a[i], i) for i in order[total:]]
    for queue in (direct, exit_b, free):
        heapify(queue)
    path = np.empty((total+1, values.shape[2]))
    path[0] = values[order[:total], 1].sum(0)
    swaps = 0
    for k in range(total):
        while not assigned_b[direct[0][1]]:
            heappop(direct)
        while not assigned_b[exit_b[0][1]]:
            heappop(exit_b)
        out = exit_b[0][1]
        if free and free[0][0]+b[out] < direct[0][0]:
            enter = heappop(free)[1]
            heappush(free, (-a[out], out))
            swaps += 1
        else:
            enter = out = heappop(direct)[1]
        assigned_b[out] = False
        path[k+1] = path[k]+values[enter, 0]-values[out, 1]
    assert np.all(np.diff(path[:, 0], n=2) <= 0)
    return path, swaps


def fixed(values, ids):
    """On a locked list, quota k gives A to the first k differences."""
    ranked = np.sort(ids)
    diff = values[ranked, 0]-values[ranked, 1]
    increments = diff[np.argsort(-diff[:, 0], kind="stable")]
    return values[ranked, 1].sum(0)+np.vstack((np.zeros(diff.shape[1]), np.cumsum(increments, axis=0)))


def minimum_pool(a, b, total):
    """Minimise the union of top lists, resolving ties at both boundaries."""
    x, y = np.partition(a, -total)[-total], np.partition(b, -total)[-total]
    left, right = a > x, b > y
    for take, edge, other in [(left, a == x, right), (right, b == y, left)]:
        take[np.flatnonzero(edge & other)[:total-take.sum()]] = True
    both = np.flatnonzero((a == x) & (b == y))
    for take, edge in [(left, a == x), (right, b == y)]:
        take[both[:total-take.sum()]] = True
        take[np.flatnonzero(edge & ~take)[:total-take.sum()]] = True
    return np.flatnonzero(left | right)


def endpoints(a, b, total):
    """Solve the two extreme quotas with one random exchange, in integer units."""
    d = a-b

    def line(ids):
        return int(b[ids].sum()), int(d[ids].sum())

    left, right = best(b, total), best(a, total)
    target = int(a[right].sum()-b[left].sum())
    # Intersect two supporting lines in the weight of the all-A quota.
    while True:
        base_l, slope_l = line(left)
        base_r, slope_r = line(right)
        if slope_l == target:
            return left, left, Fraction(0), Fraction(0)
        if slope_r == target:
            return right, right, Fraction(0), Fraction(1)
        assert slope_l < target < slope_r
        weight = Fraction(base_l-base_r, slope_r-slope_l)
        p, q = weight.numerator, weight.denominator
        chosen = best(q*b+p*d, total)
        base, slope = line(chosen)
        if q*base+p*slope == q*base_l+p*slope_l:
            break
        if slope == target:
            return chosen, chosen, Fraction(0), weight
        if slope < target:
            left = chosen
        else:
            right = chosen

    # All differing entries are tied at the weighted cutoff. Walk to the
    # adjacent exchange straddling the target slope.
    keep = np.zeros(len(a), dtype=bool)
    keep[left] = True
    for i, j in zip(np.setdiff1d(left, right), np.setdiff1d(right, left)):
        next_slope = slope_l+int(d[j]-d[i])
        if next_slope >= target:
            first = np.flatnonzero(keep)
            keep[i], keep[j] = False, True
            mix = Fraction(target-slope_l, next_slope-slope_l)
            return first, np.flatnonzero(keep), mix, weight
        keep[i], keep[j] = False, True
        slope_l = next_slope
    raise AssertionError("The two lists did not bracket the target.")


def design(values, total):
    a, b = values[:, 0, 0].astype(np.int64), values[:, 1, 0].astype(np.int64)
    free, swaps = sweep(values, total)
    optimal = free[:, 0].astype(np.int64)
    assert optimal[-1] == a[best(a, total)].sum()
    pool = minimum_pool(a, b, total)
    inside, _ = sweep(values[pool], total)
    np.testing.assert_array_equal(inside[:, 0], optimal)

    left, right, mix, alpha = endpoints(a, b, total)
    plans = [fixed(values, ids) for ids in (left, right)]
    regret = [optimal-plan[:, 0].astype(np.int64) for plan in plans]
    p, q = mix.numerator, mix.denominator
    loss = (q-p)*regret[0]+p*regret[1]
    # Independent lower bound from a quota distribution supported at the endpoints.
    u, v = alpha.numerator, alpha.denominator
    score = u*a+(v-u)*b
    lower = Fraction(u*int(optimal[-1])+(v-u)*int(optimal[0])
                     -sum(int(score[i]) for i in best(score, total)), v)
    gap = Fraction(int(loss.max()), q)-lower
    # Endpoint optimality need not extend to the interior on other data.
    assert gap == 0 and loss.min() >= 0
    worst = [int(r.max()) for r in regret]
    one = int(worst[1] < worst[0])
    random = ((q-p)*plans[0]+p*plans[1])/q
    premium = min(worst)-lower
    span = int(np.ptp(a-b))
    assert 0 <= 4*premium <= span
    equal = fixed(values, best(a+b, total))
    points = dict(free=free, equal=equal, protected=random, single=plans[one])
    info = dict(swaps=swaps, shortlist=len(pool), weight_A=str(alpha), second_probability=str(mix),
                lower_ppm=str(lower), maximum_ppm=str(Fraction(int(loss.max()), q)),
                endpoint_A=float(alpha), single_extra_ppm=float(premium), span_ppm=span,
                exchange=int(p > 0 and p < q), changes=int(len(np.setdiff1d(left, right))),
                equal_worst_ppm=int((optimal-equal[:, 0]).max()),
                protected_worst_ppm=float(lower))
    return info, points


def trials(source):
    for repeat, fold, learner, mu, t, y in fitted(source):
        observed = np.eye(3)[t]
        ipw = 3*observed*y[:, None]
        dr = mu+3*observed*(y[:, None]-mu)
        values = np.stack([z[:, 1:]-z[:, [0]] for z in (mu, ipw, dr)], axis=2)
        values[:, :, 0] = np.rint(values[:, :, 0]*SCALE)
        yield repeat, fold, learner, values


def run(source):
    audit, rows = [], []
    for repeat, fold, learner, values in trials(source):
        for rate in (10, 30, 50):
            total = len(values)*rate//100
            key = dict(repeat=repeat, fold=fold, learner=learner, rate=rate)
            decision, paths = design(values, total)
            audit.append(dict(**key, persons=len(values), contacts=total, **decision))
            for label, path in paths.items():
                per = path*(1000/len(values))/np.array([SCALE, 1, 1])
                for share in [-1, *range(0, 101, 5)]:
                    estimate = per.mean(axis=0) if share == -1 else per[total*share//100]
                    rows.append(dict(**key, policy=label, pct_A=share,
                                     model=estimate[0], ipw=estimate[1], dr=estimate[2]))
        if fold == 4 and learner == "boosting":
            print("repeat", repeat, flush=True)
    checks = pd.DataFrame(audit)
    by_fold = pd.DataFrame(rows)
    by_repeat = by_fold.groupby(["repeat", "learner", "rate", "policy", "pct_A"],
                                 as_index=False)[["model", "ipw", "dr"]].mean()
    summary = by_repeat.groupby(["learner", "rate", "policy", "pct_A"], as_index=False).agg(
        model=("model", "mean"), ipw=("ipw", "mean"), dr=("dr", "mean"),
        smallest=("dr", "min"), largest=("dr", "max"))
    for name, frame in [("designs", checks), ("folds", by_fold), ("summary", summary)]:
        frame.to_csv(OUT/f"e6_{name}.csv", index=False, float_format="%.12g", lineterminator="\n")
    print(summary.query("pct_A==-1").round(4).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/"data/hillstrom.csv")
