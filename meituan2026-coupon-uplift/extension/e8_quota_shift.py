"""Sensitivity to the distribution of the message mix in the Hillstrom study."""
from math import lcm
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

OUT = Path(__file__).resolve().parents[1] / "results/extension"
LEARNERS = ("logit", "boosting")
LISTS = ("protected", "equal")
ESTIMATES = ("model", "ipw", "dr")
RATES = (30, 50)


def curves(source):
    """Return gains by repeat, comparator, estimator and integer A quota."""
    from e6_list import SCALE, design, trials

    sums = {}
    for repeat, fold, learner, values in trials(source):
        for rate in RATES:
            key = f"{learner}_{rate}"
            k = len(values)*rate//100
            _, paths = design(values, k)
            gains = np.stack([paths["free"]-paths[c] for c in LISTS])
            gains *= (1000/len(values))/np.array([SCALE, 1, 1])
            if key not in sums:
                sums[key] = np.zeros((5, len(LISTS), len(ESTIMATES), k+1))
            sums[key][repeat] += gains.transpose(0, 2, 1)/5

    # The archived E6 report gives 21 checkpoints and a mean over every quota.
    ref = pd.read_csv(OUT/"e6_folds.csv")
    for (learner, rate), group in ref[ref.rate.isin(RATES)].groupby(["learner", "rate"]):
        means = group.groupby(["repeat", "pct_A", "policy"])[list(ESTIMATES)].mean()
        free = means.xs("free", level="policy")
        for j, name in enumerate(LISTS):
            expected = (free-means.xs(name, level="policy")).to_numpy().reshape(5, 22, 3)
            path = sums[f"{learner}_{rate}"][:, j]
            np.testing.assert_allclose(path.mean(-1), expected[:, 0], atol=1e-8, rtol=0)
            np.testing.assert_allclose(path[:, :, ::(path.shape[-1]-1)//20],
                                       expected[:, 1:].transpose(0, 2, 1), atol=1e-8, rtol=0)
    np.savez_compressed(OUT/"e8_curves.npz", **sums)


def grid(low, high):
    """Interpolate expected gains under unbiased rounding of fractional quotas."""
    a, b = len(low)-1, len(high)-1
    den = lcm(a, b)
    ticks = np.union1d(np.arange(0, den+1, den//a), np.arange(0, den+1, den//b))
    def interpolate(values):
        return np.interp(ticks, np.arange(len(values))*(den//(len(values)-1)), values)
    return ticks, den, interpolate(low), interpolate(high)


def worst_pair(left, right, q, metric):
    """Maximise left[i]+right[j]-cost(i,j) on ordered knots in linear time."""
    if metric == "tv":
        i, j = left.argmax(), right.argmax()
        k = (left+right).argmax()
        return (i, j) if left[i]+right[j]-1 > left[k]+right[k] else (k, k)

    # For i <= j the expression splits into (left[i]+q[i])+(right[j]-q[j]).
    j = (np.maximum.accumulate(left+q)+right-q).argmax()
    i = (left[:j+1]+q[:j+1]).argmax()
    v = (np.maximum.accumulate(right+q)+left-q).argmax()
    u = (right[:v+1]+q[:v+1]).argmax()
    if left[i]+right[j]-(q[j]-q[i]) >= left[v]+right[u]-(q[v]-q[u]):
        return i, j
    return v, u


def threshold(q, a, b, pairs, metric):
    """Find the cheapest coupling that makes the increase nonpositive."""
    pairs = list(pairs)
    rhs = np.array([1, .5, .5])
    while True:
        i, j = np.asarray(pairs).T
        A = np.vstack([np.ones(len(i)), q[i], q[j]])
        delta = b[j]-a[i]
        cost = (i != j).astype(float) if metric == "tv" else np.abs(q[i]-q[j])
        opt = linprog(cost, A_ub=delta[None, :], b_ub=[0], A_eq=A, b_eq=rhs,
                      options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9})
        if not opt.success:
            raise ArithmeticError(opt.message)
        c, x, y = opt.eqlin.marginals
        z = opt.ineqlin.marginals[0]
        s, t = worst_pair(x*q-z*a, y*q+z*b, q, metric)
        price = float(s != t) if metric == "tv" else abs(q[s]-q[t])
        if c+x*q[s]+y*q[t]+z*(b[t]-a[s]) <= price+1e-8:
            break
        assert (s, t) not in pairs
        pairs.append((s, t))
    assert np.max(np.abs(A@opt.x-rhs)) < 1e-8 and delta@opt.x < 1e-8
    assert z <= 0 and abs(c+(x+y)/2-opt.fun) < 1e-8
    prices = dict(cost=opt.fun, intercept=c, slope30=x, slope50=y, contrast=z)
    return prices, [(i, j, w) for (i, j), w in zip(pairs, opt.x) if w > 1e-10]


def bounds(low, high):
    ticks, den, a, b = grid(low, high)
    q = ticks/den

    def minimum(values):
        fit = linprog(values, A_eq=np.stack([np.ones_like(q), q]), b_eq=[1, .5])
        if not fit.success:
            raise ArithmeticError(fit.message)
        return fit.fun, np.flatnonzero(fit.x)

    common, shared = minimum(b-a)
    lo30, first = minimum(-a)
    lo50, second = minimum(b)
    result = dict(common_min=common, separate_min=lo30+lo50)
    points = []
    if lo30+lo50 <= 0:
        # The independent product of the separate optimisers is feasible.
        seed = [(i, j) for i in first for j in second]
        seed.extend((i, i) for i in shared if (i, i) not in seed)
        for metric in ("tv", "w1"):
            prices, support = threshold(q, a, b, seed, metric)
            result.update({f"{metric}_{k}": v for k, v in prices.items()})
            for i, j, w in support:
                points.append(dict(metric=metric, tick30=ticks[i], tick50=ticks[j],
                                   denominator=den, probability=w, gain30=a[i], gain50=b[j]))
    return result, points


def run():
    rows, witness = [], []
    with np.load(OUT/"e8_curves.npz") as data:
        for model in LEARNERS:
            arms = [data[f"{model}_{rate}"] for rate in RATES]
            for j, comparator in enumerate(LISTS):
                for k, estimate in enumerate(ESTIMATES):
                    paths = [x[:, j, k] for x in arms]
                    for rep in ("mean", 0, 1, 2, 3, 4):
                        key = dict(learner=model, fixed=comparator, estimate=estimate, repeat=rep)
                        low, high = (p.mean(0) if rep == "mean" else p[rep] for p in paths)
                        limits, support = bounds(low, high)
                        rows.append(dict(**key, uniform30=low.mean(), uniform50=high.mean(), **limits))
                        witness.extend(dict(**key, **s) for s in support)
    for name, records in [("bounds", rows), ("witness", witness)]:
        pd.DataFrame(records).to_csv(OUT/f"e8_{name}.csv", index=False,
                                      float_format="%.15g", lineterminator="\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        curves(Path(sys.argv[1]))
    run()
