"""A short list of active prices solves a contact lock for a quota interval."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from e6_list import SCALE, OUT, ROOT, design, fixed, trials


def lottery(scores, total, oracle, low, high):
    """Minimise worst expected regret for integer quotas from low through high."""
    a, b = scores.T
    order = np.argsort(b-a, kind="stable")
    prices = (a-b)[order]
    slopes = np.diff(oracle)
    k = np.searchsorted(-slopes, -prices).clip(low, high)
    target = oracle[k]-k*prices
    used = np.unique([0, len(a)-1, np.argmin(abs(prices-slopes[low])),
                      np.argmin(abs(prices-slopes[high-1]))]).tolist()
    while True:
        p = prices[used]
        values = np.maximum(a[None, :]-p[:, None], b)
        res = linprog(np.r_[np.zeros(len(a)), 1.],
                      A_ub=-np.column_stack((values, np.ones(len(p)))), b_ub=-target[used],
                      A_eq=np.r_[np.ones(len(a)), 0.][None, :], b_eq=total,
                      bounds=[(0., 1.)]*len(a)+[(None, None)], method="highs-ds",
                      options={"primal_feasibility_tolerance": 1e-9,
                               "dual_feasibility_tolerance": 1e-9})
        if not res.success:
            raise RuntimeError(res.message)
        x = np.clip(res.x[:-1], 0., 1.)
        assert abs(x.sum()-total) < 1e-6
        # Restore the total after solver rounding at the most interior coordinate.
        mid = np.argmax(np.minimum(x, 1-x))
        x[mid] += total-x.sum()
        assert x.min() >= -1e-9 and x.max() <= 1+1e-9
        dual = np.maximum(-res.ineqlin.marginals, 0.)
        dual /= dual.sum()
        combined = dual@values
        lower = dual@target[used]-np.partition(combined, -total)[-total:].sum()
        y = x[order]
        loss = target-(x@b+np.cumsum(y*prices)-prices*np.cumsum(y))
        upper = np.max(loss)
        if upper-lower <= 1e-6:
            return x, lower, upper, p, dual
        # Add the most violated price for the full interval and for each end.
        candidates = [loss.argmax()]
        for end in (low, high):
            candidates.append((loss+oracle[end]-end*prices-target).argmax())
        add = sorted(set(candidates)-set(used))
        assert add
        used.extend(add)


def support(scores, x):
    """All positive-probability lists from a single uniform offset."""
    order = np.argsort(scores[:, 1]-scores[:, 0], kind="stable")
    total = round(x.sum())
    # Round cumulative sums to billionths so integer slots share a single
    # breakpoint. Compare the realised objective with the unrounded bound below.
    scale = 10**9
    edges = np.rint(np.cumsum(x[order])*scale).astype(np.int64)
    cuts = np.unique(np.r_[0, scale, edges % scale])
    for l, r in zip(cuts[:-1], cuts[1:]):
        accepted = np.diff((np.r_[0, edges]+scale-1-l)//scale)
        ids = order[accepted > 0]
        assert len(ids) == total
        yield (r-l)/scale, ids


def optimise(values, oracle, total, low, high):
    scores = values[:, :, 0]/SCALE
    v = oracle[:, 0]/SCALE
    x, lower, upper, prices, weights = lottery(scores, total, v, low, high)
    keep = slice(low, high+1)
    mean = np.zeros_like(oracle)
    max_risk, best_risk, count = 0., np.inf, 0
    for prob, ids in support(scores, x):
        plan = fixed(values, ids)
        mean += prob*plan
        risk = np.max(v[keep]-plan[keep, 0]/SCALE)
        best_risk = min(best_risk, risk)
        max_risk += prob*risk
        count += 1
    measured = np.max(v[keep]-mean[keep, 0]/SCALE)
    assert abs(measured-upper) < 1e-6 and lower-1e-6 <= measured <= lower+1e-6
    diff = scores[:, 0]-scores[:, 1]
    order = np.argsort(-diff, kind="stable")
    parts = np.cumsum(x[order])[:-1] % 1.
    allowance = -np.diff(diff[order])@(parts*(1-parts))
    assert best_risk <= max_risk+1e-7 and max_risk <= upper+allowance+1e-7
    return dict(lower=lower, upper=measured, visible=max_risk, single=best_risk,
                bound=allowance, lists=count, cuts=len(prices),
                active=int((weights > 1e-7).sum())), mean


def run(source):
    rows = []
    for repeat, fold, learner, values in trials(source):
        total = 30*len(values)//100
        _, paths = design(values, total)
        free, equal, outer = paths["free"], paths["equal"], paths["protected"]
        for pct in (25, 40):
            low = total*pct//100
            high = total-low
            s = slice(low, high+1)
            info, lock = optimise(values, free, total, low, high)
            row = dict(repeat=repeat, fold=fold, learner=learner, minimum_A=pct,
                       maximum_A=100-pct, quotas=high-low+1, persons=len(values), **info)
            for name, plan in [("free", free), ("equal", equal), ("outer", outer), ("protected", lock)]:
                average = plan[s].mean(0)*1000/len(values)
                row[name+"_dr"] = average[2]
                row[name+"_ipw"] = average[1]
                row[name+"_model"] = average[0]/SCALE
                row[name+"_regret"] = (free[s, 0]-plan[s, 0]).max()/SCALE*1000/len(values)
            rows.append(row)
        if fold == 4 and learner == "boosting":
            print("repeat", repeat, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"e7_bands.csv", index=False, float_format="%.12g", lineterminator="\n")
    print(frame.groupby(["learner", "minimum_A"])[["protected_regret", "equal_regret",
          "free_dr", "equal_dr", "protected_dr", "lists", "active"]].mean().round(5).to_string())


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/"data/hillstrom.csv")
