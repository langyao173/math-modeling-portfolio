"""Full two-period Pareto curve, including points missed by all price sweeps."""
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from e7_two_periods import ROOT, ONE, GAP, batches, child_limits, first_thresholds, solve


def violations(cuts, endpoints, selected, subset):
    upper = np.sort(endpoints[subset & selected])
    lower = np.sort(endpoints[subset & ~selected])
    return (np.searchsorted(upper, cuts, side="left") + len(lower)
            - np.searchsorted(lower, cuts, side="right"))


def frontier(old, p0, p1, g0, g1, top0, top1, parent, radius):
    inputs = old, p0, p1, g0, g1, top0, top1, parent, radius
    lo, hi, trials = first_thresholds(*inputs)
    # No nondominated point incurs more exceptions than the minimum-edit optimum.
    infinity = len(p0) + len(p1) + 1
    _, cap, min_edits = solve(*inputs, 1, infinity)
    best = np.full(cap+1, infinity, dtype=int)
    best[cap] = min_edits
    for t in trials:
        forced, natural, free = child_limits(t, lo, hi, top0, top1, g1, parent, p1, radius)
        exceptions, edits = (forced & g0).sum(), (forced & ~g0).sum()
        if exceptions > cap:
            continue
        # Each such parent can pay one extra edit to prevent one gated violation.
        eligible = g1 & ~g0[parent] & ~forced[parent]
        cuts = np.unique(np.clip(np.r_[0, natural[~top1], free[eligible & ~top1]], 0, ONE-GAP))
        unassisted = exceptions + violations(cuts, natural, top1, g1)
        assisted = unassisted - violations(cuts, natural, top1, eligible) + violations(cuts, free, top1, eligible)
        assert (assisted <= unassisted).all()
        keep = assisted <= cap
        if not keep.any():
            continue
        cost = edits + violations(cuts[keep], natural, top1, ~g1)
        k = np.arange(assisted[keep].min(), cap+1)
        # If at most k exceptions may remain, pay the smallest sufficient rescue count.
        needed = np.maximum(0, unassisted[keep, None]-k)
        values = np.where(assisted[keep, None] <= k, cost[:, None]+needed, infinity)
        best[k] = np.minimum(best[k], values.min(axis=0))
    result = []
    low = infinity
    for exceptions, changes in enumerate(best):
        if changes < low:
            low = int(changes)
            result.append((exceptions, low))
    return result


def support(curve, exceptions, edits):
    """Closed prices lambda >= 0 for which edits + lambda*exceptions is minimal."""
    lo = max([Fraction(0)] + [Fraction(edits-u, e-exceptions) for e, u in curve if e > exceptions])
    hi = min((Fraction(u-edits, exceptions-e) for e, u in curve if e < exceptions), default=None)
    if hi is not None and hi < lo:
        return "unsupported", "", ""
    return ("tie only" if hi == lo else "interval"), str(lo), "infinity" if hi is None else str(hi)


def main(folder):
    meta = pd.read_parquet(folder/"predictions.parquet")
    edges = pd.read_parquet(folder/"edges.parquet")
    rows = []
    for model in ("base_reference", "strong_S"):
        curve = frontier(*batches(meta, edges, model), ONE//100)
        for e, u in curve:
            status, low, high = support(curve, e, u)
            rows.append(dict(model=model, exceptions=e, ungated_changes=u, status=status,
                             price_from=low, price_to=high))
    table = pd.DataFrame(rows)
    table.to_csv(ROOT/"results/extension/e8_frontier.csv", index=False, lineterminator="\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
