"""Offline two-period frontier with a separate price for changing ungated scores.

The two quota thresholds are jointly chosen. The second batch is visible here,
so the result measures the value of flexibility in hindsight, not an online rule.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from e5_exception_budget import ROOT, cg

ONE = 10**12
GAP = 1000


def sweep(upper, lower, up_cost, down_cost):
    """Minimise weighted strict crossings. The smallest minimiser is 0 or a lower endpoint."""
    a,b = np.argsort(upper),np.argsort(lower)
    cut = np.unique(np.r_[0,lower[(lower>=0)&(lower<=ONE-GAP)]])
    charges = np.r_[0,up_cost[a].cumsum()][np.searchsorted(upper[a],cut,side="left")]
    charges += down_cost.sum()-np.r_[0,down_cost[b].cumsum()][np.searchsorted(lower[b],cut,side="right")]
    k = charges.argmin()
    return int(charges[k]),int(cut[k])


def first_thresholds(old, p0, p1, g0, g1, top0, top1, parent, radius):
    """First-period coordinates of the vertices of feasible threshold regions."""
    assert len(np.unique(parent)) == len(parent)
    lo = np.where(g0,old-radius,p0).clip(0,ONE)
    hi = np.where(g0,old+radius,p0).clip(0,ONE)
    high = ONE-GAP
    # Second-period endpoints are constants or t0 +/- (radius-GAP).
    constants = np.r_[0,high,np.where(top1,p1-GAP,p1)[~g1],
                      (hi[parent]+radius-GAP)[g1 & top1], (lo[parent]-radius)[g1 & ~top1]]
    shift = radius-GAP
    trials = np.unique(np.clip(np.r_[0,high,hi[top0]-GAP,lo[~top0],
                                      constants-shift,constants+shift],0,high))
    return lo, hi, trials


def child_limits(t, lo, hi, top0, top1, g1, parent, p1, radius):
    """Second-period boundaries with and without each feasible parent constraint."""
    left = np.where(top0,t+GAP,0)
    right = np.where(top0,ONE,t)
    l,h = np.maximum(left,lo),np.minimum(right,hi)
    forced = h<l
    l[forced],h[forced] = left[forced],right[forced]
    natural = np.where(top1,h[parent]+radius-GAP,l[parent]-radius)
    free = np.where(top1,right[parent]+radius-GAP,left[parent]-radius)
    natural = np.where(g1,natural,np.where(top1,p1-GAP,p1))
    return forced, natural, free


def solve(old, p0, p1, g0, g1, top0, top1, parent, radius, inside, outside):
    """Exact weighted count on the 10^-12 score grid. Each first update has at most one child."""
    lo, hi, trials = first_thresholds(old, p0, p1, g0, g1, top0, top1, parent, radius)
    w0 = np.where(g0,inside,outside)
    w1 = np.where(g1,inside,outside)
    best = None
    for t in trials:
        forced, natural, free = child_limits(t, lo, hi, top0, top1, g1, parent, p1, radius)
        first = w0[forced].sum()
        if best is not None and first >= best[0]:
            continue
        # If changing the parent costs less than breaking the child's promise,
        # split the charge into a first crossing and an incremental second crossing.
        cheap = g1 & ~forced[parent] & (w0[parent]<w1)
        discount = w1[cheap]-w0[parent][cheap]
        normal = w1.copy()
        normal[cheap] -= discount
        boundary = np.r_[natural,free[cheap]]
        cost = np.r_[normal,discount]
        above = np.r_[top1,top1[cheap]]
        second,u = sweep(boundary[above],boundary[~above],cost[above],cost[~above])
        if best is not None and first+second >= best[0]:
            continue
        missed = np.where(top1,u>natural,u<natural)
        rescue = cheap & missed & np.where(top1,u<=free,u>=free)
        move = forced.copy()
        move[parent[rescue]] = True
        lost = missed & ~rescue
        exceptions = (move & g0).sum()+(lost & g1).sum()
        changes = (move & ~g0).sum()+(lost & ~g1).sum()
        assert first+second == inside*exceptions+outside*changes
        best = (int(first+second),int(exceptions),int(changes))
    return best


def batches(meta,edges,model,quotas=None):
    first,second = [edges[edges.phase_after==j].sort_values("row_after") for j in [0,1]]
    raw = meta[model].to_numpy()
    def ticks(ids):
        assert np.isfinite(raw[ids]).all()
        return np.rint(raw[ids]*ONE).astype(np.int64)
    def top(ids,k):
        order = cg.order(raw[ids],meta.iloc[ids].row_id.to_numpy())
        mask = np.zeros(len(ids),bool)
        mask[order[:k]] = True
        return mask
    i,j = first.row_after.to_numpy(int),second.row_after.to_numpy(int)
    parent = pd.Index(i).get_indexer(second.row_before)
    assert (parent>=0).all()
    if quotas is None:
        assert meta.fold.eq(0).all()
        quotas = [int(np.ceil(.1*len(ids))) for ids in (i,j)]
    else:
        assert meta.fold.iloc[np.r_[i,j,first.row_before.to_numpy(int)]].nunique()==1
    return (ticks(first.row_before.to_numpy(int)),ticks(i),ticks(j),first.seven_05.to_numpy(bool),
            second.seven_05.to_numpy(bool),top(i,quotas[0]),top(j,quotas[1]),parent)


def main(folder):
    meta = pd.read_parquet(folder/"predictions.parquet")
    edges = pd.read_parquet(folder/"edges.parquet")
    priority = len(edges)+1
    rows = []
    for model in ["base_reference","strong_S"]:
        inputs = batches(meta,edges,model)
        for inside,outside in [(1,priority),(5,1),(10,1),(20,1),(50,1),(100,1),(priority,1)]:
            bound,exceptions,changes = solve(*inputs,ONE//100,inside,outside)
            rows.append(dict(model=model,broken_weight=inside,edit_weight=outside,
                             exceptions=exceptions,ungated_changes=changes,objective=bound))
            print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(ROOT/"results/extension/e7_two_periods.csv",index=False,lineterminator="\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
