"""Assign a shared simulation budget across a recurring library of circuits."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
SOURCE = OUT.parents[1] / "lxb-noise-adaptive-quantum-compiler/results/extension"
LIMIT = 10
EPS = 1e-10


def losses(name,limit):
    pools = pd.read_csv(SOURCE / (name+".csv"))
    rows = []
    for (seed,family),g in pools.groupby(["seed","family"]):
        sorted_g = g.sort_values("log_rel_proxy",ascending=False,kind="stable")
        assert len(g) >= limit
        regret = g.exact.max()-sorted_g.exact.cummax().to_numpy()[:limit]
        flops = sorted_g.estimated_flops.cumsum().to_numpy()
        for k,loss in enumerate(regret,1):
            rows.append(dict(seed=seed,family=family,k=k,estimated_flops=flops[k-1],
                             regret=loss if loss>EPS else 0.,miss=loss>EPS))
    return pd.DataFrame(rows)


def allocate(costs,budget):
    """Minimise a sum of prefix losses. Break exact ties by the sum of squared allocations."""
    dp = {0:(0.,0,())}
    for f in costs.index:
        pool = {}
        for prev,(loss,squares,path) in dp.items():
            for k,penalty in costs.loc[f].items():
                j = prev+k
                if j > budget:
                    continue
                candidate = loss+penalty, squares+k*k, path+(k,)
                if j not in pool or candidate < pool[j]:
                    pool[j] = candidate
        dp = pool
    return dp[budget][2]


def design(training):
    curves = training.groupby(["family","k"])[["regret","miss"]].mean()
    families = curves.index.levels[0]
    rows = []
    for uniform in [1,2,3,4,5,6,7,8]:
        budget = len(families)*uniform
        rules = {"uniform": (uniform,)*len(families)}
        for metric in ("regret","miss"):
            rules[metric] = allocate(curves[metric].unstack(),budget)
        for rule,counts in rules.items():
            assert sum(counts)==budget
            rows.extend(dict(budget=budget,rule=rule,family=f,k=k) for f,k in zip(families,counts))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    training = losses("e9_calibrations",LIMIT)
    allocation = design(training)
    allocation.to_csv(OUT/"library_allocations.csv",index=False,lineterminator="\n")
    if not (SOURCE/"e10_future_maps.csv").exists():
        raise SystemExit("Allocation saved. Run the independent maps in e9_calibrations.py SUITES test.")
    later = losses("e10_future_maps",allocation.k.max())
    assert training.seed.max() < later.seed.min() and set(later.family)==set(training.family)
    scores = allocation.merge(later,on=["family","k"])
    usage = scores.groupby(["budget","rule","seed"],as_index=False).k.sum()
    assert usage.k.eq(usage.budget).all()
    assert len(scores) == 24*len(allocation)
    totals = scores.groupby(["budget","rule"],as_index=False).agg(
        pools=("seed","size"),calls=("k","sum"),estimated_flops=("estimated_flops","sum"),
        misses=("miss","sum"),mean=("regret","mean"),worst=("regret","max"))
    for name,tab in [("scores",scores),("summary",totals)]:
        tab.to_csv(OUT/f"library_{name}.csv",index=False,float_format="%.14g",lineterminator="\n")
    print(totals.round(7).to_string(index=False))
