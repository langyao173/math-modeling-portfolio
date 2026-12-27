"""Value of paired pilot simulations before choosing a restocking rule."""
from pathlib import Path
from math import comb

import numpy as np
import pandas as pd
from scipy.optimize import linprog

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "extension"
NAMES = ["FROZEN","RO-bma-static","RO-feat-static","RO-feat-learn","EDD-median"]


def hedge(y):
    # A static lottery selected before observing any utility in the evaluation pool.
    delta = y.max(axis=1, keepdims=True)-y
    m, n = delta.shape
    lp = linprog(np.r_[np.zeros(n),1.], np.c_[delta,-np.ones(m)], np.zeros(m),
                 [np.r_[np.ones(n),0.]], [1.], method="highs")
    if not lp.success:
        raise ValueError(lp.message)
    mix = lp.x[:n]
    witness = -lp.ineqlin.marginals
    np.testing.assert_allclose([mix.sum(),witness.sum()], 1.)
    np.testing.assert_allclose([max(delta@mix),min(witness@delta)],lp.fun,atol=1e-10)
    return mix, witness, lp.fun


def pilot(y, k, ids):
    """Average disjoint evaluation utility over every unordered set of k pilot seeds."""
    n = len(y)
    totals = y.sum(axis=0)
    count = np.zeros(len(NAMES),dtype=np.int64)
    value = 0.
    for first in range(n-k+1):
        sums = y[first][None,:]
        if k == 2:
            sums = sums+y[first+1:]
        elif k == 3:
            i,j = np.triu_indices(n-first-1,1)
            sums = sums+y[i+first+1]+y[j+first+1]
        chosen = np.asarray(ids)[sums[:,ids].argmax(axis=1)]
        value += (totals[chosen]-sums[np.arange(len(sums)),chosen]).sum()/(n-k)
        count += np.bincount(chosen, minlength=len(count))
    assert count.sum() == comb(n,k)
    return value/count.sum(), count/count.sum()


def inputs():
    designs = pd.read_csv(RESULTS / "p3_pooltransfer_pools.csv")
    columns = ["U_"+name.replace("FROZEN","RO-family-static") for name in NAMES]
    pools = designs[columns].to_numpy()
    assert pools.shape == (60,5)
    results = {}
    for split in ("validation","test"):
        raw = pd.read_csv(OUT / f"e1_trials_{split}.csv.gz")
        sample = raw[(raw.alpha==1)&(raw.beta==.5)&raw.policy.isin(NAMES)]
        assert not sample.duplicated(["seed","policy","case_id"]).any()
        assert sample.groupby(["seed","policy"]).case_id.nunique().eq(3).all()
        y = sample.groupby(["seed","policy"]).utility.mean().unstack()[NAMES]
        assert y.shape == (300,5) and y.notna().all().all()
        results[split] = y.to_numpy()
    return pools, results


def main():
    pools, runs = inputs()
    mix, dual, bound = hedge(pools)
    # This uses both measured pools retrospectively. It is a comparison bound only.
    means = np.stack([y.mean(axis=0) for y in runs.values()])
    oracle, witness, floor = hedge(means)
    print("60-pool minimax",mix,bound,"retrospective two-pool minimax",oracle,witness,floor)
    records = []
    support = pd.DataFrame({"pool_row":np.arange(len(pools)),"dual":dual,
                            "regret":pools.max(axis=1)-pools@mix})
    for split,y in runs.items():
        def add(label,k,simulations,value,prob):
            records.append(dict(split=split,rule=label,pilot_seeds=k,simulations=simulations,
                combinations=comb(len(y),k),utility=value,regret=max(y.mean(axis=0))-value,
                **dict(zip(NAMES,prob))))
        for name, weights in zip(NAMES+[ "training_minimax","retrospective_minimax"],
                                 [*np.eye(len(NAMES)),mix,oracle]):
            add(name,0,0,y.mean(axis=0)@weights,weights)
        for k in [1,2,3]:
            for name, subset in [("static_pair",[0,2]),("rollouts",[0,1,2,3]),("all_five",list(range(5)))]:
                value, prob = pilot(y,k,subset)
                add(name,k,3*k*len(subset),value,prob)
    detail = pd.DataFrame(records)
    metrics = detail.groupby(["rule","pilot_seeds","simulations"],as_index=False).agg(
        mean_utility=("utility","mean"),worst_regret=("regret","max"))
    for name, table in [("detail",detail),("summary",metrics),("witness",support)]:
        table.to_csv(OUT / f"e6_{name}.csv", index=False, float_format="%.13g", lineterminator="\n")
    print(metrics.sort_values(["simulations","worst_regret"]).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
