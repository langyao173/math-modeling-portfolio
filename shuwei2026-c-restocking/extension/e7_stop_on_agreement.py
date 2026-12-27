"""Average a sequential policy trial over every possible order of the first three seeds."""
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

from e6_policy_pilot import NAMES, OUT, hedge


def evaluate(x):
    n, d = x.shape
    w = x.argmax(axis=1)
    total = x.sum(axis=0)
    a, b = np.triu_indices(n,1)
    best2 = (x[a]+x[b]).argmax(axis=1)
    v2 = (total[best2]-x[a,best2]-x[b,best2])/(n-2)
    done = w[a] == w[b]
    # Agreeing pairs have the same choice for their sum, including first-index ties.
    assert (best2[done]==w[a[done]]).all()
    v3 = extra = 0.
    extensions = 0
    for i in range(n-2):
        j,k = np.triu_indices(n-i-1,1)
        j,k = j+i+1,k+i+1
        sums = x[i]+x[j]+x[k]
        best3 = sums.argmax(axis=1)
        scores = (total[best3]-sums[np.arange(len(j)),best3])/(n-3)
        # Each triple admits three equally likely first pairs. If a pair disagrees,
        # taking the third observation always gives this same terminal decision.
        count = (w[i]!=w[j]).astype(int) + (w[i]!=w[k]) + (w[j]!=w[k])
        extensions += count.sum()
        extra += (scores*count).sum()
        v3 += scores.sum()
    assert extensions == (~done).sum()*(n-2)
    adaptive = v2[done].sum()/comb(n,2) + extra/(3*comb(n,3))
    for rule,seed_count,value in [("two",2,v2.mean()),("three",3,v3/comb(n,3)),
                                  ("agreement",3-done.mean(),adaptive)]:
        yield dict(rule=rule,simulations=3*d*seed_count,utility=value,stop_probability=done.mean())


def cases():
    for split in ["validation","test"]:
        df = pd.read_csv(OUT/f"e1_trials_{split}.csv.gz")
        for (alpha,beta),g in df[df.policy.isin(NAMES)].groupby(["alpha","beta"]):
            assert g.groupby(["policy","seed"]).case_id.nunique().eq(3).all()
            y = g.groupby(["seed","policy"]).utility.mean().unstack()[NAMES].to_numpy()
            assert y.shape==(300,len(NAMES)) and np.isfinite(y).all()
            yield dict(split=split,alpha=alpha,beta=beta),y


if __name__ == "__main__":
    data = list(cases())
    mean = np.stack([x.mean(axis=0) for _,x in data])
    mix,dual,bound = hedge(mean)
    rows = []
    subsets = [*combinations(range(3),2),(0,1,2),(0,1,2,3)]
    for j,(meta,y) in enumerate(data):
        best = mean[j].max()
        rows.append(dict(**meta,subset="lottery",rule="fixed",simulations=0.,
                         utility=mean[j]@mix,regret=best-mean[j]@mix,
                         dual=dual[j],**dict(zip(NAMES,mix))))
        for ids in subsets:
            subset = "+".join(NAMES[i] for i in ids)
            for row in evaluate(y[:,ids]):
                rows.append(dict(**meta,subset=subset,**row,regret=best-row["utility"]))
        print(meta,flush=True)
    records = pd.DataFrame(rows)
    summary = records.groupby(["subset","rule"],as_index=False).agg(
        mean_calls=("simulations","mean"),max_mean_calls=("simulations","max"),
        average_regret=("regret","mean"),worst_regret=("regret","max"))
    for name,frame in [("details",records),("summary",summary)]:
        frame.to_csv(OUT/f"e7_{name}.csv",index=False,float_format="%.13g",lineterminator="\n")
    print(summary.sort_values("worst_regret").round(6).to_string(index=False))
