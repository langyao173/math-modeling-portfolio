"""Allocate simulator time when the only required output is a selected circuit."""
import numpy as np
import pandas as pd

from allocation import SOURCE, OUT, EPS
from reinvest import MAX_K, protected


def training():
    tables = [pd.read_csv(SOURCE/f"{name}.csv") for name in
              ("e9_calibrations","e10_future_maps","e11_cost_maps")]
    curves = {}
    for family,library in pd.concat(tables).groupby("family"):
        gaps, risk = [], []
        for _,g in library.groupby("seed"):
            g = g.sort_values("log_rel_proxy",ascending=False,kind="stable")
            proxy = g.log_rel_proxy.to_numpy()
            gaps.append(round(proxy[0]-proxy[1],12))
            delta = g.exact.max()-g.exact.cummax().to_numpy()[:MAX_K]
            risk.append(np.where(delta<=EPS,0.,delta))
        assert len(gaps)==60
        curves[family] = np.array(gaps),np.array(risk)
    return curves


def costs(times):
    # Use 12 paired calibration maps. A price is the median accumulated time
    # for a prefix, rounded to the nearest microsecond.
    assert set(times.seed)==set(range(1285,1297))
    table = times.groupby(["family","k"]).microseconds.median().unstack()
    return table.round().astype(int)


def allocate(prices, prior, gaps, rule):
    n = len(prices)
    assert list(prices.index)==list(prior)==list(gaps)
    if rule=="original":
        return (2,)*n
    work = prices.to_numpy(copy=True)
    if rule in ("skip","conditional"):
        work[:,0] = 0
    budget = int(work[:,1].sum())
    risk = []
    for family,(margin,y) in prior.items():
        mean = y.mean(axis=0)
        if rule=="conditional":
            nearest = np.argsort(np.round(abs(margin-gaps[family]),12),kind="stable")[:8]
            mean = .5*(mean + y[nearest].mean(axis=0))
        risk.append(mean)
    return protected(work,np.array(risk),1,budget)


def main():
    times = pd.read_csv(SOURCE/"e15_calibration.csv")
    details = pd.read_csv(SOURCE/"e15_decisions.csv")
    clocks = pd.read_csv(SOURCE/"e15_timings.csv")
    prices, prior = costs(times), training()
    assert set(clocks.seed)==set(range(1297,1321))
    assert len(clocks)==96 and set(clocks.rule)=={"original","mandatory","skip","conditional"}
    assert len(details)==11*len(clocks)
    for (_,rule),d in details.groupby(["seed","rule"]):
        d = d.sort_values("family")
        k = allocate(prices,prior,dict(zip(d.family,d.gap)),rule)
        assert tuple(d.k)==k
        paid = [0 if m==1 and rule in ("skip","conditional") else m for m in k]
        assert paid==list(d.calls)
        assert sum(prices.iloc[j,m-1] for j,m in enumerate(paid) if m)<=prices[2].sum()
    scores = details.groupby(["seed","rule"],as_index=False).agg(
        pools=("family","size"),calls=("calls","sum"),mean=("loss","mean"),
        worst=("loss","max"),misses=("miss","sum"))
    joined = scores.merge(clocks,on=["seed","rule"],validate="1:1")
    reference = clocks[clocks.rule=="original"].set_index("seed").total_s
    joined["ratio"] = joined.total_s/joined.seed.map(reference)
    joined["faster"] = joined.ratio<1
    summary = joined.groupby("rule",as_index=False).agg(
        pools=("pools","sum"),calls=("calls","sum"),mean=("mean","mean"),worst=("worst","max"),
        misses=("misses","sum"),median_s=("total_s","median"),max_s=("total_s","max"),
        relative=("ratio","median"),faster=("faster","sum"))
    for file,d in [("timed_scores",joined),("timed_summary",summary)]:
        d.to_csv(OUT/f"{file}.csv",index=False,lineterminator="\n",float_format="%.13g")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
