"""Price candidate evaluations by contraction work as well as by call count."""
from collections import defaultdict

import pandas as pd

from allocation import OUT, SOURCE, EPS, losses

MAX_K = 8


def plan(costs, training, calls, work):
    # At a fixed number of calls, discard all states weakly dominated in work and expected loss.
    levels = {0: [(0,0.,())]}
    for j,(family,prices) in enumerate(costs.items(),1):
        new = defaultdict(list)
        curve = training[family]
        for used,front in levels.items():
            for k,c in enumerate(prices,1):
                if used+k+len(costs)-j > calls:
                    break
                for spent,loss,path in front:
                    if spent+c>work:
                        break
                    new[used+k].append((spent+c,loss+curve[k-1],path+(k,)))
        levels = {}
        for used,records in new.items():
            best = float("inf")
            efficient = []
            for spent,loss,path in sorted(records):
                if loss<best:
                    efficient.append((spent,loss,path))
                    best = loss
            levels[used] = efficient
    return min((err,ops,n,path) for n,front in levels.items() for ops,err,path in front)


def cost_table(g):
    by_family = {}
    for family,pool in g.groupby("family"):
        ordered = pool.sort_values("log_rel_proxy",ascending=False,kind="stable").iloc[:MAX_K]
        by_family[family] = list(map(int,ordered.estimated_flops.cumsum()))
    return by_family


def portfolio_cost(costs,counts):
    return sum(v[k-1] for v,k in zip(costs.values(),counts))


def compare(training,held):
    details = []
    for seed,g in held.groupby("seed"):
        costs = cost_table(g[["family","log_rel_proxy","estimated_flops"]])
        assert costs.keys()==training.keys()
        outcomes = {}
        for family,pool in g.groupby("family"):
            x = pool.sort_values("log_rel_proxy",ascending=False,kind="stable").exact
            outcomes[family] = (x.max()-x.cummax()).to_numpy()
        for rank in range(1,MAX_K+1):
            fixed = tuple(min(rank,len(v)) for v in costs.values())
            limit = portfolio_cost(costs,fixed)
            for rule in ("uniform","count_only","both"):
                if rule=="uniform":
                    counts = fixed
                else:
                    cap = limit if rule=="both" else float("inf")
                    _,work,used,counts = plan(costs,training,sum(fixed),cap)
                    assert used==sum(counts)<=sum(fixed)
                    assert portfolio_cost(costs,counts)==work<=cap
                for f,k in zip(costs,counts):
                    shortfall = outcomes[f][k-1]
                    details.append(dict(seed=seed,rank=rank,rule=rule,family=f,calls=k,
                                        estimated_flops=costs[f][k-1],regret=shortfall if shortfall>EPS else 0.,
                                        missed=shortfall>EPS,loss_over_001=shortfall>.001))
    return pd.DataFrame(details)


def training_curves():
    past = pd.concat([losses(name,MAX_K) for name in ["e9_calibrations","e10_future_maps"]])
    curve = past.groupby(["family","k"]).regret.mean().unstack()
    return {name:tuple(row) for name,row in curve.iterrows()}


if __name__ == "__main__":
    training = training_curves()
    test = pd.read_csv(SOURCE/"e11_cost_maps.csv")
    assert set(test.seed)==set(range(1237,1261)) and test.exact.notna().all()
    details = compare(training,test)
    summary = details.groupby(["rank","rule"],as_index=False).agg(
        pools=("seed","size"),calls=("calls","sum"),estimated_flops=("estimated_flops","sum"),
        mean=("regret","mean"),worst=("regret","max"),misses=("missed","sum"),large=("loss_over_001","sum"))
    assert summary.pools.eq(264).all()
    for name,table in [("cost_cases",details),("cost_summary",summary)]:
        table.to_csv(OUT/f"{name}.csv",index=False,float_format="%.14g",lineterminator="\n")
    print(summary.round(7).to_string(index=False))
