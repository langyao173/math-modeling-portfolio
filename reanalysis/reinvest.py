"""Protect each existing shortlist and reinvest cheaper contraction plans."""
import numpy as np
import pandas as pd

from allocation import EPS, OUT, SOURCE, losses
from allocation_cost import MAX_K


def protected(work, risk, minimum, cap):
    """Minimum expected shortfall at a fixed work cap, with protected prefix lengths."""
    states = [(0, 0., ())]
    for costs, curve in zip(work, risk, strict=True):
        paths = [(used+int(costs[k-1]), loss+curve[k-1], chosen+(k,))
                 for used, loss, chosen in states for k in range(minimum, MAX_K+1)
                 if used+costs[k-1] <= cap]
        states = []
        best = float("inf")
        for used, loss, chosen in sorted(paths):
            if loss < best:
                states.append((used, loss, chosen))
                best = loss
    return min(states, key=lambda row: (row[1], row[0], row[2]))[2]


def cost_profile(name):
    frame = pd.read_csv(SOURCE/f"{name}.csv")
    assert frame.absolute_error.max() < EPS
    frame["planned"] = np.minimum(frame.estimated_flops, frame.original_flops)
    frame["cheaper"] = frame.estimated_flops < frame.original_flops
    frame["dearer"] = frame.estimated_flops > frame.original_flops
    return frame


def compare(train, frame):
    results = []
    for seed, g in frame.groupby("seed"):
        rows = g.sort_values(["family", "log_rel_proxy"], ascending=[True,False], kind="stable")
        groups = list(rows.groupby("family"))
        families = [name for name, _ in groups]
        assert families == list(train.index)
        before, after = [np.array([pool[col].to_numpy()[:MAX_K].cumsum() for _,pool in groups])
                         for col in ("original_flops","planned")]
        for r in range(1, MAX_K+1):
            allowance = before[:,r-1]
            cap = int(allowance.sum())
            fixed = np.full(len(groups), r)
            local = (after <= allowance[:,None]).sum(axis=1)
            pooled = protected(after, train.to_numpy(), r, cap)
            for rule, choice, costs in [("original",fixed,before), ("compact",fixed,after),
                                        ("local",local,after), ("pooled",pooled,after)]:
                prices = costs[np.arange(len(groups)),np.asarray(choice)-1]
                assert prices.sum() <= cap and min(choice) >= r
                for (name, pool), k, price in zip(groups, choice, prices):
                    loss = pool.exact.max()-pool.exact.iloc[:k].max()
                    results.append(dict(seed=seed, rank=r, rule=rule, family=name, calls=k,
                                        flops=price, allowance=cap, regret=loss if loss>EPS else 0.,
                                        missed=loss>EPS, large=loss>.001))
    return pd.DataFrame(results)


def main():
    e12 = cost_profile("e12_paired")
    e13 = cost_profile("e13_frontier")
    assert set(e12.seed)==set(range(1237,1261)) and set(e13.seed)==set(range(1261,1285))
    profiles = pd.concat([e12.assign(panel="E12"),e13.assign(panel="E13")]).groupby(
        ["panel","family"],as_index=False).agg(
            candidates=("seed","size"), cheaper=("cheaper","sum"),dearer=("dearer","sum"),
            original=("original_flops","sum"),factored=("estimated_flops","sum"),
            planned=("planned","sum"),error=("absolute_error","max"))
    train = pd.concat([losses(name, MAX_K) for name in
                       ("e9_calibrations","e10_future_maps","e11_cost_maps")])
    assert train.seed.max() < e13.seed.min()
    curves = train.groupby(["family","k"]).regret.mean().unstack()
    details = compare(curves, e13)
    summary = details.groupby(["rank","rule"],as_index=False).agg(
        pools=("seed","size"), calls=("calls","sum"),flops=("flops","sum"),
        mean=("regret","mean"), worst=("regret","max"), misses=("missed","sum"),large=("large","sum"))
    assert summary.pools.eq(264).all()
    for name, table in [("factor_profile",profiles), ("reinvest_cases",details), ("reinvest",summary)]:
        table.to_csv(OUT/f"{name}.csv",index=False,float_format="%.14g",lineterminator="\n")
    print(profiles[profiles.panel=="E12"].to_string(index=False))
    print(summary[summary["rank"]<=4].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
