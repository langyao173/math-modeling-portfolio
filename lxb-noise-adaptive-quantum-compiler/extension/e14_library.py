"""Price and execute complete shortlists before looking at any of their scores."""
from itertools import permutations
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from e9_calibrations import C, ROOT, OUT, benchmarks, shuffled, candidate_pool, make_compiler
from channel_network import network_plan, price_plans

sys.path.insert(0, str(ROOT.parent/"reanalysis"))
from allocation import EPS, losses
from reinvest import MAX_K, protected


def choose(roster, backend, trained, policy):
    """Prepare plans with only gate, topology, measurement and noise information."""
    plans = {}
    cap = 0
    for name,(pool,rule) in roster.items():
        options = []
        for j,(_,circuit) in enumerate(pool[:MAX_K if policy=="pooled" else 2]):
            if policy=="original":
                plan = network_plan(circuit,backend,rule)
                price = plan.flops
            else:
                price,plan = price_plans(circuit,backend,rule)
            if j<2:
                cap += price
            options.append(plan)
        plans[name] = options
    if policy=="pooled":
        work = np.array([np.cumsum([p.flops for p in plans[name]]) for name in roster])
        counts = protected(work,trained,2,cap)
        plans = {name:plans[name][:k] for name,k in zip(roster,counts,strict=True)}
    assert sum(p.flops for options in plans.values() for p in options)<=cap
    return plans


def timed(roster, backend, trained, policy):
    start = perf_counter()
    plans = choose(roster,backend,trained,policy)
    split = perf_counter()
    channels = {}
    scores = {name:[plan.evaluate(channels) for plan in options] for name,options in plans.items()}
    end = perf_counter()
    cost = dict(planning_s=split-start,evaluation_s=end-split,total_s=end-start,
                calls=sum(map(len,scores.values())),flops=sum(x.flops for s in plans.values() for x in s))
    return cost, scores


def make_roster(circuits, backend):
    roster = {}
    for b in circuits:
        candidates = candidate_pool(make_compiler(), b.circuit, backend, seed=7)
        pairs = [(C._candidate_score(c.circuit,backend),c.circuit) for c in candidates]
        roster[b.name] = sorted(pairs,key=lambda x:-x[0]),b.expected_output_rule
    return roster


def main(suites):
    circuits = benchmarks(suites)
    past = pd.concat([losses(k,MAX_K) for k in ["e9_calibrations","e10_future_maps","e11_cost_maps"]])
    train = past.groupby(["family","k"]).regret.mean().unstack()
    orders = list(permutations(["original","compact","pooled"]))
    results, detailed = [], []
    for j,seed in enumerate(range(1285,1297)):
        backend = shuffled(seed)
        start = perf_counter()
        roster = make_roster(circuits, backend)
        generated = perf_counter()-start
        assert list(roster)==list(train.index)
        outcomes = {}
        for pos,policy in enumerate(orders[j%len(orders)]):
            cost,scores = timed(roster,backend,train.to_numpy(),policy)
            outcomes[policy] = dict(position=pos,**cost),scores
        # Score the complete pools only after all timed decisions are final.
        channels = {}
        full = {name:np.array([network_plan(x,backend,rule).evaluate(channels) for _,x in pool])
                for name,(pool,rule) in roster.items()}
        for policy,(times,scores) in outcomes.items():
            losses_by_input = []
            for name,values in scores.items():
                reference = full[name]
                np.testing.assert_allclose(reference[:len(values)],values,atol=EPS,rtol=0)
                loss = reference.max()-max(values)
                losses_by_input.append(loss if loss>EPS else 0.)
                detailed.append(dict(seed=seed,policy=policy,family=name,candidates=len(reference),
                                     calls=len(values),best=reference.max(),chosen=max(values),loss=losses_by_input[-1]))
            results.append(dict(seed=seed,policy=policy,generation_s=generated,**times,
                                mean=np.mean(losses_by_input),worst=max(losses_by_input),
                                misses=np.count_nonzero(losses_by_input)))
        print(seed,[(r["policy"],round(r["total_s"],3),r["calls"],r["misses"]) for r in results[-3:]],flush=True)
    for name,table in [("time",results),("circuits",detailed)]:
        pd.DataFrame(table).to_csv(OUT/f"e14_{name}.csv",index=False,lineterminator="\n",float_format="%.13g")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
