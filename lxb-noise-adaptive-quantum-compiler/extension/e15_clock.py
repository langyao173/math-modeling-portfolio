"""Measure assignment and scoring time for 11 recurring inputs, with the output circuit as the decision."""
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns
import sys

import numpy as np
import pandas as pd

from e9_calibrations import OUT, benchmarks, shuffled
from e14_library import make_roster, network_plan
from clock_budget import costs, training, allocate, MAX_K, EPS


def calibrate(circuits):
    rows = []
    for seed in range(1285,1297):
        backend = shuffled(seed)
        roster = make_roster(circuits,backend)
        for name,(pool,output) in roster.items():
            channels = {}
            start = perf_counter_ns()
            for k,(_,x) in enumerate(pool[:MAX_K],1):
                network_plan(x,backend,output).evaluate(channels)
                rows.append(dict(seed=seed,family=name,k=k,microseconds=(perf_counter_ns()-start)//1000))
        print("timing",seed,flush=True)
    return pd.DataFrame(rows)


def execute(roster, backend, prices, prior, rule):
    start = perf_counter_ns()
    gaps = {n:round(pool[0][0]-pool[1][0],12) for n,(pool,_) in roster.items()}
    counts = allocate(prices,prior,gaps,rule)
    selected = []
    for k,(name,(pool,output)) in zip(counts,roster.items(),strict=True):
        # If the requested output is a circuit and the shortlist has size one,
        # an exact probability cannot change which circuit is returned.
        calls = 0 if k==1 and rule in ("skip","conditional") else k
        channels = {}
        values = [network_plan(x,backend,output).evaluate(channels) for _,x in pool[:calls]]
        pick = int(np.argmax(values)) if calls else 0
        selected.append(dict(family=name,gap=gaps[name],k=k,calls=calls,pick=pick,
                             score=values[pick] if calls else None))
    elapsed = (perf_counter_ns()-start)/1e9
    return elapsed,selected


def main(suites):
    circuits = benchmarks(suites)
    calibration = calibrate(circuits)
    calibration.to_csv(OUT/"e15_calibration.csv",index=False,lineterminator="\n")
    prices, prior = costs(calibration),training()
    orders = list(permutations(["original","mandatory","skip","conditional"]))
    rng = np.random.default_rng(1297)
    rng.shuffle(orders)
    details, times = [], []
    for seed,order in enumerate(orders,1297):
        backend = shuffled(seed)
        start = perf_counter_ns()
        roster = make_roster(circuits,backend)
        generation = (perf_counter_ns()-start)/1e9
        decisions = {}
        for pos,rule in enumerate(order):
            elapsed,decisions[rule] = execute(roster,backend,prices,prior,rule)
            times.append(dict(seed=seed,rule=rule,position=pos,generation_s=generation,total_s=elapsed))
        # No scores outside the chosen lists are computed before the timed selections.
        full = {}
        for name,(pool,output) in roster.items():
            channels = {}
            full[name] = np.array([network_plan(x,backend,output).evaluate(channels) for _,x in pool])
        for rule,selected in decisions.items():
            for row in selected:
                scores = full[row["family"]]
                value = scores[row["pick"]]
                if row["calls"]:
                    assert abs(value-row["score"])<=EPS
                assert abs(value-scores[:row["k"]].max())<=EPS
                gap = scores.max()-value
                details.append(dict(seed=seed,rule=rule,**row,observed=value,maximum=scores.max(),
                                    loss=gap if gap>EPS else 0.,miss=gap>EPS))
        print(seed,[(x["rule"],round(x["total_s"],3)) for x in times[-4:]],flush=True)
    for name,table in [("decisions",details),("timings",times)]:
        pd.DataFrame(table).to_csv(OUT/f"e15_{name}.csv",index=False,lineterminator="\n",float_format="%.16g")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
