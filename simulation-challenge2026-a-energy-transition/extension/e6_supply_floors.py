"""Compare fixed priorities and priorities conditional on a known scenario and construction lag."""
from itertools import product
import json

import numpy as np
import pandas as pd

from e3_pipeline_recalibration import SM, OUT, model, frozen, throughput
from e5_robust_priorities import KEYS, RULE, samples, simulate

SETTINGS = RULE+["fuel","coal","gas"]
MEASURES = ["power_shortage","fuel_shortage","cumulative_net_mt","unserved_twh","residual_mt","spending_tn"]
BASE = (1.,)*6


def candidates():
    joint = [p+(1.,1.) for p in product((.75,1.,1.25),(1.,1.25,1.5,1.75,2.),(1.,1.5),(1.,1.25,1.5,1.75,2.))]
    thermal = product((1.,1.25),(1.,1.5,2.),(1.,),(1.,1.25,1.5),(.5,1.,1.5),(.5,1.,1.5))
    return sorted(set(joint).union(thermal))


def changes(panel):
    ref = panel[(panel[SETTINGS]==BASE).all(axis=1)].set_index(KEYS)[MEASURES]
    x = panel.join(ref,on=KEYS,rsuffix="_reference")
    x[MEASURES] -= x[[k+"_reference" for k in MEASURES]].to_numpy()
    assert x[MEASURES].notna().all().all()
    return x[KEYS+SETTINGS+MEASURES]


def select(delta):
    ranking = delta.groupby(SETTINGS,as_index=False).agg(electricity=("power_shortage","max"),
        fuel_gap=("fuel_shortage","max"),spend=("spending_tn","max"),
        worst=("cumulative_net_mt","max"),average=("cumulative_net_mt","mean"))
    allowed = ranking[(ranking.electricity<=1e-6) & (ranking.fuel_gap<=1e-6) & (ranking.spend<=1e-8)]
    best = allowed.sort_values(["worst","average",*SETTINGS]).iloc[0]
    return dict(best,eligible=len(allowed))


def main():
    data = model.load_data(SM)
    protocol = json.loads((SM / "config/v6_annual_experiments.json").read_text("utf-8"))
    params = model.calibrate(data, protocol["calibration_end"])
    bench = json.loads((SM / "data/benchmarks_2025.json").read_text("utf-8"))
    _, _, k, *_ = frozen._observations(data, 2024)
    prior, updated = [throughput(k, tag, bench) for tag in ("native","observed 2025")]

    def evaluate(case, rules):
        increments = prior + np.asarray(case[1:3])*(updated-prior)
        return list(simulate(data, params, bench, increments, case, rules))

    rows = []
    for case, _ in samples():
        if set(case[1:3]) <= {0.,1.}:
            rows.extend(evaluate(case, candidates()))
            print(case,len(rows),flush=True)
    training = changes(pd.DataFrame(rows))
    common = select(training)
    choices = [dict(scenario="common",lag=0.,**common)]
    for (scenario,lag), case in training.groupby(["scenario","lag"]):
        choices.append(dict(scenario=scenario,lag=lag,**select(case)))
    selected = pd.DataFrame(choices)
    print(selected.to_string(index=False),flush=True)
    indices = selected.set_index(["scenario","lag"])[SETTINGS]
    results = []
    for case, _ in samples():
        known = tuple(indices.loc[case[0],case[3]])
        fixed = tuple(indices.loc["common",0.])
        frame = pd.DataFrame(evaluate(case,sorted(set([BASE,known,fixed]))))
        diff = changes(frame)
        for rule, cfg in [("conditional",known),("common",fixed)]:
            row = diff[(diff[SETTINGS]==cfg).all(axis=1)].iloc[0].to_dict()
            results.append(dict(rule=rule,corner=set(case[1:3])<={0.,1.},**row))
    for name, table in [("corners",training),("priorities",selected),("differences",pd.DataFrame(results))]:
        table.to_csv(OUT / f"e6_{name}.csv",index=False,float_format="%.13g",lineterminator="\n")


if __name__ == "__main__":
    main()
