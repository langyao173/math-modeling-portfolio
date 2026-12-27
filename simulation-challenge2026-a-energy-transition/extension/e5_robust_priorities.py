"""Investment priorities when a pipeline observation leaves investors' expectations unidentified."""
from itertools import product
import json

import numpy as np
import pandas as pd

from e3_pipeline_recalibration import (SM, OUT, model, frozen, enrich, patched_init, ORIGINAL_INIT,
                                       WIND, SOLAR, throughput)

REFERENCE = (1.,1.,1.)
CHOICES = list(product((.75,1.,1.25), (1.,1.5,2.,3.), (1.,1.5,2.,3.)))
KEYS = ["scenario","wind_persistence","solar_persistence","lag"]
RULE = ["variable","firm","storage"]
OUTCOMES = ["unserved_twh","cumulative_net_mt"]


def samples():
    for s,w,v,d in product(("baseline","policy"), (0.,.25,.5,.75,1.), (0.,.25,.5,.75,1.), (1.,1.5,2.)):
        split = "corners" if w in (0,1) and v in (0,1) and d == 1 else "interior" if d == 1 else "delayed"
        yield (s,w,v,d), split


def trajectories(data, params, bench, increments, case, rules, *, mechanisms=None):
    s,w,v,delay = case
    # Match observed 2025 commissioning through the initial queue. Vary only the
    # extrapolation into the reference increments used to form future orders.
    observed = patched_init("observed 2025", ("pipeline",), bench)

    def initialise(data, params, start_year=2024, *, mechanisms=None):
        state, p = observed(data, params, start_year, mechanisms=mechanisms)
        for j, rate in zip((WIND,SOLAR), increments):
            p["reference_net_increment"][j] = float(rate)
        return state, p

    model.initialize_state = initialise
    try:
        for choice in rules:
            variable,firm,storage = choice[:3]
            fuel = choice[3] if len(choice) >= 4 else 1.
            coal, gas = choice[4:] if len(choice) == 6 else (1.,1.)
            priority = [coal,gas,firm,firm,variable,variable,firm,storage,storage,fuel,fuel,fuel]
            scenario = dict(name=s, investment_priority=priority, construction_delay_multiplier=delay)
            frame, actions = model.simulate(data, params, scenario, mechanisms=mechanisms, investor_ledger=False)
            f = enrich(frame, actions, data)
            assert (f.investment_spend_million_cny <= f.investment_budget_million_cny+1e-6).all()
            yield choice[:3]+(fuel,)+choice[4:], f
    finally:
        model.initialize_state = ORIGINAL_INIT


def simulate(data, params, bench, increments, case, rules, *, mechanisms=None):
    for choice, f in trajectories(data, params, bench, increments, case, rules, mechanisms=mechanisms):
        yield dict(zip(KEYS+RULE+["fuel","coal","gas"], case+choice),
                   wind_2025=f.iloc[0].wind_capacity_gw, solar_2025=f.iloc[0].solar_capacity_gw,
                   unserved_twh=f.useful_service_unserved_twh.sum(),
                   power_shortage=f.electricity_unserved_twh.sum(),
                   fuel_shortage=f.direct_fuel_unserved_mtce.sum(),
                   cumulative_net_mt=f.net_co2_mt.sum(), residual_mt=f.iloc[-1].net_co2_mt,
                   spending_tn=f.investment_spend_million_cny.sum()/1e6,
                   budget_tn=f.investment_budget_million_cny.sum()/1e6)


def rank(panel):
    assert len(panel) == 8*len(CHOICES)
    def regret(y):
        span = y.max()-y.min()
        return (y-y.min())/span if span > 1e-8 else y*0
    relative = panel.groupby(KEYS)[OUTCOMES].transform(regret)
    loss = panel[RULE].assign(maximum=relative.max(axis=1), average=relative.mean(axis=1))
    scores = loss.groupby(RULE,as_index=False).agg(worst=("maximum","max"), mean=("average","mean"))
    return scores.sort_values(["worst","mean",*RULE]).reset_index(drop=True)


def compare(pairs):
    frame = pairs.copy()
    frame["reference"] = (frame[RULE] == REFERENCE).all(axis=1)
    paired = frame.set_index(["reference","split",*KEYS])[OUTCOMES+["residual_mt","spending_tn","budget_tn"]]
    delta = paired.loc[False]-paired.loc[True]
    assert delta.notna().all().all() and len(delta) == 150
    return delta.reset_index()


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

    training = []
    for case, split in samples():
        if split == "corners":
            training.extend(evaluate(case, CHOICES))
            print("selection",case,flush=True)
    panel = pd.DataFrame(training)
    ranked = rank(panel)
    choice = tuple(ranked.loc[0, RULE])
    print("priorities",choice,flush=True)
    assert choice != REFERENCE
    tests = []
    for case, split in samples():
        for row in evaluate(case, [REFERENCE,choice]):
            tests.append(dict(split=split, **row))
    pairs = pd.DataFrame(tests)
    delta = compare(pairs)
    # Follow-up design. Require no extra unmet service at each selection corner.
    protected = list(product((.75,1.,1.25), (1.,1.25,1.5,1.75,2.), (1.,1.5), (1.,1.25,1.5,1.75,2.)))
    extended = pd.DataFrame([row for case, split in samples() if split == "corners"
                             for row in evaluate(case, protected)])
    ranked2 = service_rank(extended)
    option = tuple(ranked2.loc[0, RULE+["fuel"]])
    print("service-constrained priorities",option,flush=True)
    tested = pd.DataFrame([dict(split=split, **row) for case,split in samples()
                           for row in evaluate(case,[option])])
    for name, table in [("candidates",panel),("ranking",ranked),("policies",pairs),("changes",delta),
                        ("service_candidates",extended),("service_ranking",ranked2),("service_policy",tested)]:
        table.to_csv(OUT / f"e5_{name}.csv", index=False, float_format="%.13g", lineterminator="\n")
    print(delta.groupby("split")[OUTCOMES+["residual_mt","spending_tn"]].agg(["min","mean","max"]).round(3))
    print(pairs[["wind_2025","solar_2025"]].agg(["min","max"]))


def service_rank(frame):
    cols = RULE+["fuel"]
    ref = frame[(frame[cols] == (1.,1.,1.,1.)).all(axis=1)].set_index(KEYS)[OUTCOMES]
    assert len(ref) == 8 and len(frame) == 1200
    pair = frame.join(ref, on=KEYS,rsuffix="_ref")
    for field in OUTCOMES:
        pair[field] -= pair[field+"_ref"]
    rank = pair.groupby(cols,as_index=False).agg(worst_service=("unserved_twh","max"),
        worst_carbon=("cumulative_net_mt","max"),average_carbon=("cumulative_net_mt","mean"))
    rank["eligible"] = rank.worst_service <= 1e-6
    return rank.sort_values(["eligible","worst_carbon","average_carbon",*cols],
                            ascending=[False,True,True,True,True,True,True]).reset_index(drop=True)


if __name__ == "__main__":
    main()
