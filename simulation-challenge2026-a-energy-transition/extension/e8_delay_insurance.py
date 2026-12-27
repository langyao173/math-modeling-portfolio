"""Can one policy cover a 25% construction delay without knowing the exact regime?

The dense wind/solar grid is an exploratory follow-up to the failures of the
cell-specific choices. The design uses only the E7 corner table.
"""
from itertools import product
import json

import numpy as np
import pandas as pd

from e6_supply_floors import (SM, OUT, model, frozen, throughput, simulate, changes,
                              SETTINGS, BASE, KEYS, select)


def prefix_rules():
    d = pd.read_csv(OUT/"e7_design.csv").query("scenario=='policy'")
    rows = []
    for cell in sorted(d.cell.unique()):
        part = d[d.cell<=cell]
        best = select(part)
        limits = part.groupby(SETTINGS)[["power_shortage","fuel_shortage","spending_tn","cumulative_net_mt"]].max()
        qualified = ((limits.power_shortage<=1e-6) & (limits.fuel_shortage<=1e-6) &
                     (limits.spending_tn<=1e-8) & (limits.cumulative_net_mt < -1e-6))
        rows.append(dict(last_cell=cell,strictly_better=qualified.sum(),**best))
    return pd.DataFrame(rows)


def main():
    data = model.load_data(SM)
    protocol = json.loads((SM/"config/v6_annual_experiments.json").read_text("utf-8"))
    params = model.calibrate(data,protocol["calibration_end"])
    bench = json.loads((SM/"data/benchmarks_2025.json").read_text("utf-8"))
    _,_,k,*_ = frozen._observations(data,2024)
    prior,observed = [throughput(k,tag,bench) for tag in ("native","observed 2025")]
    rules = prefix_rules()
    assert rules.strictly_better.iloc[2]==1 and rules.strictly_better.iloc[3]==0
    detail = pd.read_csv(OUT/"e7_choices.csv").query("scenario=='policy'").set_index("cell")
    policy = tuple(rules.iloc[2][SETTINGS])
    no_delay = tuple(rules.iloc[0][SETTINGS])
    frames = []
    for cell in [0,1,2]:
        lag = detail.at[cell,"representative"]
        choices = {"shared":policy, "cell_specific":tuple(detail.loc[cell,SETTINGS]), "no_delay":no_delay}
        for i,j in product(range(17),repeat=2):
            w,v = i/16,j/16
            anchor = prior+np.array([w,v])*(observed-prior)
            rows = simulate(data,params,bench,anchor,("policy",w,v,lag),sorted({BASE,*choices.values()}))
            delta = changes(pd.DataFrame(rows))
            split = "corner" if i%16==j%16==0 else "earlier" if i%4==j%4==0 else "additional"
            for label,settings in choices.items():
                row = delta[(delta[SETTINGS]==settings).all(axis=1)].iloc[0].to_dict()
                frames.append(dict(cell=cell,rule=label,split=split,**row))
        print(cell,len(frames),flush=True)
    results = pd.DataFrame(frames)
    assert not results.duplicated(KEYS+["rule"]).any()
    results["breach"] = ((results.power_shortage>1e-6)|(results.fuel_shortage>1e-6)|(results.spending_tn>1e-8))
    summary = results.groupby(["rule","cell","split"],as_index=False).agg(
        settings=("lag","size"),breaches=("breach","sum"),electricity=("power_shortage","max"),
        fuels=("fuel_shortage","max"),spending=("spending_tn","max"),worst=("cumulative_net_mt","max"),
        mean=("cumulative_net_mt","mean"))
    for key,table in [("prefixes",rules),("grid",results),("summary",summary)]:
        table.to_csv(OUT/f"e8_{key}.csv",index=False,float_format="%.13g",lineterminator="\n")
    print(summary.query("split=='additional'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
