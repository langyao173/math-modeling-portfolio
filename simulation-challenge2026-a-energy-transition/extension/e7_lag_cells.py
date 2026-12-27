"""Cover the entire construction multiplier interval [1,2] in the annual simulator."""
from fractions import Fraction
from itertools import product
from math import ceil
import json

import numpy as np
import pandas as pd

from e6_supply_floors import (SM, OUT, model, frozen, throughput, simulate, candidates,
                              select, changes, SETTINGS, BASE, KEYS)


def cells(years):
    # Delays enter both expectations and commissioning as ceil(d * native lead).
    # Every positive-width cell is open on its left and closed on its right.
    ends = sorted({Fraction(j,k) for k in years for j in range(k,2*k+1)})
    for i,hi in enumerate(ends):
        lo = ends[max(0,i-1)]
        expected = [ceil(k*hi) for k in years]
        # Reuse E6 at three representatives. Else use an interior rational to avoid float ties.
        rep = hi if hi in [1,Fraction(3,2),2] else (lo+hi)/2
        assert [ceil(k*float(rep)) for k in years] == expected
        yield dict(cell=i,lower=str(lo),upper=str(hi),representative=float(rep),
                   delays=" ".join(map(str,expected)))


def main():
    data = model.load_data(SM)
    protocol = json.loads((SM/"config/v6_annual_experiments.json").read_text("utf-8"))
    params = model.calibrate(data,protocol["calibration_end"])
    bench = json.loads((SM/"data/benchmarks_2025.json").read_text("utf-8"))
    _,_,k,*_ = frozen._observations(data,2024)
    prior,observed = [throughput(k,tag,bench) for tag in ("native","observed 2025")]
    _,initial = model.initialize_state(data,params)
    native = initial["engineering"]["construction_years"]
    years = list(map(int,native))
    assert np.array_equal(years,native)
    grid = list(cells(years))
    old = pd.read_csv(OUT/"e6_corners.csv")
    designs, policies, trials = [], [], []
    menu = candidates()
    levels = [0.,.25,.5,.75,1.]

    def run(s,w,v,d,options):
        inputs = prior+np.array([w,v])*(observed-prior)
        return list(simulate(data,params,bench,inputs,(s,w,v,d),options))

    for cell in grid:
        d = cell["representative"]
        for s in ["baseline","policy"]:
            if d in (1.,1.5,2.):
                corners = old[(old.scenario==s)&(old.lag==d)].copy()
            else:
                rows = [r for w,v in product([0.,1.],repeat=2) for r in run(s,w,v,d,menu)]
                corners = changes(pd.DataFrame(rows))
            assert len(corners)==4*len(menu)
            designs.append(corners.assign(cell=cell["cell"]))
            policy = select(corners)
            policies.append(dict(scenario=s,**cell,**policy))
            choice = tuple(policy[k] for k in SETTINGS)
            for w,v in product(levels,repeat=2):
                if w in (0.,1.) and v in (0.,1.):
                    continue
                if choice == BASE:
                    differences = dict(zip(KEYS,[s,w,v,d]),**dict(zip(SETTINGS,BASE)))
                    differences.update({name:0. for name in corners if name not in differences})
                else:
                    diff = changes(pd.DataFrame(run(s,w,v,d,[BASE,choice])))
                    differences = diff[(diff[SETTINGS]==choice).all(axis=1)].iloc[0].to_dict()
                trials.append(dict(**differences,cell=cell["cell"]))
            print(s,cell["upper"],choice,round(policy["worst"],2),flush=True)
    design = pd.concat(designs,ignore_index=True)
    coarser = []
    for s,d in design.groupby("scenario"):
        coarser.append(dict(scenario=s,start=0,end=len(grid)-1,**select(d)))
        for i in range(len(grid)-1):
            coarser.append(dict(scenario=s,start=i,end=i+1,**select(d[d.cell.isin([i,i+1])])))
    for name,table in [("design",design),("choices",pd.DataFrame(policies)),
                       ("adjacent",pd.DataFrame(coarser)),("interior",pd.DataFrame(trials))]:
        table.to_csv(OUT/f"e7_{name}.csv",index=False,float_format="%.13g",lineterminator="\n")


if __name__ == "__main__":
    main()
