"""Continuous storage control under a hard cumulative effort constraint."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from review import TAGS, select_effort
from feedback import COLS, OUT, ROOT, prepare, series, simulate

BUDGETS = (1.5, 3., 4.5, 6.)
GAINS = (7., 14., 28.)
PRICES = (.1, .2, .4, .8)


def candidates():
    yield ("droop", 2, 0., False)
    for method in (6,7,8,9):
        yield ("blend", method, 0., False)
        for price in PRICES:
            yield ("fixed", method, price, False)
            yield ("variable", method, price, True)


def evaluate(prepared, budget, decisions):
    paths, plans, restart, a, theta, params, errors, phase, days = prepared
    bounds = np.array([np.nanquantile(errors[phase == t], [.05, .95]) for t in range(60)])
    for mode, method, price, adaptive in decisions:
        for gain in GAINS:
            metrics = simulate(paths, plans, bounds, restart, a, theta, gain, method, params,
                               budget, price, adaptive)
            # Each complete hour earns B units. The kernel also checks every minute.
            assert (metrics[:,2].cumsum() <= budget*np.arange(1,len(paths)+1)+1e-7).all()
            yield dict(mode=mode,method=method,price=price,adaptive=adaptive,gain=gain,
                       hours=len(paths),starts=restart.sum(),**dict(zip(COLS,metrics.sum(axis=0))))


def run(folder):
    periods = pd.read_csv(OUT / "chronology.csv")
    train, tests = [], []
    for info in periods.itertuples():
        signal = series(folder,info.source)
        for lag in [270,180,90,0]:
            dates = {name:pd.Timestamp(getattr(info,name))-pd.Timedelta(days=lag)
                     for name in ["training_from","validation_from","test_from","end"]}
            shifted = info._replace(**dates,training_windows=None)
            validation = prepare(signal,shifted,True)
            test = prepare(signal,shifted,False)
            for budget in BUDGETS:
                meta = dict(source=info.source,lag_days=lag,budget=budget,test_start=dates["test_from"])
                scores = pd.DataFrame(evaluate(validation,budget,candidates())).assign(**meta)
                train.append(scores)
                choices = select_effort(scores)
                for row in evaluate(test,budget,dict.fromkeys(choices.values())):
                    for name,decision in choices.items():
                        if decision == tuple(row[k] for k in TAGS):
                            tests.append(dict(**meta,choice=name,**row))
            print(info.source,lag,"days earlier",flush=True)
    tests = pd.DataFrame(tests)
    totals = tests.groupby(["budget","gain","choice"],as_index=False)[["hours","starts"]+COLS].sum()
    assert totals.hours.eq(50166).all() and len(totals)==len(BUDGETS)*len(GAINS)*6
    for name,frame in [("training",pd.concat(train)),("periods",tests),("summary",totals)]:
        frame.to_csv(OUT / f"effort_{name}.csv",index=False,float_format="%.12g",lineterminator="\n")
    print(totals[totals.gain==14][["budget","choice","minutes","effort"]].round(1).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT / "data/selected")
