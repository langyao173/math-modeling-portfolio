"""Factorial comparison with one common controller choice per period and budget."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from feedback import COLS, OUT, ROOT, prepare, series, simulate


def run(folder):
    periods = pd.read_csv(OUT/"chronology.csv")
    # Hold plan shares and penalties fixed across both interventions and all gains.
    choices = pd.read_csv(OUT/"effort_periods.csv")
    choices = choices[choices.choice.isin(["fixed","variable"])]
    key = ["source","lag_days","budget","choice"]
    assert choices.groupby(key)[["method","price","adaptive"]].nunique().eq(1).all().all()
    rows = []
    for info in periods.itertuples():
        signal = series(folder,info.source)
        for lag in [270,180,90,0]:
            dates = {name:pd.Timestamp(getattr(info,name))-pd.Timedelta(days=lag)
                     for name in ["training_from","validation_from","test_from","end"]}
            shifted = info._replace(**dates,training_windows=None)
            x, plans, reset, a, theta, params, errors, phase, _ = prepare(signal,shifted,False)
            bounds = np.array([np.nanquantile(errors[phase == m], [.05,.95]) for m in range(60)])
            earlier = choices[(choices.source==info.source)&(choices.lag_days==lag)]
            assert len(earlier)==24
            for row in earlier.itertuples():
                for robust, refill in product([False,True], repeat=2):
                    values = simulate(x,plans,bounds,reset,a,theta,row.gain,row.method,params,
                                      row.budget,row.price,row.adaptive,robust,refill)
                    assert (values[:,2].cumsum() <= row.budget*np.arange(1,len(x)+1)+1e-7).all()
                    total = values.sum(axis=0)
                    if not robust and not refill:
                        np.testing.assert_allclose(total,[getattr(row,k) for k in COLS],rtol=1e-10,atol=1e-7)
                    rows.append(dict(source=info.source,lag_days=lag,budget=row.budget,choice=row.choice,
                                     method=row.method,price=row.price,gain=row.gain,robust=robust,
                                     refill=refill,hours=len(x),starts=reset.sum(),**dict(zip(COLS,total))))
            print(info.source,lag,flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"range_periods.csv",index=False,float_format="%.12g",lineterminator="\n")
    total = frame.groupby(["choice","budget","gain","robust","refill"],as_index=False)[["hours"]+COLS].sum()
    assert total.hours.eq(50166).all() and len(total)==96
    total.to_csv(OUT/"range_summary.csv",index=False,float_format="%.12g",lineterminator="\n")
    print(total[total.budget==4.5].round(1).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"data/selected")
