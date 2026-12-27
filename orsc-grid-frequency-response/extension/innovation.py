"""Account for a queued action and the most recent one-minute innovation."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from feedback import COLS, OUT, ROOT, prepare, series, simulate
from review import select_effort

VARIANTS = {"current":(False,False), "queued":(True,False),
            "innovation":(False,True), "both":(True,True)}
GROUP = ["source","lag_days","budget","choice"]


def history(signal, info, tune, a, errors, phase):
    stop = pd.Timestamp(info.validation_from)
    if tune:
        stop -= pd.Timedelta(days=30)
    x = signal.reindex(pd.date_range(info.training_from,stop,freq="min",inclusive="left")).to_numpy()
    # errors[t] = x[t+2]-a^2*x[t]. z uses only x[t] and the preceding minute.
    z = np.r_[np.nan, x[1:-2]-a*x[:-3]]
    ok = np.isfinite(z)&np.isfinite(errors)
    beta = (z[ok] @ errors[ok])/(z[ok] @ z[ok])
    bands = [np.array([np.nanquantile(e[phase==m],[.05,.95]) for m in range(60)])
             for e in [errors,errors-beta*z]]
    return beta, bands


def select(data):
    scores = data.groupby(GROUP+["variant"],as_index=False).agg(
        maximum=("minutes","max"),mean=("minutes","mean"),effort=("effort","mean"))
    return scores.sort_values(["maximum","mean","effort","variant"]).drop_duplicates(GROUP)


def run(folder):
    periods = pd.read_csv(OUT/"chronology.csv")
    past = pd.read_csv(OUT/"effort_training.csv")
    rows = []
    for info in periods.itertuples():
        signal = series(folder,info.source)
        for lag in [270,180,90,0]:
            dates = {name:pd.Timestamp(getattr(info,name))-pd.Timedelta(days=lag)
                     for name in ["training_from","validation_from","test_from","end"]}
            shifted = info._replace(**dates,training_windows=None)
            d = past[(past.source==info.source)&(past.lag_days==lag)]
            # The original pre-period choice of price and plan share remains fixed.
            settings = {b:select_effort(g) for b,g in d.groupby("budget")}
            for tune in [True, False]:
                x, plans, reset, a, theta, params, errors, phase, _ = prepare(signal,shifted,tune)
                beta,bands = history(signal,shifted,tune,a,errors,phase)
                for budget,choices in settings.items():
                    for mode in ["fixed","variable"]:
                        _,method,price,adaptive = choices[mode]
                        for name,(aligned,innovate) in VARIANTS.items():
                            for gain in (7,14,28):
                                res = simulate(x,plans,bands[int(innovate)],reset,a,theta,gain,int(method),params,
                                               budget,price,bool(adaptive),aligned=aligned,beta=beta if innovate else 0.)
                                rows.append(dict(source=info.source,lag_days=lag,budget=budget,choice=mode,
                                                 validation=tune,method=method,price=price,a=a,beta=beta,
                                                 variant=name,gain=gain,hours=len(x),**dict(zip(COLS,res.sum(0)))))
            print(info.source,lag,flush=True)
    data = pd.DataFrame(rows)
    test = data[~data.validation]
    index = GROUP+["gain"]
    previous = pd.read_csv(OUT/"effort_periods.csv")
    baseline = previous[previous.choice.isin(["fixed","variable"])].set_index(index).sort_index()
    control = test[test.variant=="current"].set_index(index).sort_index()
    pd.testing.assert_frame_equal(baseline[COLS],control[COLS],check_dtype=False,rtol=1e-10,atol=1e-7)
    selected = select(data[data.validation])
    picked = test.merge(selected[GROUP+["variant"]],on=GROUP+["variant"],validate="m:1")
    assert len(picked)==len(control)
    combined = pd.concat([test,picked.assign(variant="selected")])
    total = combined.groupby(["choice","budget","variant","gain"],as_index=False)[["hours"]+COLS].sum()
    assert total.hours.eq(50166).all() and len(total)==120
    for label,frame in [("periods",data),("selection",selected),("summary",total)]:
        frame.to_csv(OUT/f"innovation_{label}.csv",index=False,float_format="%.12g",lineterminator="\n")
    print(total[(total.budget==4.5)&(total.gain==14)].round(2).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"data/selected")
