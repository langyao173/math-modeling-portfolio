"""How much historical drift should be extrapolated from short demographic series?"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
DATA = OUT.parents[1] / "apmcm2024-c-pet-industry/results/extension"
H = np.arange(1,4)
GROUPS = ["turn","slower","faster"]


def arrays(tables, ids):
    def vector(frame, method, h):
        subset = frame[(frame.method==method)&(frame.h==h)]
        return subset.set_index("sid").forecast.reindex(ids).to_numpy()
    last = vector(tables[0],"naive",1)
    d5, d7 = [vector(frame,"drift",1)-last for frame in tables]
    earliest = 3*d7 - 2*d5
    earliest[np.isclose(earliest,0.,atol=1e-9)] = 0.
    group = np.where(earliest*d5 <= 0, "turn", np.where(abs(d5)<=abs(earliest),"slower","faster"))
    # Clip the two endpoints before interpolation to keep the path nonnegative.
    offsets = [np.maximum(0.,last[:,None]+H*d[:,None])-last[:,None] for d in [d5,d7]]
    return last[:,None], offsets, group


def weight(y, last, offset):
    # Absolute percentage error is weighted absolute distance to each break-even weight.
    w = (np.abs(offset)/y).ravel()
    x = np.divide(y-last,offset,out=np.zeros_like(y),where=offset!=0).ravel()
    index = np.argsort(x)
    j = np.searchsorted(np.cumsum(w[index]),w.sum()/2)
    return np.clip(x[index[j]],0.,1.)


def fit(y, fields, selection, target, split, rows):
    x, offsets, groups = fields
    x0, (short,long), states = target
    result = {}
    for size, diff, d0 in zip([5,7],offsets,[short,long]):
        for grouped in [False,True]:
            rule = ("group" if grouped else "pool")+str(size)
            prediction = x0 + np.zeros_like(d0)
            for label in (GROUPS if grouped else ["all"]):
                train = selection & ((groups==label) if grouped else True)
                alpha = weight(y[train], x[train], diff[train])
                use = states==label if grouped else np.ones(len(states),bool)
                prediction[use] += alpha*d0[use]
                rows.append(dict(split=split,method=rule,pattern=label,n=int(train.sum()),weight=alpha))
            result[rule] = prediction
    return result


def analyse():
    tables = [pd.read_csv(DATA/f"e3_demographic_L{k}_windows.csv.gz") for k in [5,7]]
    target = tables[1].query("method=='naive'").pivot(index="sid",columns="h",values="actual")
    y, ids = target.to_numpy(), target.index
    x, diff, group = arrays(tables,ids)
    n = len(ids)
    assert y.shape==(1088,3) and np.all(y>0)
    fields = x,diff,group
    folds = np.random.default_rng(20261227).permutation(n)%5
    rows, weights = [], []
    for fold in range(5):
        hold = folds==fold
        cal = folds==(fold+1)%5
        predictions = fit(y,fields,~(hold|cal),fields,fold,weights)
        for method in ["naive","drift","linear","ARIMA","inv-MSE combination"]:
            df = tables[1]
            baseline = df[df.method==method].pivot(index="sid",columns="h",values="forecast").loc[ids]
            predictions[method] = baseline.to_numpy()
        predictions["short_drift"] = x+diff[0]
        for rule, forecast in predictions.items():
            error = np.abs(forecast-y)
            path = (error/(x*np.sqrt(H))).max(axis=1)
            q = np.sort(path[cal])[int(np.ceil(.90*(cal.sum()+1)))-1]
            for i in np.flatnonzero(hold):
                rows.append(dict(sid=ids[i],fold=fold,pattern=group[i],method=rule,
                                 path_error=path[i],radius=q,covered=path[i]<=q,
                                 **{f"ape{h}":error[i,h-1]/y[i,h-1] for h in H}))
    records = pd.DataFrame(rows)
    metrics = [f"ape{h}" for h in H]
    records["mean_ape"] = records[metrics].mean(axis=1)
    summary = records.groupby("method")[metrics+["mean_ape","covered","radius"]].mean().reset_index()
    breakdown = records.groupby(["method","pattern"]).agg(series=("sid","size"),mean_ape=("mean_ape","mean"),
                                                           coverage=("covered","mean")).reset_index()
    # China examples reuse the paper's forecast origins and archived one-decimal endpoint forecasts.
    china = []
    for size in [5,7]:
        table = pd.read_csv(DATA/f"e3_china_L{size}.csv").query("origin==2025").copy()
        china.append(table.assign(sid=table.species,h=table.year-table.origin))
    species = ["cat","dog"]
    example = arrays(china,species)
    models = fit(y,fields,np.ones(n,bool),example,"full",weights)
    targets = [dict(species=sp,pattern=example[2][i],method=rule,year=2026+h,forecast=pred[i,h])
               for i,sp in enumerate(species) for rule,pred in models.items() for h in range(3)]
    return dict(trend_scores=summary,trend_patterns=breakdown,trend_weights=pd.DataFrame(weights),
                trend_paths=records,trend_china=pd.DataFrame(targets))


if __name__ == "__main__":
    tables = analyse()
    for label, frame in tables.items():
        frame.to_csv(OUT/f"{label}.csv",index=False,float_format="%.12g",lineterminator="\n")
    print(tables["trend_scores"].sort_values("mean_ape").round(4).to_string(index=False))
    print(tables["trend_weights"].tail(8).round(4).to_string(index=False))
    print(tables["trend_china"].query("year==2026").round(2).to_string(index=False))
