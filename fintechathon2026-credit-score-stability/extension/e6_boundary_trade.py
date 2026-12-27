"""How many scores outside the stability gate must move to save one more promise?"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from e5_exception_budget import ROOT, DELTA, cg


def counts(t, selected, upper, lower):
    # Only a strict threshold crossing forces an exception.
    a = np.sort(upper[selected])
    b = np.sort(lower[~selected])
    return np.searchsorted(a,t,side="left") + len(b) - np.searchsorted(b,t,side="right")


def exchange(base, previous, top, gate, radius):
    upper = np.where(gate,previous+radius,base)-DELTA
    lower = np.where(gate,previous-radius,base)
    thresholds = np.unique(np.clip(np.r_[0.,1.-DELTA,upper[top],lower[~top]],0.,1.-DELTA))
    # At an endpoint a closed promise can only gain relative to the adjacent open interval.
    def costs(mask):
        return counts(thresholds,top[mask],upper[mask],lower[mask])
    outside, broken = costs(~gate), costs(gate)
    best = np.inf
    for j in np.lexsort((broken,outside)):
        if broken[j] >= best:
            continue
        t = thresholds[j]
        z = np.where(gate, np.clip(base,previous-radius,previous+radius),base)
        q = np.where(top,np.maximum(z,t+DELTA),np.minimum(z,t))
        assert q[top].min() >= q[~top].max()+DELTA-1e-12
        assert (np.abs(q[gate]-previous[gate])>radius+1e-12).sum() == broken[j]
        assert (np.abs(q[~gate]-base[~gate])>1e-12).sum() == outside[j]
        best = broken[j]
        yield dict(ungated_changes=outside[j],exceptions=broken[j])


def main(folder):
    meta = pd.read_parquet(folder/"predictions.parquet")
    edges = pd.read_parquet(folder/"edges.parquet")
    assert meta.fold.eq(0).all()
    records = []
    for model in ["base_reference","strong_S"]:
        raw = meta[model].to_numpy()
        prior,_ = cg.apply_sequence(raw,meta,edges)
        for phase in (0,1):
            e = edges[edges.phase_after==phase]
            now = e.row_after.to_numpy(int)
            base = raw[now]
            old = prior[e.row_before.to_numpy(int)]
            gate = e.seven_05.to_numpy(bool)
            order = cg.order(base,meta.iloc[now].row_id.to_numpy())
            top = np.zeros(len(base),bool)
            top[order[:int(np.ceil(.1*len(base)))]] = True
            for pp in [.25,.5,1.,2.,4.]:
                for row in exchange(base,old,top,gate,pp/100):
                    records.append(dict(base_model=model,phase=phase,radius_pp=pp,**row))
    df = pd.DataFrame(records)
    df.to_csv(ROOT/"results/extension/e6_boundary_trade.csv",index=False,lineterminator="\n")
    print(df[df.radius_pp==1].to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
