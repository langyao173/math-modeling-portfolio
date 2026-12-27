"""Optional one-step stopping rule with an explicit assay price in expected flags."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension/acquisition"
PRICES = (0., .0025, .005, .01, .02, .04)


def stop(layout):
    records = []
    actions = pd.read_csv(OUT / f"{layout}_actions.csv.gz")
    scores = pd.read_csv(OUT / f"{layout}_scores.csv.gz")
    labels = pd.read_csv(ROOT / "extension/risks_rerun.csv").groupby("item").event.first()
    keys = ["repeat", "fold", "slots"]
    init = scores[scores.rule == "routine"].set_index(keys+["item"]).score.sort_index()
    for (rep, fold, k), trace in actions[actions.rule == "adaptive"].groupby(keys):
        state = init.loc[(rep, fold, k)].copy()
        trace = trace.sort_values("step")
        items = state.index.to_numpy()
        y = labels.loc[items].to_numpy()
        history = []
        # At step t only the history prefix and the expected utility of the
        # next request are known. A stopped sequence is never resumed.
        for row in trace.itertuples():
            top = np.argsort(-state.to_numpy(), kind="stable")[:k]
            history.append(int(y[top].sum()))
            assert abs(state.at[row.item]-row.prior) < 1e-10
            state.at[row.item] = row.posterior
        history.append(int(y[np.argsort(-state.to_numpy(), kind="stable")[:k]].sum()))
        expected = trace.expected.to_numpy()
        assert len(history) == 101 and np.isfinite(expected).all() and (expected >= 0).all()
        for c in PRICES:
            n = int(np.flatnonzero(np.r_[expected <= c, True])[0])
            records.append(dict(layout=layout, repeat=rep, fold=fold, slots=k, price=c, attempts=n,
                                initial=history[0], hits=history[n], fixed25=history[25],
                                fixed50=history[50], fixed100=history[100],
                                utility=history[n]-c*n, gain=history[n]-history[0]-c*n))
    return pd.DataFrame(records)


if __name__ == "__main__":
    data = pd.concat([stop(layout) for layout in ("original", "style")], ignore_index=True)
    keys = ["layout", "slots", "price"]
    repeats = data.groupby(keys+["repeat"]).sum().drop(columns="fold")
    summary = repeats.groupby(level=keys).mean().reset_index()
    for name, result in [("stops", data), ("stopping", summary)]:
        result.to_csv(OUT / (name+".csv"), index=False, float_format="%.10g", lineterminator="\n")
    print(summary[summary.slots == 10].round(3).to_string(index=False))
