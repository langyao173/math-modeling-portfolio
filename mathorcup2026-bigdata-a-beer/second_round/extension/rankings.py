"""Score the assay sequences from held-out decisions. Official chemistry is not required."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension/acquisition"
KEY = ["repeat", "fold", "slots", "rule", "draw", "queries"]
RANK = KEY + ["item"]


def analyse(layout, risks, style, folder):
    p = pd.read_csv(folder / f"{layout}_scores.csv.gz")
    log = pd.read_csv(folder / f"{layout}_actions.csv.gz")
    labels = risks[["item", "event"]].drop_duplicates().sort_values("item")
    assert len(labels) == 250 and labels.event.sum() == 59
    if layout == "style":
        f = style.melt(id_vars=["item", "style_group"], var_name="repeat", value_name="fold")
        f["repeat"] = f["repeat"].str[3:].astype(int)
        assert f.groupby(["repeat", "style_group"]).fold.nunique().eq(1).all()
    else:
        f = risks[["repeat", "item", "fold"]]
    p = p.merge(f[["repeat", "item", "fold"]], on=["repeat", "item", "fold"], validate="m:1")
    assert len(p) == 130500 and not p.duplicated(RANK).any()
    assert p.score.between(0, 1).all() and p.groupby(KEY).size().eq(50).all()
    p = p.merge(labels, on="item", validate="m:1")
    p = p.sort_values(["score", "item"], ascending=[False, True])
    p["selected"] = p.groupby(KEY).cumcount() < p.slots
    start = p[p.rule == "routine"][["repeat", "fold", "slots", "item", "selected", "score"]]
    p = p.merge(start.rename(columns={"selected": "initial", "score": "base"}), validate="m:1")
    p["hits"] = p.selected * p.event
    p["gained"] = p.selected * (~p.initial) * p.event
    p["lost"] = p.initial * (~p.selected) * p.event
    p["replaced"] = (p.selected & ~p.initial).astype(int)
    batch = p.groupby(KEY, as_index=False)[["hits", "gained", "lost", "replaced"]].sum()
    initial = batch[batch.rule == "routine"][["repeat", "fold", "slots", "hits"]]
    batch = batch.merge(initial.rename(columns={"hits": "initial"}), validate="m:1")
    assert (batch.hits == batch.initial+batch.gained-batch.lost).all()
    block = batch.groupby([k for k in KEY if k != "fold"], as_index=False)[
        ["hits", "gained", "lost", "replaced", "initial"]].sum()
    repeated = block.groupby(["repeat", "slots", "rule", "queries"], as_index=False)[
        ["hits", "gained", "lost", "replaced", "initial"]].mean()
    summary = repeated.groupby(["slots", "rule", "queries"], as_index=False).agg(
        hits=("hits", "mean"), minimum=("hits", "min"), maximum=("hits", "max"),
        gained=("gained", "mean"), lost=("lost", "mean"), turnover=("replaced", "mean"))
    summary["turnover"] /= 5*summary.slots
    steps = ["repeat", "fold", "slots", "rule"]
    assert len(log) == 18000 and log.groupby(steps).size().eq(100).all()
    assert log.groupby(steps+["item"]).size().max() <= 3
    assert not log.duplicated(steps+["item", "assay"]).any()
    metadata = pd.read_csv(ROOT / "data/derived/chemical_metadata.csv")
    assert metadata.loc[log.assay, "calibrated_sheet_available"].all()
    assert (metadata.loc[log.assay, "calibrated"] != "yes").all()
    # Recover every deterministic queue directly from the initial state and the updates.
    target = p[p.rule.isin(log.rule.unique())].set_index(steps+["queries", "item"]).score.sort_index()
    history = start.set_index(["repeat", "fold", "slots", "item"]).score.sort_index()
    for keys, trace in log.groupby(steps):
        current = history.loc[keys[:3]].copy()
        for row in trace.sort_values("step").itertuples():
            assert abs(current.at[row.item] - row.prior) < 1e-10
            current.at[row.item] = row.posterior
            if row.step in (10, 25, 50, 100):
                np.testing.assert_allclose(current, target.loc[keys+(row.step,)], rtol=0, atol=1e-10)
    requests = log[log.rule == "adaptive"].copy()
    requests["field"] = metadata.field.iloc[requests.assay].to_numpy()
    first = requests[requests.step <= 25].groupby(["slots", "assay", "field"], as_index=False).agg(
        requested=("step", "size"), returned=("returned", "sum"), expected=("expected", "sum"))
    return dict(batches=batch, repeats=repeated, summary=summary, fields=first)


def pack(folder):
    # The reported action paths contain predictions and query identifiers only.
    for layout in ("original", "style"):
        for name in ("scores", "actions"):
            tables = [pd.read_csv(folder / f"{layout}_{name}_{rep}.csv") for rep in range(3)]
            pd.concat(tables).to_csv(folder / f"{layout}_{name}.csv.gz", index=False,
                                     compression={"method": "gzip", "mtime": 0}, float_format="%.12g",
                                     lineterminator="\n")
    return folder


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--local"]):
        raise SystemExit("Usage: python extension/rankings.py [--local]")
    folder = pack(ROOT / "q2/acquisition") if len(sys.argv) > 1 else OUT
    risks = pd.read_csv(ROOT / "extension/risks_rerun.csv")
    style = pd.read_csv(folder / "style_folds.csv")
    for layout in ("original", "style"):
        results = analyse(layout, risks, style, folder)
        for name, data in results.items():
            data.to_csv(folder / f"{layout}_{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
        print(layout, results["summary"].query("slots == 10").pivot(
            index="rule", columns="queries", values="hits").round(2).to_string())
