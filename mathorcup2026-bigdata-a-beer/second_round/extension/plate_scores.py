"""Recover simultaneous laboratory decisions from the released predictions and action paths."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/extension/acquisition"
DESIGN = ["layout", "width", "rule"]
KEY = [*DESIGN, "repeat", "fold"]


def assess(actions):
    events = pd.read_csv(ROOT/"extension/risks_rerun.csv")[["item","event"]].drop_duplicates().set_index("item")
    assert len(events)==250 and events.event.sum()==59
    assert len(actions)==5250 and actions.groupby(KEY).size().eq(25).all()
    shared = actions[actions.rule.str.startswith("single_")]
    assert shared.groupby(KEY+["plate"]).assay.nunique().eq(1).all()
    assert actions.groupby(KEY+["item"]).size().max() <= 3
    assert not actions.duplicated(KEY+["item","assay"]).any()
    assert not actions.duplicated(KEY+["plate","item"]).any()
    assert not actions.duplicated(KEY+["plate","position"]).any()
    assert (actions.plate.between(1,25//actions.width) & actions.position.between(1,actions.width)).all()
    rows = []
    for layout, group in actions.groupby("layout"):
        held = pd.read_csv(OUT/f"{layout}_scores.csv.gz").query("slots==10")
        initial = held.query("rule=='routine'").set_index(["repeat","fold","item"]).score.sort_index()
        reference = held.query("rule=='adaptive' and queries==25").set_index(
            ["repeat","fold","item"]).score.sort_index()
        for key, batch in group.groupby(KEY):
            _,width,_,r,f = key
            score = initial.loc[r,f].copy()
            assert len(score)==50

            def chosen():
                return set(score.sort_values(ascending=False,kind="stable").index[:10])

            before = chosen()
            for step in batch.sort_values(["plate","position"]).itertuples():
                assert abs(score.at[step.item]-step.prior)<1e-10
                score.at[step.item] = step.posterior
            if width==1:
                np.testing.assert_allclose(score,reference.loc[r,f],rtol=0,atol=1e-10)
            after = chosen()
            cases = set(score.index[events.loc[score.index, "event"].to_numpy()==1])
            rows.append(dict(zip(KEY,key),rounds=25//width, hits=len(cases & after),
                             gained=len(cases & (after-before)), lost=len(cases & (before-after)),
                             replaced=len(after-before), samples=batch.item.nunique(), fields=batch.assay.nunique(),
                             returned=batch.returned.sum()))
    batches = pd.DataFrame(rows)
    totals = batches.groupby(DESIGN+["repeat"], as_index=False)[[
        "hits","gained","lost","replaced","samples","fields","returned"]].sum()
    assert len(totals)==42 and (totals.hits-totals.gained+totals.lost).groupby(
        [totals.layout,totals.repeat]).nunique().eq(1).all()
    return batches, totals


if __name__ == "__main__":
    if sys.argv[1:] not in ([],["--local"]):
        raise SystemExit("Usage: python extension/plate_scores.py [--local]")
    folder = ROOT/"q2/acquisition" if len(sys.argv)>1 else OUT
    batches, totals = assess(pd.read_csv(folder/"plates.csv"))
    for name,frame in [("plate_batches",batches),("plate_totals",totals)]:
        frame.to_csv(folder/f"{name}.csv",index=False,lineterminator="\n")
    print(totals.pivot(index=DESIGN,columns="repeat",values="hits").to_string())
    print(totals.groupby(DESIGN)[["hits","samples","fields","returned"]].mean().round(2).to_string())
