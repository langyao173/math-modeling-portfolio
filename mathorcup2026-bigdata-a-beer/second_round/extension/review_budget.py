"""Replay fixed-capacity screening within each held-out batch of 50 beers."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension"


def replay(df):
    scores = [c for c in df if c.startswith(("mcar", "blk_"))]
    assert len(scores) == 15 and np.isfinite(df[scores]).all().all()
    assert ((df[scores] >= 0) & (df[scores] <= 1)).all().all()
    assert df.groupby("item").event.nunique().eq(1).all()
    assert set(df["repeat"]) == {0, 1, 2}
    for _, repeat in df.groupby("repeat"):
        assert sorted(repeat["item"]) == list(range(250)) and repeat.event.sum() == 59
        assert repeat.groupby("fold").size().tolist() == [50] * 5
    rows = []
    for (rep, fold), batch in df.groupby(["repeat", "fold"]):
        event = batch.event.to_numpy(dtype=bool)
        # The index resolves equal probabilities without consulting outcomes.
        orders = {s: np.lexsort((batch["item"].to_numpy(), -batch[s].to_numpy())) for s in scores}
        for n in [5, 10, 15, 20, 25]:
            base = set(orders["mcar00"][:n])
            for s, order in orders.items():
                chosen = set(order[:n])
                entered, left = chosen - base, base - chosen
                risk = batch[s].to_numpy()
                boundary = risk[order[n - 1]]
                tied = risk == boundary
                fixed = event[risk > boundary].sum()
                free = n - (risk > boundary).sum()
                lower = fixed + max(0, free - (~event[tied]).sum())
                upper = fixed + min(free, event[tied].sum())
                assert lower <= event[order[:n]].sum() <= upper
                rows.append(dict(repeat=rep, fold=fold, slots=n, scenario=s.split("_d")[0],
                                 draw=s, positives=event.sum(), hits=event[order[:n]].sum(),
                                 replaced=len(entered), gained=event[list(entered)].sum(),
                                 lost=event[list(left)].sum(), tie_min=lower, tie_max=upper))
    raw = pd.DataFrame(rows)
    # First average masks on the same batch, then pool counts across its five
    # disjoint folds. Each repetition has exactly 59 positives and 250 items.
    agg = raw.groupby(["repeat", "fold", "slots", "scenario"])[
        ["positives", "hits", "replaced", "gained", "lost", "tie_min", "tie_max"]].mean()
    by_rep = agg.groupby(["repeat", "slots", "scenario"]).sum().reset_index()
    by_rep["precision"] = by_rep.hits / (5 * by_rep.slots)
    by_rep["recall"] = by_rep.hits / by_rep.positives
    by_rep["turnover"] = by_rep.replaced / (5 * by_rep.slots)
    by_rep["increment_vs_random"] = by_rep.hits - by_rep.positives * by_rep.slots / 50
    delta = by_rep.pivot(index=["repeat", "slots"], columns="scenario", values="hits")
    for s in delta:
        part = by_rep[by_rep.scenario == s].set_index(["repeat", "slots"])
        np.testing.assert_allclose(delta[s] - delta.mcar00, part.gained - part.lost, atol=1e-10)
    summary = by_rep.groupby(["slots", "scenario"]).mean().drop(columns="repeat")
    summary["min_hits"] = by_rep.groupby(["slots", "scenario"]).hits.min()
    summary["max_hits"] = by_rep.groupby(["slots", "scenario"]).hits.max()
    return raw, by_rep, summary.reset_index()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    archived = pd.read_csv(ROOT / "extension/risks.csv")
    rerun = pd.read_csv(ROOT / "extension/risks_rerun.csv")
    pd.testing.assert_frame_equal(archived.iloc[:, :4], rerun.iloc[:, :4])
    for label, df in [("", archived), ("rerun_", rerun)]:
        tables = replay(df)
        for table, name in zip(tables, ["batches", "repeats", "screening"]):
            table.to_csv(OUT / f"{label}{name}.csv", index=False, float_format="%.9g", lineterminator="\n")
        print(label or "archived", tables[-1].query("slots == 10")[["scenario", "hits", "turnover"]].round(3))
