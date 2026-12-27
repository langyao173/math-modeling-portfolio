"""Compare all actions that protect the longest attainable delay interval."""
from itertools import product

import numpy as np
import pandas as pd

from e9_scenario_cuts import OUT, AXES, SETTINGS, FIELDS, TOL, evaluator, menu


def main():
    coarse = pd.read_csv(OUT/"e9_witnesses.csv")
    fine = pd.read_csv(OUT/"e10_exclusions.csv")
    survivors = ((coarse[FIELDS[:3]] <= TOL).all(axis=1) & (coarse.cumulative_net_mt < 0))
    keys = lambda d: set(d[SETTINGS].itertuples(index=False, name=None))
    assert keys(coarse)==set(menu()) and keys(coarse[survivors])==keys(fine)
    assert ((fine[FIELDS[:3]]>TOL).any(axis=1) | (fine.cumulative_net_mt>=0)).all()
    end = int(fine.cell.max())
    assert end==6 and not fine.duplicated(SETTINGS).any()
    selected = sorted(keys(fine[fine.cell==end]))
    lags = pd.read_csv(OUT/"e7_choices.csv").query("scenario=='policy'").set_index("cell")
    difference, _ = evaluator(lags.representative)

    def panel(actions, levels):
        table = []
        for cell in range(end):
            for w,v in product(levels,repeat=2):
                s = cell,w,v
                for a in actions:
                    delta = difference(a,s)
                    table.append(dict(zip(SETTINGS+AXES+FIELDS, (*a,*s,*delta))))
            print(cell,len(table),flush=True)
        return pd.DataFrame(table)

    main_grid = panel(selected, np.arange(17)/16)
    assert (main_grid[FIELDS[:3]]<=TOL).all().all() and (main_grid.cumulative_net_mt<0).all()
    ranked = main_grid.groupby(SETTINGS,as_index=False).agg(worst=("cumulative_net_mt","max"),
                                                          average=("cumulative_net_mt","mean"))
    ranked = ranked.sort_values(["worst","average",*SETTINGS])
    print(ranked.round(5).to_string(index=False),flush=True)
    winner = tuple(ranked.iloc[0][SETTINGS])
    centers = panel([winner], (np.arange(16)+.5)/16)
    print(centers.groupby("cell")[FIELDS].max().round(5).to_string())
    for tag,frame in [("grid",main_grid), ("priorities",ranked), ("midpoints",centers)]:
        frame.to_csv(OUT/f"e11_{tag}.csv", index=False, float_format="%.15g", lineterminator="\n")


if __name__ == "__main__":
    main()
