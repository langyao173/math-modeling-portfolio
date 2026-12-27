"""Fix the E13 action and vary the fraction of the smooth premium in every year."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from e9_scenario_cuts import OUT, SETTINGS, AXES, FIELDS, TOL, evaluator
from e13_two_prices import record

ACTION = (1.125, 2., 1., 1.25, 1.5, 1.0625)
GRID = [i/16 for i in range(17)]


def sweep(weight):
    lags = pd.read_csv(OUT/"e7_choices.csv").query("scenario=='policy'").set_index("cell")
    difference, _ = evaluator(lags.representative, mechanisms={"market_price_rule": weight})
    data = []
    for cell in reversed(range(6)):
        for case in product([cell], GRID, GRID):
            data.append(record(ACTION, (weight, *case), difference(ACTION, case)))
        print(weight, cell, np.max([r[FIELDS[-1]] for r in data]), flush=True)
    return pd.DataFrame(data)


def main():
    original = pd.read_csv(OUT/"e13_panel.csv")
    assert np.all(original[SETTINGS].to_numpy() == np.asarray(ACTION))
    original["price"] = original.price.map({"step": 0., "smooth": 1.})
    with ProcessPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(sweep, [k/8 for k in (4, 2, 6, 1, 3, 5, 7)]))
    panel = pd.concat([original]+parts).sort_values(["price"]+AXES)
    assert len(panel) == 9*6*17*17 and not panel.duplicated(["price"]+AXES).any()
    panel["breach"] = (panel[FIELDS[:3]] > TOL).any(axis=1)
    summary = panel.groupby("price", as_index=False).agg(
        cases=("breach", "size"), violations=("breach", "sum"),
        power=("power_shortage", "max"), fuel=("fuel_shortage", "max"),
        spend=("spending_tn", "max"), worst_mt=("cumulative_net_mt", "max"))
    print(summary.to_string(index=False))
    for tag, x in [("panel", panel), ("summary", summary)]:
        x.to_csv(OUT/f"e14_blend_{tag}.csv", index=False, float_format="%.15g", lineterminator="\n")


if __name__ == "__main__":
    main()
