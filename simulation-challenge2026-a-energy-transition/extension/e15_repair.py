"""Extend the price menu and add fine gas priorities near the first failure."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from e13_two_prices import local_menu, record
from e14_blend import ACTION, GRID, SETTINGS, AXES, FIELDS, TOL, OUT, evaluator

WEIGHTS = [k/8 for k in range(9)]
REPAIR = ACTION[:5]+(269/256,)
CASES = [(7/8, 5, 10/16, 14/16), (1., 5, 12/16, 15/16), (1/8, 5, 14/16, 7/16)]


def difference(weight):
    lags = pd.read_csv(OUT/"e7_choices.csv").query("scenario=='policy'").set_index("cell")
    return evaluator(lags.representative, mechanisms={"market_price_rule": weight})[0]


def block(pair):
    price, cell = pair
    change = difference(price)
    rows = []
    for case in product([cell], GRID, GRID):
        rows.append(record(REPAIR, (price, *case), change(REPAIR, case)))
    table = pd.DataFrame(rows)
    print(price, cell, "violations", (table[FIELDS[:3]] > TOL).any(axis=1).sum(),
          "worst", table[FIELDS[-1]].max(), flush=True)
    return table


def certificate(panel):
    """A single adverse observation per rival suffices, including the old endpoints."""
    old = pd.read_csv(OUT/"e13_witnesses.csv")
    old["price"] = old.price.map({"step": 0., "smooth": 1.})
    menu = sorted(set(local_menu()).union(ACTION[:5]+(i/256,) for i in range(257, 272)))
    assert len(menu) == 2850
    value = panel[FIELDS[-1]].max()
    assert len(panel) == 15606 and not panel.duplicated(["price"]+AXES).any()
    assert (panel[SETTINGS].to_numpy() == REPAIR).all()
    assert not (panel[FIELDS[:3]] > TOL).any().any()
    proof = {REPAIR: panel.loc[panel[FIELDS[-1]].idxmax()].to_dict()}
    for r in old.to_dict("records"):
        if (np.array([r[k] for k in FIELDS[:3]]) > TOL).any() or r[FIELDS[-1]] > value+1e-6:
            proof[tuple(r[k] for k in SETTINGS)] = r
    cuts = []
    for case in CASES:
        change = difference(case[0])
        for a in menu:
            if a not in proof:
                delta = change(a, case[1:])
                row = record(a, case, delta)
                cuts.append(row)
                if (delta[:3] > TOL).any() or delta[-1] > value+1e-6:
                    proof[a] = row
    assert set(proof) == set(menu), set(menu)-set(proof)
    evidence = pd.DataFrame([proof[a] for a in menu])
    for tag, frame in [("cuts", pd.DataFrame(cuts)), ("witnesses", evidence)]:
        frame.to_csv(OUT/f"e15_{tag}.csv", index=False, float_format="%.15g", lineterminator="\n")
    print("Feasible priority", REPAIR, "minimum reduction", -value, "menu", len(menu))


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        panels = pool.map(block, product(WEIGHTS, reversed(range(6))))
        full = pd.concat(list(panels), ignore_index=True)
    full.to_csv(OUT/"e15_panel.csv", index=False, float_format="%.15g", lineterminator="\n")
    certificate(full)
