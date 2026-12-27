"""Build a self-contained calculator from the 210 optimal sector plans."""
import json
from itertools import combinations
import numpy as np
import pandas as pd

from outage import ROOT, OUT
from fair_prices import groups, ticks

NAMES = ["Industrial inspection", "Hotels and retail", "Elder care", "Medical support", "Public reception", "Emergency response", "Science education"]


def package():
    menu = pd.read_csv(OUT / "menu.csv")
    bound = pd.read_csv(OUT / "budget_bound.csv")
    assert bound[bound.max_requested == 100].independent.all()
    plans = pd.read_csv(OUT / "menu_plans.csv")
    service = pd.read_csv(ROOT / "extension/service_terms.csv").set_index(["site", "option"])
    products = pd.read_csv(ROOT / "extension/products.csv")
    costs = {(d, sector, hi): price for d in (1, 2)
             for sector, offers in enumerate(groups(d)) for price, hi in offers}
    assortments = {(int(i), int(k)): [[int(p), v, int(n)] for p, v, n in g[["product", "supplier", "units"]].values]
                   for (i, k), g in products.groupby(["site", "option"])}
    result = []
    for row in menu.itertuples(index=False):
        picks = plans[(plans["count"] == row.count) & (plans.sector == row.sector) &
                      (plans.first_pct == row.first_pct)]
        selected = [(int(i), int(k)) for i, k in picks[["site", "option"]].values]
        frame = service.loc[selected]
        suppliers = list(frame.filter(regex="^M"))
        capacity = frame[suppliers].to_numpy()
        lost = list(combinations(range(len(suppliers)), row.count))
        value = [np.minimum(capacity.sum(1) - capacity[:, pair].sum(1), frame.ceiling).sum()
                 for pair in lost]
        worst = lost[np.argmin(value)]
        assert abs(min(value) - row.attained) < 1e-9
        order = [[i, k, assortments.get((i, k), [])] for i, k in selected]
        assert sum(n for _, _, items in order for _, _, n in items) == row.units
        result.append(dict(d=row.count, g=row.sector, lo=row.first_pct, hi=row.last_pct, value=row.normal,
                           cost=costs[row.count, row.sector, row.last_pct],
                           units=row.units, retained=row.attained, budget=[row.purchase, row.maintenance, row.first_year],
                           loss=" + ".join(suppliers[j] for j in worst), order=order))
    paths = {}
    upgrades = pd.read_csv(OUT / "upgrades.csv", dtype={"price": str})
    for (d, rule), block in upgrades.groupby(["count", "rule"], sort=False):
        zero = [0, *[offers[0][1] for offers in groups(d)]]
        columns = [f"sector_{i}" for i in range(7)]
        paths[f"{d}_{rule}"] = [zero]+[
            [ticks(p), *x] for p, x in zip(block.price, block[columns].values.tolist())]
    return dict(names=NAMES, menu=result, paths=paths)


if __name__ == "__main__":
    html = (ROOT / "extension/calculator.template.html").read_text(encoding="utf-8")
    payload = json.dumps(package(), separators=(",", ":"), ensure_ascii=False)
    (OUT / "procurement.html").write_text(html.replace("/*DATA*/null", payload), encoding="utf-8", newline="\n")
