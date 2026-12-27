"""Inverse procurement by sector. Each reported option is a fixed purchase before disruption."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

from outage import ROOT, OUT, procurement_constraints
from protect_service import service_matrix
from sectors import SECTORS

BUDGETS = ["purchase", "maintenance", "first_year"]


def normal_plan(o, base, lo, hi):
    # An infeasible promise is explicit. Every other solver failure is an error.
    fit = milp(-o.normal.to_numpy(), integrality=np.ones(len(o)), bounds=Bounds(0, 1),
               constraints=LinearConstraint(base, lo, hi), options={"mip_rel_gap": 1e-9})
    if fit.status == 2:
        return None
    if not fit.success:
        raise RuntimeError(fit.message)
    x = np.rint(fit.x).astype(int)
    assert abs(fit.fun + o.normal @ x) < 1e-5
    assert (base @ x >= lo-1e-6).all() and (base @ x <= hi+1e-6).all()
    return x


def menu(o, terms, d):
    ratios, keys = service_matrix(o, terms, d)
    rows, plans = [], []
    for sector, block in o.groupby("scene"):
        sites = pd.get_dummies(block.site, dtype=float).to_numpy().T
        service = ratios[[g == sector for _, g in keys]][:, block.index]
        base = vstack([csr_matrix(sites), csr_matrix(block.share_of_target.to_numpy()[None, :]),
                       10000*service], format="csc")
        hi = np.r_[np.ones(len(sites)), np.full(service.shape[0]+1, np.inf)]
        i = 0
        while i <= 100:
            lo = np.r_[np.ones(len(sites)+1), np.full(service.shape[0], 100*i)]
            x = normal_plan(block, base, lo, hi)
            if x is None:
                break
            chosen = block[x == 1]
            attained = (service @ x).min()
            # The same optimum works for every more demanding target up to
            # attained. The feasible sets are nested as the promise increases.
            end = min(100, int(np.floor(100*attained + 1e-8)))
            assert end >= i
            meta = dict(count=d, sector=sector, name=SECTORS[sector], first_pct=i, last_pct=end)
            rows.append(dict(**meta, attained=attained, normal=block.normal @ x,
                             units=chosen.units.sum(), **chosen[BUDGETS].sum().to_dict()))
            plans.append(chosen[["site", "option"]].assign(**meta))
            i = end + 1
        print(d, SECTORS[sector], i-1, "percent maximum on the grid", flush=True)
    return pd.DataFrame(rows), pd.concat(plans)


def bound(choices):
    """An upper bound on resources across ALL combinations of listed plans."""
    rows = []
    for d, data in choices.groupby("count"):
        for target in range(101):
            allowed = data[data.first_pct <= target]
            cap = allowed.groupby("sector")[BUDGETS].max().sum()
            combinations = int(np.prod(allowed.groupby("sector").last_pct.max().clip(upper=target)+1))
            rows.append(dict(count=d, max_requested=target, combinations=combinations,
                             **cap.to_dict(), independent=bool((cap <= 1+1e-9).all())))
    return pd.DataFrame(rows)


def quote(o, terms, d, levels):
    """Price a user-selected seven-sector vector from the menu or the coupled model."""
    table = pd.read_csv(OUT / "menu.csv")
    data = table[table["count"] == d]
    orders = pd.read_csv(OUT / "menu_plans.csv")
    orders = orders[orders["count"] == d]
    if len(levels) != 7 or not all(0 <= n <= 100 for n in levels):
        raise ValueError("Supply seven whole percentages in [0,100].")
    part = data[(data.first_pct <= data.sector.map(dict(enumerate(levels)))) &
                (data.last_pct >= data.sector.map(dict(enumerate(levels))))]
    if len(part) != 7:
        raise ValueError("Infeasible even before budget constraints: " +
                         ", ".join(SECTORS[s] for s in sorted(set(range(7))-set(part.sector))))
    local = part.merge(orders, on=["sector", "first_pct", "last_pct", "count", "name"])
    x = pd.MultiIndex.from_frame(o[["site", "option"]]).isin(
        pd.MultiIndex.from_frame(local[["site", "option"]])).astype(int)
    base, lo, hi = procurement_constraints(o)
    service, keys = service_matrix(o, terms, d)
    target = np.array([levels[s] for _, s in keys]) / 100
    if (base @ x > hi+1e-9).any():
        x = normal_plan(o, vstack([csr_matrix(base), 10000*service], format="csc"),
                        np.r_[lo, 10000*target], np.r_[hi, np.full(len(target), np.inf)])
        if x is None:
            raise ValueError("The combined requirements exceed the available budgets.")
    assert (base @ x >= lo-1e-7).all() and (base @ x <= hi+1e-7).all()
    assert (service @ x >= target-1e-8).all()
    print("Targets (%)", levels, "units", o.units @ x,
          "normal NPV (10,000 CNY)", round(o.normal @ x, 4))
    print(o.loc[x == 1, ["site", "option"]].to_csv(index=False), end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--quote", nargs=8, type=int, metavar="N", help="Outage count, then seven percentages")
    args = parser.parse_args()
    options = pd.read_csv(ROOT / "extension/options.csv")
    terms = pd.read_csv(ROOT / "extension/service_terms.csv")
    pd.testing.assert_frame_equal(options[["site", "option"]], terms[["site", "option"]])
    if args.quote:
        if args.quote[0] not in (1, 2):
            parser.error("Choose one or two failed suppliers.")
        quote(options, terms, args.quote[0], args.quote[1:])
    else:
        results = [menu(options, terms, d) for d in (1, 2)]
        choices = pd.concat([a for a, _ in results])
        plans = pd.concat([b for _, b in results])
        resources = bound(choices)
        for name, table in [("menu", choices), ("menu_plans", plans), ("budget_bound", resources)]:
            table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.14g", lineterminator="\n")
        print(resources[resources.independent].groupby("count").tail(1).to_string(index=False))
