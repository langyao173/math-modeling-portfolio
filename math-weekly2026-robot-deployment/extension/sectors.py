"""Allocate the incremental cost of a stronger service promise over seven sectors."""
from math import comb

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

from outage import ROOT, OUT, procurement_constraints
from protect_service import service_matrix

SECTORS = ["Inspection", "Hotels and retail", "Elder care", "Medical assistance",
           "Public reception", "Emergency response", "Science education"]
STEPS = [(1, 60, 70), (2, 10, 20), (2, 20, 30), (2, 30, 40)]


def allocate(coalitions):
    """Average the additional loss across all 7! orders via subset weights."""
    rows = []
    for (d, low, high), cases in coalitions.groupby(["count", "from_pct", "to_pct"]):
        costs = cases.set_index("mask").normal
        assert set(costs.index) == set(range(128))
        total = costs[0] - costs[127]
        for s, label in enumerate(SECTORS):
            bit = 1 << s
            diff = {m: costs[m] - costs[m | bit] for m in range(128) if not m & bit}
            assert min(diff.values()) >= -1e-4
            share = sum(v / (7 * comb(6, m.bit_count())) for m, v in diff.items())
            rows.append(dict(count=d, from_pct=low, to_pct=high, sector=s, name=label, total=total,
                             first=diff[0], last=diff[127 ^ bit], increment=share, percentage=100*share/total))
        assert np.isclose(sum(r["increment"] for r in rows[-7:]), total, atol=1e-6)
    return pd.DataFrame(rows)


def solve(o, terms):
    base, lo, hi = procurement_constraints(o)
    normal = o.normal.to_numpy()
    rows, selected = [], []
    costs = pd.read_csv(OUT / "price.csv")
    for d, low, high in STEPS:
        service, names = service_matrix(o, terms, d)
        sectors = np.array([g for _, g in names])
        A = vstack([csr_matrix(base), 10000*service], format="csc")
        price = costs[costs["count"] == d].set_index("requested").normal
        for mask in range(128):
            target = np.where((mask >> sectors) & 1, high, low)
            fit = milp(-normal, integrality=np.ones(len(o)), bounds=Bounds(0, 1),
                       constraints=LinearConstraint(A, np.r_[lo, 100*target],
                                                    np.r_[hi, np.full(len(target), np.inf)]),
                       options={"mip_rel_gap": 1e-9})
            if not fit.success:
                raise RuntimeError(fit.message)
            x = np.rint(fit.x).astype(int)
            assert (service @ x >= target/100 - 1e-8).all() and abs(normal @ x + fit.fun) < 1e-5
            assert (base @ x >= lo-1e-7).all() and (base @ x <= hi+1e-7).all()
            if mask in (0, 127):
                assert abs(price[(high if mask else low)/100] - normal @ x) < 1e-5
            meta = dict(count=d, from_pct=low, to_pct=high, mask=mask)
            rows.append(dict(**meta, normal=normal @ x, units=o.units @ x, gap=fit.mip_gap))
            selected.append(dict(**meta, **{f"s{i:02d}": int(j) for i, j in
                                            o.loc[x == 1, ["site", "option"]].to_numpy()}))
        print(d, low, high, "128 purchases solved", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(selected)


if __name__ == "__main__":
    data = pd.read_csv(ROOT / "extension/options.csv")
    terms = pd.read_csv(ROOT / "extension/service_terms.csv")
    pd.testing.assert_frame_equal(data[["site", "option"]], terms[["site", "option"]])
    cases, plans = solve(data, terms)
    contributions = allocate(cases)
    for name, table in [("coalitions", cases), ("coalition_plans", plans), ("sectors", contributions)]:
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.13g", lineterminator="\n")
    print(contributions.sort_values("increment", ascending=False).head(8).round(3).to_string(index=False))
