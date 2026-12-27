"""Maximise the guaranteed lifecycle NPV after losing one or two suppliers."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension"


def procurement_constraints(options):
    # One option per site. Sectors have different service targets; the three
    # budget coefficients have already been divided by their respective caps.
    sites = pd.get_dummies(options.site, dtype=float).to_numpy().T
    service = pd.get_dummies(options.scene, dtype=float).to_numpy().T * options.share_of_target.to_numpy()
    budget = options[["purchase", "maintenance", "first_year"]].to_numpy().T
    base = np.vstack((sites, service, budget))
    lo = np.r_[np.ones(len(sites) + len(service)), [-np.inf] * 3]
    hi = np.r_[np.ones(len(sites)), [np.inf] * len(service), np.ones(3)]
    return base, lo, hi


def outage_values(options, interactions=None):
    normal = options.normal.to_numpy()
    vendors = options.filter(regex=r"^M\d+$")
    if interactions is not None:
        pairs = pd.DataFrame({a + "+" + b: vendors[a] + vendors[b] - normal
                              for a, b in combinations(vendors, 2)})
        adjustments = interactions.pivot(index=["site", "option"], columns="pair", values="delta")
        pairs.index = pd.MultiIndex.from_frame(options[["site", "option"]])
        vendors = pairs.add(adjustments, fill_value=0).reindex(pairs.index).reset_index(drop=True)
    disrupted = vendors.to_numpy().T
    assert np.all(disrupted <= normal + 1e-7)
    return vendors


def solve(options, interactions=None):
    normal = options.normal.to_numpy()
    vendors = outage_values(options, interactions)
    disrupted = vendors.to_numpy().T
    base, lo, hi = procurement_constraints(options)
    n = len(options)
    # The final variable is an epigraph bound on negative worst-case profit.
    A = vstack([csr_matrix(np.c_[base, np.zeros(len(base))]),
                csr_matrix(np.c_[disrupted, np.ones(len(disrupted))]),
                csr_matrix(np.r_[normal, 0.0][None, :])], format="csc")
    bounds = Bounds(np.r_[np.zeros(n), -np.inf], np.r_[np.ones(n), np.inf])

    def optimise(floor):
        objective = np.r_[-normal, 0.] if floor is None else np.r_[np.zeros(n), 1.]
        constraints = LinearConstraint(A, np.r_[lo, np.zeros(len(disrupted)), -np.inf if floor is None else floor],
                                       np.r_[hi, np.full(len(disrupted) + 1, np.inf)])
        fit = milp(objective, integrality=np.r_[np.ones(n), 0], bounds=bounds, constraints=constraints,
                   options={"mip_rel_gap": 1e-8})
        if not fit.success:
            raise RuntimeError(fit.message)
        x = np.rint(fit.x[:-1]).astype(int)
        assert np.max(np.abs(x - fit.x[:-1])) < 1e-5
        assert np.all(base @ x >= lo - 1e-6) and np.all(base @ x <= hi + 1e-6)
        assert floor is None or normal @ x >= floor - 1e-5
        z = disrupted @ x
        assert np.isclose(-fit.fun, normal @ x if floor is None else z.min(), atol=1e-5, rtol=1e-8)
        return x, z, fit.mip_gap

    reference, baseline, gap = optimise(None)
    optimum = normal @ reference
    records, selections, outcomes = [], [], []
    caps = (None, 0, .5, 1, 2, 5, 10, 100) if interactions is None else (None, .5, 1, 2)
    for cap in caps:
        x, z, mip_gap = ((reference, baseline, gap) if cap is None
                         else optimise(optimum * (1 - cap / 100)))
        label = "nominal" if cap is None else f"cap_{cap:g}"
        records.append(dict(policy=label, normal=normal @ x, worst=z.min(),
                            normal_loss_pct=100 * (1 - (normal @ x) / optimum),
                            gain_in_worst=z.min() - baseline.min(),
                            worst_supplier=vendors.columns[z.argmin()], units=options.units @ x,
                            sites_changed=int((x != reference).sum() // 2), mip_gap=mip_gap))
        print(label, round(normal @ x, 3), round(z.min(), 3), flush=True)
        selections.append(options.loc[x == 1, ["site", "option"]].assign(policy=label))
        outcomes.extend(dict(policy=label, supplier=v, npv=value) for v, value in zip(vendors.columns, z))
    frontier = pd.DataFrame(records)
    assert np.all(np.diff(frontier.worst) > -1e-4)
    assert np.isclose(optimum, 8602.0407, atol=.001, rtol=0)
    return frontier, pd.concat(selections), pd.DataFrame(outcomes)


def save(results, prefix=""):
    for table, name in zip(results, ["frontier", "selections", "outages"]):
        table.to_csv(OUT / f"{prefix}{name}.csv", index=False, float_format="%.9g", lineterminator="\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = pd.read_csv(ROOT / "extension/options.csv")
    save(solve(inputs))
    save(solve(inputs, pd.read_csv(ROOT / "extension/interactions.csv")), "pair_")
