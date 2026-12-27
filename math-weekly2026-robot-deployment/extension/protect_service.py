"""Maximise the fraction of every sector target retained after a supplier outage."""
from itertools import combinations, product
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

from outage import ROOT, OUT, procurement_constraints


def service_matrix(options, service, d):
    columns = list(service.filter(regex=r"^M\d+$"))
    capacity = service[columns].to_numpy()
    limit = service.ceiling.to_numpy()
    np.testing.assert_allclose(np.minimum(capacity.sum(1), limit), options.share_of_target, atol=1e-10)
    sectors = pd.get_dummies(options.scene, dtype=float).to_numpy().T
    rows, names = [], []
    for outage in combinations(range(len(columns)), d):
        remaining = capacity.sum(1) - capacity[:, outage].sum(1)
        rows.append(csr_matrix(sectors * np.minimum(remaining, limit)))
        names.extend(("+".join(columns[i] for i in outage), g) for g in range(len(sectors)))
    conditions = vstack(rows, format="csr")
    return conditions, names


def optimise(options, service, d):
    conditions, names = service_matrix(options, service, d)
    # Relax all financial constraints and allow a separate plan per outage.
    # A site contributes its own maximum surviving service in this relaxation.
    site_max = np.zeros(conditions.shape[0])
    for idx in options.groupby("site").indices.values():
        site_max += conditions[:, idx].max(axis=1).toarray().ravel()
    # The science education sector has just two sites. Relax the budget
    # and all other sectors, but require their choices to be fixed BEFORE
    # the supplier loss. The best of 21 x 21 pairs gives an upper bound.
    local = options.loc[options.scene == 6]
    sites = [g.index.to_numpy() for _, g in local.groupby("site")]
    assert [len(ids) for ids in sites] == [21, 21]
    scenarios = conditions[[g == 6 for _, g in names]].toarray()
    pairs = np.array(list(product(*sites)))
    values = scenarios[:, pairs].sum(axis=2).min(axis=0)
    floor = min(1., values.max())
    witness = pd.DataFrame(dict(first=options.option.to_numpy()[pairs[:, 0]],
                                second=options.option.to_numpy()[pairs[:, 1]],
                                worst_ratio=values, count=d))
    base, lo, hi = procurement_constraints(options)
    # Scale the service constraints to keep the MILP feasibility tolerance
    # small relative to the fractions in the independent enumeration.
    A = vstack([csr_matrix(base), 10000 * conditions], format="csc")
    cons = LinearConstraint(A, np.r_[lo, np.full(len(names), 10000 * floor)],
                            np.r_[hi, np.full(len(names), np.inf)])
    fit = milp(-options.normal.to_numpy(), integrality=np.ones(len(options)),
               bounds=Bounds(0, 1), constraints=cons, options={"mip_rel_gap": 1e-9})
    if not fit.success:
        raise RuntimeError(fit.message)
    x = np.rint(fit.x).astype(int)
    ratios = conditions @ x
    assert np.all(base @ x >= lo - 1e-7) and np.all(base @ x <= hi + 1e-7)
    assert abs(ratios.min() - floor) < 1e-9 and np.all(ratios <= site_max + 1e-9)
    assert abs(fit.fun + options.normal @ x) < 1e-5
    selected = options.loc[x == 1, ["site", "option"]].assign(count=d)
    stress = pd.DataFrame(names, columns=["failed", "sector"]).assign(
        count=d, retained=ratios, optimistic_bound=site_max)
    summary = dict(count=d, optimistic_bound=min(1., site_max.min()), guarantee=floor, realised=ratios.min(),
                   units=options.units @ x, normal=options.normal @ x,
                   gap_npv=fit.mip_gap)
    print(summary, flush=True)
    return selected, stress, summary, witness


if __name__ == "__main__":
    options = pd.read_csv(ROOT / "extension/options.csv")
    terms = pd.read_csv(ROOT / "extension/service_terms.csv")
    pd.testing.assert_frame_equal(options[["site", "option"]], terms[["site", "option"]])
    results = [optimise(options, terms, d) for d in (1, 2)]
    plans, scenarios, summaries, pairs = zip(*results)
    for name, frame in [("service_plans", pd.concat(plans)), ("service_stress", pd.concat(scenarios)),
                        ("service_frontier", pd.DataFrame(summaries)), ("two_sites", pd.concat(pairs))]:
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.11g", lineterminator="\n")
