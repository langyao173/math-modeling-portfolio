"""Price a service promise and choose one fleet for both disruptions."""
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

from outage import ROOT, OUT, procurement_constraints, outage_values
from protect_service import service_matrix
from joint import maximin


def matrices(o, service):
    values, ratios = [], []
    for d in (1, 2):
        terms = None if d == 1 else pd.read_csv(ROOT / "extension/interactions.csv")
        values.append(csr_matrix(outage_values(o, terms).to_numpy().T))
        ratios.append(service_matrix(o, service, d)[0])
    return values, ratios


def prices(o, ratios):
    """Maximum normal NPV at required service levels, no outage-value objective."""
    base, lo, hi = procurement_constraints(o)
    normal = o.normal.to_numpy()
    optimum = pd.read_csv(OUT / "frontier.csv").set_index("policy").at["nominal", "normal"]
    ceilings = pd.read_csv(OUT / "service_frontier.csv").set_index("count")
    rows, choices = [], []
    for d, matrix in enumerate(ratios, 1):
        ceiling = ceilings.at[d, "guarantee"]
        levels = list(np.arange(0, ceiling, .1)) + [ceiling]
        lhs = vstack([csr_matrix(base), 10000 * matrix], format="csc")
        for t in levels:
            fit = milp(-normal, integrality=np.ones(len(o)), bounds=Bounds(0, 1),
                       constraints=LinearConstraint(lhs, np.r_[lo, np.full(matrix.shape[0], 10000*t - 1e-7)],
                                                    np.r_[hi, np.full(matrix.shape[0], np.inf)]),
                       options={"mip_rel_gap": 1e-9})
            if not fit.success:
                raise RuntimeError(fit.message)
            x = np.rint(fit.x).astype(int)
            attained = (matrix @ x).min()
            assert attained >= t - 1e-8 and abs(fit.fun + normal @ x) < 1e-5
            loss = optimum - normal @ x
            if t == 0:
                assert abs(loss) < .0001
                optimum = normal @ x
                loss = 0.
            rows.append(dict(count=d, requested=t, guaranteed=attained, units=o.units @ x,
                             normal=normal @ x, cost=loss, loss_pct=100*loss/optimum, gap=fit.mip_gap))
            choices.append(o.loc[x == 1, ["site", "option"]].assign(count=d, requested=t))
            print("price", d, round(t, 5), round(loss, 4), flush=True)
    tab = pd.DataFrame(rows)
    tab["step_cost"] = tab.groupby("count").cost.diff()
    assert tab.step_cost.dropna().min() >= -1e-5
    return tab, pd.concat(choices)


def compromise(o, values, ratios):
    """Maximise the least fraction of the four separately attainable improvements."""
    base, lo, hi = procurement_constraints(o)
    normal = o.normal.to_numpy()
    key = pd.MultiIndex.from_frame(o[["site", "option"]])

    def choose(df):
        assert len(df) == df.site.nunique() == 36
        return key.isin(pd.MultiIndex.from_frame(df[["site", "option"]])).astype(int)

    fields = ["value_1", "value_2", "service_1", "service_2"]
    payoffs = values + ratios

    def measure(x):
        return np.array([(a @ x).min() for a in payoffs])

    single, pair, service = [pd.read_csv(OUT / name) for name in
                             ("selections.csv", "pair_selections.csv", "joint_plans.csv")]
    nominal = choose(single[single.policy == "nominal"])
    start = measure(nominal)
    rows, choices = [], []
    for cap in (.5, 1., 2.):
        label = f"cap_{cap:g}"
        candidates = [choose(df[df.policy == label]) for df in [single, pair]]
        candidates += [choose(service[(service["count"] == d) & (service.cap_pct == cap)]) for d in (1, 2)]
        ideal = np.diag(np.stack([measure(x) for x in candidates]))
        gain = ideal - start
        assert (gain > 0).all()
        # One site always contributes one option, so 1/36 per option is a
        # constant 1 for every feasible purchase. No probabilities enter.
        progress = [(a.toarray() - ref / 36.) / scale for a, ref, scale in zip(payoffs, start, gain)]
        floor = (normal @ nominal) * (1. - cap / 100)
        chosen, gap = maximin(csr_matrix(np.vstack(progress)),
                              csr_matrix(np.vstack([base, normal])), np.r_[lo, floor], np.r_[hi, np.inf])
        for name, x in zip(["nominal", *fields, "joint"], [nominal, *candidates, chosen]):
            observed = measure(x)
            fractions = (observed - start) / gain
            assert max(fractions) <= 1 + 1e-6 and normal @ x >= floor - 1e-5
            rows.append(dict(cap_pct=cap, objective=name, normal=normal @ x, units=o.units @ x,
                             **dict(zip(fields, observed)),
                             **dict(zip(["gain_" + f for f in fields], fractions)),
                             common=fractions.min(), binding=fields[fractions.argmin()],
                             gap=gap if name == "joint" else np.nan))
        assert rows[-1]["common"] >= max(r["common"] for r in rows[-6:]) - 1e-6
        choices.append(o.loc[chosen == 1, ["site", "option"]].assign(cap_pct=cap))
        print("common improvement", cap, rows[-1], flush=True)
    return pd.DataFrame(rows), pd.concat(choices)


if __name__ == "__main__":
    options = pd.read_csv(ROOT / "extension/options.csv")
    service = pd.read_csv(ROOT / "extension/service_terms.csv")
    pd.testing.assert_frame_equal(options[["site", "option"]], service[["site", "option"]])
    values, ratios = matrices(options, service)
    for name, frames in [("price", prices(options, ratios)), ("compromise", compromise(options, values, ratios))]:
        for suffix, table in zip(["", "_plans"], frames):
            table.to_csv(OUT / f"{name}{suffix}.csv", index=False, float_format="%.12g", lineterminator="\n")
