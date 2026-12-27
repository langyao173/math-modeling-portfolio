"""Hold the normal loss allowance fixed and price priority for minimum service."""
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, vstack

from outage import ROOT, OUT, procurement_constraints, outage_values
from protect_service import service_matrix


def maximin(payoff, base, lo, hi):
    m, n = payoff.shape
    lhs = vstack([hstack([base, csr_matrix((len(lo), 1))]),
                  hstack([payoff, -np.ones((m, 1))])], format="csc")
    result = milp(np.r_[np.zeros(n), -1.0], integrality=np.r_[np.ones(n), 0],
                  bounds=Bounds(np.r_[np.zeros(n), -np.inf], np.r_[np.ones(n), np.inf]),
                  constraints=LinearConstraint(lhs, np.r_[lo, np.zeros(m)], np.r_[hi, np.full(m, np.inf)]),
                  options={"mip_rel_gap": 1e-8})
    if not result.success:
        raise RuntimeError(result.message)
    x = np.rint(result.x[:n]).astype(int)
    assert np.all(base @ x >= lo - 1e-6) and np.all(base @ x <= hi + 1e-6)
    assert abs((payoff @ x).min() + result.fun) < 1e-5
    return x, result.mip_gap


def joint(options, service, d):
    prefix = "" if d == 1 else "pair_"
    front = pd.read_csv(OUT / (prefix + "frontier.csv")).set_index("policy")
    plans = pd.read_csv(OUT / (prefix + "selections.csv"))
    normal = options.normal.to_numpy()
    keys = pd.MultiIndex.from_frame(options[["site", "option"]])
    base, lo, hi = procurement_constraints(options)
    base = csr_matrix(np.vstack([base, normal]))
    hi = np.r_[hi, np.inf]
    service_rows, names = service_matrix(options, service, d)
    values = outage_values(options, None if d == 1 else pd.read_csv(ROOT / "extension/interactions.csv"))
    money = csr_matrix(values.to_numpy().T)
    assert set(values.columns) == {scenario for scenario, sector in names}
    scaled = 10000 * service_rows
    records, choices = [], []
    for cap in (.5, 1, 2):
        label = f"cap_{cap:g}"
        nominal = plans[plans.policy == "nominal"]
        optimum = normal @ keys.isin(pd.MultiIndex.from_frame(nominal[["site", "option"]]))
        floor = optimum * (1 - cap / 100)
        lb = np.r_[lo, floor]
        # First maximise the minimum sector ratio. Among plans attaining it,
        # maximise the worst NPV. Both objectives use the same outage set.
        best, gap_s = maximin(scaled, base, lb, hi)
        threshold = (scaled @ best).min()
        chosen, gap_v = maximin(money, vstack([base, scaled], format="csr"),
                                np.r_[lb, np.full(scaled.shape[0], threshold - 1e-7)],
                                np.r_[hi, np.full(scaled.shape[0], np.inf)])
        reference = plans[plans.policy == label]
        old = keys.isin(pd.MultiIndex.from_frame(reference[["site", "option"]])).astype(int)
        assert np.isclose((money @ old).min(), front.at[label, "worst"], rtol=1e-8)
        assert (money @ chosen).min() <= (money @ old).min() + 1e-4
        assert (scaled @ chosen).min() >= (scaled @ old).min() - 1e-6
        for priority, x in [("value", old), ("service", chosen)]:
            ratios = service_rows @ x
            outage, sector = names[ratios.argmin()]
            rec = dict(count=d, cap_pct=cap, priority=priority, normal=normal @ x,
                       worst_npv=(money @ x).min(), guarantee=ratios.min(), units=options.units @ x,
                       service_outage=outage, sector=sector,
                       service_gap=gap_s if priority == "service" else np.nan,
                       npv_gap=gap_v if priority == "service" else front.at[label, "mip_gap"])
            records.append(rec)
            print(d, cap, priority, round(rec["guarantee"], 6), round(rec["worst_npv"], 3), flush=True)
        choices.append(options.loc[chosen == 1, ["site", "option"]].assign(count=d, cap_pct=cap))
    return pd.DataFrame(records), pd.concat(choices)


if __name__ == "__main__":
    options = pd.read_csv(ROOT / "extension/options.csv")
    service = pd.read_csv(ROOT / "extension/service_terms.csv")
    pd.testing.assert_frame_equal(options[["site", "option"]], service[["site", "option"]])
    summaries, plans = zip(*(joint(options, service, d) for d in (1, 2)))
    for name, data in [("joint", summaries), ("joint_plans", plans)]:
        pd.concat(data).to_csv(OUT / f"{name}.csv", index=False, float_format="%.11g", lineterminator="\n")
