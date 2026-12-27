"""Reconstruct each chosen portfolio from the workbook, including two simultaneous outages."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension"
sys.path.insert(0, str(ROOT / "code"))
import opt_core as model


def check(prefix="", designed_for=1):
    inst = model.build_instance()
    options = model.station_configs(inst, keep_all=True)
    makers = model.P["厂商"].to_numpy()
    suppliers = sorted(set(makers))
    floors = model.reach_bound(inst)[1]
    expected = pd.read_csv(OUT / f"{prefix}outages.csv").set_index(["policy", "supplier"])
    frontier = pd.read_csv(OUT / f"{prefix}frontier.csv").set_index("policy")
    rows = []
    for policy, choices in pd.read_csv(OUT / f"{prefix}selections.csv").groupby("policy", sort=False):
        choices = choices.sort_values("site")
        assert choices.site.tolist() == list(range(model.NS))
        x = model.choice_to_x(options, choices.option.to_numpy())
        initial = model.evaluate_x(inst, x)
        assert np.all(initial["cg"] >= floors - 1e-6)
        assert initial["net"] <= model.mb.BUY_SHARE * model.mb.BUDGET
        assert initial["om1"] <= model.mb.OM1_CAP
        assert initial["site_fix"] + initial["net"] + initial["om1"] <= model.mb.BUDGET
        assert abs(initial["npv"] - frontier.at[policy, "normal"]) < 1e-4
        for count in (1, 2):
            for lost in combinations(suppliers, count):
                left = x.copy()
                left[:, np.isin(makers, lost)] = 0
                after = model.evaluate_x(inst, left)
                npv = model.ANNUITY * after["labor_saved"] - initial["f2"]
                if count == designed_for:
                    assert abs(npv - expected.at[(policy, "+".join(lost)), "npv"]) < 1e-4
                rows.append(dict(policy=policy, failed="+".join(lost), count=count,
                                 npv=npv, coverage=after["cov_all"],
                                 sectors_below_floor=int((after["cg"] < floors - 1e-6).sum())))
    result = pd.DataFrame(rows)
    assert len(result) == 78 * len(frontier)
    result.to_csv(OUT / f"{prefix}stress.csv", index=False, float_format="%.10g", lineterminator="\n")
    print(result.groupby(["policy", "count"], sort=False)[["npv", "coverage"]].min().round(3))


def check_service():
    inst = model.build_instance()
    options = model.station_configs(inst, keep_all=True)
    makers = model.P["厂商"].to_numpy()
    floors = model.reach_bound(inst)[1]
    expected = pd.read_csv(OUT / "service_stress.csv").set_index(["failed", "sector"])
    bounds = pd.read_csv(OUT / "service_limits.csv").set_index(["failed", "sector"])
    summary = pd.read_csv(OUT / "service_frontier.csv").set_index("count")
    for d, plan in pd.read_csv(OUT / "service_plans.csv").groupby("count"):
        x = model.choice_to_x(options, plan.sort_values("site").option.to_numpy())
        normal = model.evaluate_x(inst, x)
        assert abs(normal["npv"] - summary.at[d, "normal"]) < 1e-5
        assert np.all(normal["cg"] >= floors - 1e-8)
        assert normal["net"] <= model.mb.BUY_SHARE * model.mb.BUDGET
        assert normal["om1"] <= model.mb.OM1_CAP
        assert normal["site_fix"] + normal["net"] + normal["om1"] <= model.mb.BUDGET
        for lost in combinations(sorted(set(makers)), d):
            left = x.copy()
            left[:, np.isin(makers, lost)] = 0
            observed = model.evaluate_x(inst, left)["cg"]
            key = "+".join(lost)
            recorded = expected.xs(key).sort_index()
            np.testing.assert_allclose(observed, recorded.retained * floors, atol=1e-9, rtol=0)
            np.testing.assert_allclose(bounds.xs(key).sort_index().ceiling,
                                       recorded.optimistic_bound * floors, atol=1e-9, rtol=0)
        print("verified", d, "supplier losses", summary.at[d, "guarantee"])


def check_joint():
    inst = model.build_instance()
    options = model.station_configs(inst, keep_all=True)
    makers = model.P["厂商"].to_numpy()
    floors = model.reach_bound(inst)[1]
    summary = pd.read_csv(OUT / "joint.csv").set_index(["count", "cap_pct", "priority"])
    plans = pd.read_csv(OUT / "joint_plans.csv")
    nominal = pd.read_csv(OUT / "frontier.csv").set_index("policy").at["nominal", "normal"]
    rows = []
    for (d, cap, priority), row in summary.iterrows():
        if priority == "service":
            selection = plans[(plans["count"] == d) & (plans.cap_pct == cap)]
        else:
            source = pd.read_csv(OUT / ("selections.csv" if d == 1 else "pair_selections.csv"))
            selection = source[source.policy == f"cap_{cap:g}"]
        assert sorted(selection.site) == list(range(model.NS))
        x = model.choice_to_x(options, selection.sort_values("site").option.to_numpy())
        normal = model.evaluate_x(inst, x)
        assert abs(normal["npv"] - row.normal) < 1e-5
        assert normal["npv"] >= nominal * (1 - cap / 100) - 1e-5
        assert np.all(normal["cg"] >= floors - 1e-8)
        assert normal["net"] <= model.mb.BUY_SHARE * model.mb.BUDGET
        assert normal["om1"] <= model.mb.OM1_CAP
        assert normal["site_fix"] + normal["net"] + normal["om1"] <= model.mb.BUDGET
        for lost in combinations(sorted(set(makers)), d):
            left = x.copy()
            left[:, np.isin(makers, lost)] = 0
            after = model.evaluate_x(inst, left)
            ratios = after["cg"] / floors
            rows.append(dict(count=d, cap_pct=cap, priority=priority, failed="+".join(lost),
                             worst_sector=int(ratios.argmin()), guarantee=ratios.min(),
                             npv=model.ANNUITY * after["labor_saved"] - normal["f2"]))
    full = pd.DataFrame(rows)
    assert len(full) == 6 * 78
    observed = full.groupby(["count", "cap_pct", "priority"]).min().loc[summary.index]
    np.testing.assert_allclose(observed.npv, summary.worst_npv, atol=1e-5, rtol=0)
    np.testing.assert_allclose(observed.guarantee, summary.guarantee, atol=1e-9, rtol=0)
    full.to_csv(OUT / "joint_stress.csv", index=False, float_format="%.11g", lineterminator="\n")
    print("verified all", len(full), "joint comparisons")


if __name__ == "__main__":
    check()
    check("pair_", 2)
    check_service()
    check_joint()
