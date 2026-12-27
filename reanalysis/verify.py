"""Check public calculations directly, without official inputs, training or a solver."""
from itertools import combinations, product
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROBOT = ROOT / "math-weekly2026-robot-deployment"
BEER = ROOT / "mathorcup2026-bigdata-a-beer/second_round"


def read(folder, name):
    return pd.read_csv(folder / (name + ".csv"))


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-7)


def check_robot():
    out = ROBOT / "results/extension"
    options = read(ROBOT / "extension", "options").set_index(["site", "option"])
    service = read(ROBOT / "extension", "service_terms").set_index(["site", "option"])
    assert options.index.equals(service.index) and len(options) == 2488
    deltas = read(ROBOT / "extension", "interactions").set_index(["site", "option"])
    vendors = list(service.filter(regex="^M"))
    assert len(vendors) == 12

    def fleet(selected):
        assert sorted(selected.site) == list(range(36))
        idx = pd.MultiIndex.from_frame(selected[["site", "option"]])
        x = options.loc[idx]
        assert (x[["purchase", "maintenance", "first_year"]].sum() <= 1 + 1e-6).all()
        assert (x.groupby("scene").share_of_target.sum() >= 1 - 1e-6).all()
        return x

    for prefix, d in [("", 1), ("pair_", 2)]:
        summary = read(out, prefix + "frontier").set_index("policy")
        stress = read(out, prefix + "stress")
        assert len(stress) == 78 * len(summary)
        for label, group in read(out, prefix + "selections").groupby("policy"):
            x = fleet(group)
            close(x.normal.sum(), summary.at[label, "normal"])
            single = x[vendors].sum()
            adjust = deltas[deltas.index.isin(x.index)].groupby("pair").delta.sum()
            pair = {a + "+" + b: single[a] + single[b] - x.normal.sum() + adjust.get(a + "+" + b, 0)
                    for a, b in combinations(vendors, 2)}
            expected = pd.Series({**single.to_dict(), **pair})
            measured = stress[stress.policy == label].set_index("failed")
            close(measured.loc[expected.index, "npv"], expected)
            close(measured[measured["count"] == d].npv.min(), summary.at[label, "worst"])

    # Recompute the two-site upper bound and test citywide attainment without
    # relying on any stored solver objective or a commercial solver.
    summary = read(out, "service_frontier").set_index("count")
    local = service[options.scene == 6]
    groups = [g for _, g in local.groupby(level="site")]
    assert [len(g) for g in groups] == [21, 21]
    sectors = read(out, "service_stress").set_index(["failed", "sector"])
    for d, plan in read(out, "service_plans").groupby("count"):
        x = fleet(plan)
        close(x.normal.sum(), summary.at[d, "normal"])
        city = service.loc[x.index]
        bounds = []
        ratios = []
        for lost in combinations(vendors, d):
            live = [v for v in vendors if v not in lost]
            a, b = [np.minimum(g[live].sum(1), g.ceiling).to_numpy() for g in groups]
            bounds.append(a[:, None] + b)
            served = np.minimum(city[live].sum(1), city.ceiling).groupby(x.scene).sum()
            close(served, sectors.xs("+".join(lost)).sort_index().retained)
            ratios.append(served.min())
        ceiling = np.min(bounds, axis=0)
        close(ceiling.max(), min(ratios))
        close(ceiling.max(), summary.at[d, "guarantee"])
        archive = read(out, "two_sites")
        table = archive[archive["count"] == d].set_index(["first", "second"]).worst_ratio
        close(table.loc[list(product(range(21), repeat=2))], ceiling.ravel())
    # Compare both priorities at the same loss allowance. Score each fleet
    # directly, including the pair interaction and the site service ceiling.
    joint = read(out, "joint").set_index(["count", "cap_pct", "priority"])
    stress = read(out, "joint_stress").set_index(["count", "cap_pct", "priority", "failed"]).sort_index()
    assert len(joint) == 12 and len(stress) == 468 and stress.index.is_unique
    plans = read(out, "joint_plans")
    value_plans = {d: read(out, prefix + "selections") for d, prefix in [(1, ""), (2, "pair_")]}
    for (d, cap, rule), row in joint.iterrows():
        if rule == "service":
            selected = plans[(plans["count"] == d) & (plans.cap_pct == cap)]
        else:
            selected = value_plans[d][value_plans[d].policy == f"cap_{cap:g}"]
        x = fleet(selected)
        city = service.loc[x.index]
        observed = stress.loc[(d, cap, rule)]
        close(x.normal.sum(), row.normal)
        assert row.normal >= (1 - cap / 100) * 8602.040699 - 1e-5
        adjust = deltas[deltas.index.isin(x.index)].groupby("pair").delta.sum()
        for lost in combinations(vendors, d):
            key = "+".join(lost)
            live = [v for v in vendors if v not in lost]
            service_left = np.minimum(city[live].sum(1), city.ceiling).groupby(x.scene).sum()
            value = x[list(lost)].to_numpy().sum() - (d-1) * row.normal + adjust.get(key, 0)
            close(value, observed.at[key, "npv"])
            close(service_left.min(), observed.at[key, "guarantee"])
        close(observed.npv.min(), row.worst_npv)
        close(observed.guarantee.min(), row.guarantee)
    service_first, value_first = [joint.xs(k, level="priority") for k in ("service", "value")]
    assert (service_first.guarantee > value_first.guarantee).all()
    assert (service_first.worst_npv < value_first.worst_npv).all()

    # Recover the local optima's service levels and the common resource bound
    # from the actual site selections, independently of the optimisation code.
    keys = ["count", "sector", "first_pct", "last_pct"]
    budget = ["purchase","maintenance","first_year"]
    menu = read(out,"menu")
    plans = read(out,"menu_plans").merge(options.reset_index(),on=["site","option"],validate="m:1")
    assert plans.sector.eq(plans.scene).all()
    assert not plans.duplicated(keys+["site"]).any()
    cols = budget+["normal","units"]
    close(plans.groupby(keys)[cols].sum(),menu.set_index(keys).sort_index()[cols])
    for (d,sector), rows in menu.groupby(["count","sector"]):
        assert rows.first_pct.iat[0] == 0
        np.testing.assert_array_equal(rows.first_pct.to_numpy()[1:],rows.last_pct.to_numpy()[:-1]+1)
        assert (rows.normal.diff().dropna() <= 1e-6).all()
    for d in [1,2]:
        selected = plans[plans["count"]==d]
        table = menu[menu["count"]==d]
        idx = pd.MultiIndex.from_frame(selected[["site","option"]])
        city = service.loc[idx]
        mask = np.array([[v not in lost for v in vendors] for lost in combinations(vendors,d)])
        surviving = np.minimum(city[vendors].to_numpy() @ mask.T,city.ceiling.to_numpy()[:,None])
        grouped = pd.DataFrame(surviving,index=pd.MultiIndex.from_frame(selected[keys]))
        close(grouped.groupby(level=keys).sum().min(axis=1),table.set_index(keys).sort_index().attained)
        assert (table.attained >= table.last_pct/100-1e-8).all()
        high = table.groupby("sector")[budget].max().sum()
        bounds = read(out,"budget_bound").set_index(["count","max_requested"]).loc[(d,100)]
        close(high,bounds[budget].astype(float))
        assert (high<1).all() and (table.groupby("sector").last_pct.max()+1).prod()==bounds.combinations
    quotes = read(out,"price")
    for row in quotes.itertuples():
        target = row.requested*100
        if abs(target-round(target)) < 1e-8:
            match = menu[(menu["count"]==row.count) & (menu.first_pct<=round(target)) &
                         (menu.last_pct>=round(target))]
            assert match.sector.nunique()==len(match)==7
            close(match.normal.sum(),row.normal)
            close(row.normal+row.cost,8602.040699376297)

    compromise = read(out,"compromise").set_index(["cap_pct","objective"])
    for cap,plan in read(out,"compromise_plans").groupby("cap_pct"):
        x = fleet(plan)
        city = service.loc[x.index]
        row = compromise.loc[(cap,"joint")]
        close(x.normal.sum(),row.normal)
        assert x.normal.sum() >= (1-cap/100)*8602.040699376297-1e-6
        adjust = deltas[deltas.index.isin(x.index)].groupby("pair").delta.sum()
        relative = []
        for d in [1,2]:
            values,ratios = [],[]
            for failed in combinations(vendors,d):
                live = [v for v in vendors if v not in failed]
                values.append(x[list(failed)].to_numpy().sum()-(d-1)*x.normal.sum()+adjust.get("+".join(failed),0))
                ratios.append(np.minimum(city[live].sum(1),city.ceiling).groupby(x.scene).sum().min())
            for field,value in [(f"value_{d}",min(values)),(f"service_{d}",min(ratios))]:
                close(value,row[field])
                base = compromise.at[(cap,"nominal"),field]
                relative.append((value-base)/(compromise.at[(cap,field),field]-base))
        close(min(relative),row.common)

    archive = ROBOT / "results"
    points = read(archive, "q3_pareto_front")
    objectives = points.columns[1:5].tolist()
    for folder, expected, common in [(archive, 2859, 2859), (archive / "replay", 2884, 2511),
                                     (archive / "replay_pinned", 2859, 2859)]:
        result = json.loads((folder / "q3_summary.json").read_text(encoding="utf-8"))
        exact = read(folder, "q3_exact_front3")
        assert len(exact) == 1672 and exact.equals(read(archive, "q3_exact_front3"))
        plan = read(folder, "q3_plan_N")
        assert plan.units.sum() == 37 and plan.equals(read(archive, "q3_plan_N"))
        current = read(folder, "q3_pareto_front")
        assert len(current) == expected == result["合并与认证"]["最终规模"]
        assert len(points.merge(current, on=objectives, validate="1:1")) == common
        if folder.name == "replay_pinned":
            def ordered(table):
                return table.sort_values(objectives).iloc[:, 1:].reset_index(drop=True)
            assert ordered(points).equals(ordered(current))
        close(result["推荐方案"]["净现值"], 8602.040699376297)


def check_beer():
    out = BEER / "results/extension"
    for source, result in [("risks", "screening"), ("risks_rerun", "rerun_screening")]:
        p = read(BEER / "extension", source)
        assert len(p) == 750 and p.groupby("repeat").event.sum().eq(59).all()
        summary = read(out, result).set_index(["scenario", "slots"])
        for scenario in summary.index.get_level_values(0).unique():
            columns = [c for c in p if c == scenario or c.startswith(scenario + "_d")]
            for k in (5, 10, 15, 20, 25):
                hits = []
                for c in columns:
                    chosen = p.sort_values([c, "item"], ascending=[False, True]).groupby(["repeat", "fold"]).head(k)
                    assert len(chosen) == 15 * k
                    hits.append(chosen.event.sum() / 3)
                close(np.mean(hits), summary.at[(scenario, k), "hits"])
    for layout in ["original","style"]:
        folder = out / "acquisition"
        batches = read(folder,layout+"_batches")
        assert (batches.hits == batches.initial+batches.gained-batches.lost).all()
        keys = ["slots","rule","queries"]
        by_draw = batches.groupby(keys+["repeat","draw"]).hits.sum()
        by_repeat = by_draw.groupby(keys+["repeat"]).mean()
        compare = by_repeat.groupby(keys).agg(["mean","min","max"])
        stored = read(folder,layout+"_summary").set_index(keys).sort_index()
        assert compare.index.equals(stored.index)
        close(compare,stored[["hits","minimum","maximum"]])


def check_panels():
    keys = ["repeat", "fold", "item"]
    reference = read(BEER / "extension", "risks_rerun").set_index(keys).sort_index()
    meta = read(BEER / "data/derived", "chemical_metadata")
    for prefix, path in [("", BEER / "extension"), ("matched_", BEER / "extension/matched")]:
        design = np.loadtxt(path / "panels.csv", delimiter=",", dtype=int)
        assert design.shape == (100, 70) and np.unique(design, axis=0).shape[0] == 100
        assert (np.diff(design, axis=1) > 0).all() and 0 <= design.min() <= design.max() < 231
        np.testing.assert_array_equal(design[0], np.flatnonzero(meta.calibrated_sheet_available))
        if prefix:
            for row in design:
                np.testing.assert_array_equal(row[meta.missing_n.values[row] > 0],
                                              design[0][meta.missing_n.values[design[0]] > 0])
        panel = read(path, "panel_scores").set_index(keys).sort_index()
        assert panel.index.equals(reference.index) and panel.shape == (750, 100)
        close(panel.p00, reference.blk_calibrated70)
        observed = read(BEER / "results/extension", prefix + "panel_batches")
        assert len(observed) == 7500
        summary = read(BEER / "results/extension", prefix + "panel_summary").set_index("slots")
        ranked = panel.groupby(level=[0, 1]).rank(method="first", ascending=False)
        for k in (5, 10, 15, 20, 25):
            hits = (ranked <= k).mul(reference.event, axis=0).groupby(level=[0, 1]).sum()
            stored = observed[observed.slots == k].pivot(index=["repeat", "fold"], columns="panel", values="hits")
            close(hits, stored)
            totals = hits.sum()
            close(totals.p00 / 3, summary.at[k, "reference"])
            controls = totals.drop("p00")
            close(controls.mean() / 3, summary.at[k, "mean"])
            for relation, label in [(np.less, "worse"), (np.equal, "tied"), (np.greater, "better")]:
                assert relation(controls, totals.p00).sum() == summary.at[k, label]


def check_previous():
    results = ROOT / "reanalysis/results"
    assert read(results, "campaigns").disagree.sum() == 39
    curve = read(results, "compiler").set_index("budget")
    assert curve.at[3, "maximum_matches"] == 56 and curve.at[4, "minimum_matches"] == 57
    transfer = read(results, "compiler_transfer").set_index("test")
    assert transfer.matched.sum() == 56 and transfer.at["S2_qasmbench", "budget"] == 3
    assert (read(results, "beer").mean_change > 0).sum() == 31
    assert (read(results, "energy").filter(regex="^policy_minus") < 0).all().all()
    assert read(results, "dispatch").periods.sum() == 1331
    assert read(results, "credit").groupby("base_model").undominated.sum().eq(6).all()
    assert read(results, "restocking").chosen_online.sum() == 2
    assert read(results, "scheduling").query("restarts == 4").subsets.eq(70).all()
    assert read(results, "pets").query("method == 'linear' and h == 3").better.item() == 513
    assert read(results, "chip").groupby(["model", "target"]).predictions.sum().eq(240).all()
    x = read(results, "worldcup").pivot(index="weighting", columns="model", values="log_loss")
    diff = x["combined logit (contest features + Elo)"] - x["contest features, refit"]
    assert diff.match_weighted < 0 < diff.equal_cups


def check_chip():
    from chip_rounding import check
    from chip_decision import analyse

    check()
    frame, comparisons = analyse()
    results = ROOT / "reanalysis/results"
    pd.testing.assert_frame_equal(frame, read(results, "chip_decision"))
    pd.testing.assert_frame_equal(comparisons, read(results, "chip_contrasts"))
    assert frame.original.max() == 2407 and frame.original.idxmax() == 311
    winners = frame[frame.upper >= frame.lower.max()]
    assert winners.candidate.tolist() == [311, 312]
    assert winners.lower.eq(2406).all() and winners.upper.eq(2406).all()


def check_daily_bound():
    """Check the saved announcements and the entropy witnesses without fitting."""
    from tournament import inputs, OUT, PROB

    calendar, _, p = inputs()
    logs = read(OUT, "adaptive_paths")
    forecasts = read(OUT, "adaptive_predictions")
    laws = json.loads((OUT/"adaptive_witnesses.json").read_text(encoding="utf-8"))
    assert len(logs) == 4*82 and len(forecasts) == 4*232
    for name, rows in logs.groupby("method"):
        k = int(name.split("_")[0])
        issued = forecasts[forecasts.method == name].reset_index(drop=True)
        pd.testing.assert_frame_equal(issued[["year", "match", "date", "y"]], calendar)
        q = issued[PROB].to_numpy()
        np.testing.assert_allclose(q.sum(1), 1, rtol=0, atol=1e-12)
        year = None
        for day, (date, g) in zip(rows.itertuples(), calendar.groupby("date"), strict=True):
            if year is None or (name.endswith("reset") and day.year != year):
                history, spent, temp = np.zeros(k), 0., 1.
            assert day.date == date and day.previous == temp <= day.temperature <= 6
            year, temp = day.year, day.temperature
            ix, outcome = g.index.to_numpy(), g.y.to_numpy()
            products = np.array(list(product(range(3), repeat=len(g))))
            new = history - np.log(p[ix, :k, products]).sum(1)
            value = lambda t: t*(np.log(k)-np.logaddexp.reduce(-new/t, axis=1))
            excess = spent - np.log(q[ix, products]).sum(1) - value(temp)
            assert excess.max() < 1e-9
            lower = day.previous
            if date in laws[name]:
                law = laws[name][date]
                ids, prob, t = law["support"], np.array(law["probability"]), law["at"]
                assert (prob >= 0).all() and abs(prob.sum()-1) < 1e-12
                marginal = np.tensordot(prob, np.eye(3)[products[ids]], axes=1)
                entropy = -np.sum(marginal * np.log(marginal))
                v = value(t)[ids]
                weights = np.exp((v[:, None]-new[ids])/t)/k
                slope = (v-(weights*new[ids]).sum(1))/t
                lower = max(lower, t+(spent+entropy-prob@v)/(prob@slope))
            assert abs(temp-lower) < 1e-7
            spent -= np.log(q[ix, outcome]).sum()
            history -= np.log(p[ix, :k, outcome]).sum(0)
            assert abs(spent-history.min()-day.regret) < 1e-9
            assert day.regret <= temp*np.log(k)+1e-9


if __name__ == "__main__":
    check_previous()
    check_daily_bound()
    check_chip()
    check_robot()
    check_beer()
    check_panels()
    print("Checked archive calculations, daily bounds, service prices, joint decisions and assay summaries.")
