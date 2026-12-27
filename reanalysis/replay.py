"""Reanalyse the eleven original entries from their published results, without network access."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reanalysis" / "results"


def read(project, filename):
    return pd.read_csv(ROOT / project / "results" / "extension" / filename)


def save(name, data):
    data.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")


def series():
    # Identical target years, paired by series, horizon and forecasting method.
    short, long = [read("apmcm2024-c-pet-industry", f"e3_demographic_L{k}_windows.csv.gz")
                   for k in (5, 7)]
    pair = short.merge(long, on=["sid", "method", "h"], suffixes=("5", "7"), validate="1:1")
    assert len(pair) == len(short) == len(long) == 1088 * 3 * 9
    np.testing.assert_allclose(pair.actual5, pair.actual7)
    pair["improved"] = pair.ape7 < pair.ape5 - 1e-12
    pair["worsened"] = pair.ape7 > pair.ape5 + 1e-12
    table = pair.groupby(["method", "h"]).agg(n=("sid", "size"), better=("improved", "sum"),
        worse=("worsened", "sum"), median_5=("ape5", "median"), median_7=("ape7", "median"),
        p90_5=("ape5", lambda x: x.quantile(.9)), p90_7=("ape7", lambda x: x.quantile(.9)),
        ols95_5=("ols955", "mean"), ols95_7=("ols957", "mean"))
    save("pets", table.reset_index())


def chip():
    df = read("apmcm2026-b-chip-microchannel", "e1_level_holdout.csv")
    levels = df.groupby("held_out")["level"]
    df["edge"] = (df.level == levels.transform("min")) | (df.level == levels.transform("max"))
    assert len(df) == 13 * 3 * 3
    rows = []
    for (model, target, edge), g in df.groupby(["model", "target", "edge"]):
        # Weight test grid points, not factor levels. Each point appears along
        # multiple axes, so there is no binomial standard error here.
        hit = g.pi95_coverage * g.n_test
        coverage = hit.sum() / g.n_test.sum() if hit.notna().all() else np.nan
        rmse = np.sqrt(np.average(g.rmse_over_range_pct**2, weights=g.n_test))
        rows.append(dict(model=model, target=target, edge=edge, levels=len(g),
                         predictions=g.n_test.sum(), coverage=coverage, rms_range_pct=rmse))
    save("chip", pd.DataFrame(rows))


def tournaments():
    df = read("apmcm2026-llm-a-worldcup", "e2_match_level_predictions.csv")
    keys = ["year", "match"]
    assert df.groupby(keys).size().eq(6).all() and df.groupby(keys).ngroups == 232
    assert df.groupby(keys).y.nunique().eq(1).all()
    probs = df[["p_home", "p_draw", "p_away"]].to_numpy()
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-8)
    np.testing.assert_allclose(-np.log(probs[np.arange(len(df)), df.y]), df.log_loss, atol=1e-7)
    scores = ["log_loss", "rps", "brier"]
    annual = df.groupby(["model", "year"])[scores].mean()
    results = {"match_weighted": df.groupby("model")[scores].mean(),
               "equal_cups": annual.groupby(level=0).mean()}
    for year in sorted(df.year.unique()):
        results[f"omit_{year}"] = df[df.year != year].groupby("model")[scores].mean()
        results[str(year)] = annual.xs(year, level="year").copy()
    for table in results.values():
        table["loss_minus_elo"] = table.log_loss - table.loc["Elo (ordered logit)", "log_loss"]
    save("worldcup", pd.concat(results, names=["weighting"]).reset_index())


def credit():
    df = read("fintechathon2026-credit-score-stability", "e3_stability_frontier.csv")
    # Stability and discrimination are the two objectives here. Keep event
    # responsiveness visible because the frontier does not constrain it.
    df["undominated"] = False
    for _, g in df.groupby("base_model"):
        assert len(g) == 17
        v = g[["auc_phase0_1", "worst_cohort_cvar95_pp"]].to_numpy() * [1, -1]
        diff = v[:, None, :] - v[None, :, :]
        dominates = (diff >= 0).all(2) & (diff > 0).any(2)
        df.loc[g.index, "undominated"] = ~dominates.any(0)
    save("credit", df[["base_model", "variant", "auc_phase0_1", "worst_cohort_cvar95_pp",
                       "undominated", "event_mean_change_pp", "shortfall_mean_change_pp"]])


def scheduling():
    project = "ising-challenge2026-datacenter-qubo"
    cert = json.loads((ROOT / project / "results/extension/e1_full_exact.json").read_text())
    runs = read(project, "e3_aligned_energy_runs.csv")
    opt = {"no peak cap": cert["primary"], "peak capped at submitted": cert["peak_guarded_primary"]}
    rows = []
    for (cap, energy), g in runs[runs["round"] == 11].groupby(["cap", "energy"]):
        assert g.seed.nunique() == len(g) == 8 and opt[cap]["mip_gap"] == 0
        gap = 100 * (g.F.to_numpy() / opt[cap]["objective"] - 1)
        assert gap.min() >= -1e-7
        for k in (1, 2, 4, 8):
            best = np.array([min(s) for s in combinations(gap, k)])
            rows.append(dict(cap=cap, energy=energy, restarts=k, subsets=len(best),
                             mean_gap_pct=best.mean(), p90_gap_pct=np.quantile(best, .9),
                             within_one_pct=(best <= 1).mean()))
    save("scheduling", pd.DataFrame(rows))


def compiler():
    project = "lxb-noise-adaptive-quantum-compiler"
    pool = read(project, "e4_candidate_pool.csv.gz")
    status = read(project, "e4_selection_headroom.csv")
    rows = []
    for (suite, circuit), g in pool.groupby(["suite", "benchmark"]):
        if g.exact.isna().all():
            continue
        assert g.exact.notna().all()
        # This is an offline oracle curve under a single scalar ranking.
        # Preserve generation order when the scalar score ties.
        ranked = g.sort_values("log_rel_proxy", ascending=False, kind="stable")
        ordered = ranked.exact.to_numpy()
        proxy = ranked.log_rel_proxy.to_numpy()
        is_best = ordered >= ordered.max() - 1e-10
        for k in (1, 2, 3, 4, 8, 16, 32):
            best = ordered[:k].max()
            cut = proxy[min(k, len(g)) - 1]
            above, boundary = proxy > cut, proxy == cut
            mandatory = is_best[above].any() or k - above.sum() > (boundary & ~is_best).sum()
            attainable = is_best[above | boundary].any()
            rows.append(dict(suite=suite, circuit=circuit, budget=k, scored=min(k, len(g)),
                             regret=ordered.max() - best, optimal=best >= ordered.max() - 1e-10,
                             any_tiebreak=mandatory, some_tiebreak=attainable))
    assert len(rows) == 7 * status.scored.sum() == 7 * 57
    assert pool.exact.count() == 1520
    save("compiler_circuits", pd.DataFrame(rows))
    data = pd.DataFrame(rows)
    assert (data.any_tiebreak <= data.optimal).all() and (data.optimal <= data.some_tiebreak).all()
    by_k = data.groupby("budget").agg(evaluations=("scored", "sum"), matched=("optimal", "sum"),
        minimum_matches=("any_tiebreak", "sum"), maximum_matches=("some_tiebreak", "sum"),
        mean_regret=("regret", "mean"), max_regret=("regret", "max"))
    save("compiler", by_k.reset_index())
    # Pick the shortest list covering the development suites, then apply
    # it unchanged to a disjoint suite with separately generated circuits.
    transfer = []
    for test in sorted(data.suite.unique()):
        train = data[data.suite != test]
        full = train.groupby("budget").any_tiebreak.all()
        k = full[full].index.min()
        held = data[(data.suite == test) & (data.budget == k)]
        transfer.append(dict(test=test, budget=k, circuits=len(held), matched=held.optimal.sum(),
                             minimum_matches=held.any_tiebreak.sum(), max_regret=held.regret.max(),
                             evaluations=held.scored.sum()))
    save("compiler_transfer", pd.DataFrame(transfer))


def chemistry():
    df = read("mathorcup2026-bigdata-a-beer", "e2_split_scores.csv")
    # Split 0 has a special role in the original paper. Keep it out of the
    # repeated-split comparison, as in the archived extension.
    attrs = df[df.split_seed != 0].set_index(["model", "split_seed"]).filter(regex="^r2::")
    delta = attrs.loc["fusion incl. style prior"] - attrs.loc["fusion of chemistry branches"]
    assert delta.shape == (10, 50) and delta.notna().all().all()
    table = pd.DataFrame(dict(mean_change=delta.mean(), splits_improved=(delta > 0).sum(),
                              worst=delta.min(), best=delta.max()))
    table.index = table.index.str.removeprefix("r2::")
    save("beer", table.rename_axis("attribute").reset_index())


def campaigns():
    rows = []
    for name, n in [("hillstrom", 20), ("lenta", 5), ("x5", 10)]:
        df = read("meituan2026-coupon-uplift", f"e2_{name}_scores.csv")
        qini = df.pivot(index="rep", columns="learner", values="qini")
        share = df.pivot(index="rep", columns="learner", values="share_top30")
        assert share.shape == qini.shape == (n, 9)
        for model in share.columns.drop(["random", "response"]):
            a, b = share[model] - share.response, qini[model] - qini.response
            assert a.notna().all() and b.notna().all()
            rows.append(dict(dataset=name, learner=model, splits=n, share_wins=(a > 0).sum(),
                             qini_wins=(b > 0).sum(), disagree=(a * b < 0).sum(),
                             mean_share_gain_pp=100 * a.mean(), mean_qini_gain=b.mean()))
    save("campaigns", pd.DataFrame(rows))


def dispatch():
    df = read("qpool-quantum-ridepooling", "e3_density_periods.csv.gz")
    assert len(df) == 1331 and df.opt.notna().all() and (df.opt >= 0).all()
    rows = []
    for run, g in df.groupby("run", sort=False):
        # Define eligibility using the archived device test. No assumption
        # about the objective a physical solver would actually achieve.
        fit = g.fits_device_rho_ge_1
        assert fit.dtype == bool and g.opt.sum() > 0
        rows.append(dict(run=run, periods=len(g), fitting=fit.sum(), share_periods=fit.mean(),
                         share_optimum=g.loc[fit, "opt"].sum() / g.opt.sum(),
                         share_candidates=g.loc[fit, "n_candidates"].sum() / g.n_candidates.sum(),
                         fit_nonempty=((g.n_after_reduction > 0) & fit).sum()))
    save("dispatch", pd.DataFrame(rows))


def restocking():
    df = read("shuwei2026-c-restocking", "e4_environment_conformal.csv")
    sets = []
    for split, g in df.groupby("split"):
        for rule, t in g.groupby("rule"):
            assert len(t) == t.environment_id.nunique() == 4
            c = t.coverage_all_horizons
            sets.append(dict(split=split, rule=rule, worst=c.min(), mean=c.mean(),
                             below_90=(c < .9).sum(), shortfall_pp=100 * (.9 - c).clip(lower=0).mean(),
                             radius=t.mean_radius_mm.mean()))
    table = pd.DataFrame(sets)
    common = table[table.rule.str.contains("online adaptation")]
    # Tuning uses validation environments only. Test-only and fixed rules
    # remain reported as reference points, outside the tuning pool.
    tune = common[common.split == "validation"].sort_values(["shortfall_pp", "radius", "rule"])
    table["chosen_online"] = table.rule == tune.iloc[0].rule
    save("restocking", table)


def transition():
    df = read("simulation-challenge2026-a-energy-transition", "e3_pipeline_recalibration.csv")
    index = ["throughput", "channels", "construction_delay_multiplier"]
    t = df.set_index(["scenario", *index])[["remaining_net_co2_2060_mt", "cumulative_unserved_twh"]]
    assert t.index.is_unique
    paired = t.loc["policy"] - t.loc["baseline"]
    assert len(paired) == 7 and paired.notna().all().all()
    paired.columns = ["policy_minus_baseline_mt", "policy_minus_baseline_twh"]
    changes = []
    for scenario in ("policy", "baseline"):
        change = t.loc[scenario] - t.loc[(scenario, "native", "pipeline+anchor", 1.0)]
        change.columns = [f"{scenario}_change_mt", f"{scenario}_change_twh"]
        changes.append(change)
    save("energy", pd.concat([paired, *changes], axis=1).reset_index())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for study in (series, chip, tournaments, credit, scheduling, compiler, chemistry, campaigns,
                  dispatch, restocking, transition):
        study()
        print(study.__name__, "OK")
