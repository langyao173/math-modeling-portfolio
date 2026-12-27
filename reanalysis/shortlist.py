"""Allocate exact circuit evaluations with absolute and within-pool proxy gaps."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
POOL = OUT.parents[1] / "lxb-noise-adaptive-quantum-compiler/results/extension/e4_candidate_pool.csv.gz"
EPS = 1e-10


def gaps(g):
    # All scales use only information available before an exact simulation.
    p = g.log_rel_proxy.to_numpy()
    gap = p.max() - p
    scales = dict(raw=1., std=p.std(ddof=1), span=np.ptp(p), median=np.median(gap),
                  iqr=np.quantile(p, .75)-np.quantile(p, .25), level=-p.max(),
                  mean=-p.mean(), gates=g.two_qubit.iloc[0])
    return {name: gap / max(scale, 1e-10) for name, scale in scales.items()}


def analyse():
    pool = pd.read_csv(POOL)
    groups, needs = {}, []
    for (suite, circuit), g in pool.groupby(["suite", "benchmark"]):
        if g.exact.isna().all():
            continue
        assert g.exact.notna().all()
        scores = g.exact.to_numpy()
        near = scores >= scores.max() - EPS
        gap = gaps(g)
        groups[suite, circuit] = scores, gap
        needs.append(dict(suite=suite, circuit=circuit, size=len(g),
                          **{name: v[near].min() for name, v in gap.items()}))
    needs = pd.DataFrame(needs)
    assert len(needs) == 57 and needs["size"].sum() == 1520
    rows = []
    for (suite, circuit), (scores, gap) in groups.items():
        training = needs[needs.suite != suite]
        threshold = training[list(gap)].max()
        # Ties expand a gap-based list. The fixed-k reference uses archive order.
        selections = {key: v <= threshold[key] for key, v in gap.items()}
        selections["union"] = selections["raw"] | selections["std"]
        selections["intersection"] = selections["raw"] & selections["std"]
        order = np.argsort(gap["raw"], kind="stable")
        for k in [1, 2, 3, 4]:
            selections[f"first_{k}"] = np.isin(np.arange(len(scores)), order[:k])
        for name, use in selections.items():
            best = scores[use].max()
            rows.append(dict(suite=suite, circuit=circuit, rule=name,
                             raw_limit=threshold.raw, std_limit=threshold["std"],
                             pool=len(scores), calls=use.sum(), exact=best, optimum=scores.max(),
                             regret=scores.max()-best, matched=best >= scores.max()-EPS))
    records = pd.DataFrame(rows)
    summary = records.groupby("rule").agg(circuits=("circuit", "size"), calls=("calls", "sum"),
        largest_list=("calls", "max"), matched=("matched", "sum"),
        worst=("regret", "max"), mean=("regret", "mean"))
    return {"shortlist": summary.reset_index(), "shortlist_circuits": records, "shortlist_thresholds": needs}


def structural(g, unit):
    """Ties count as a group. Reserve three ranks if a typical edge loss spans different gate counts."""
    d = (g.log_rel_proxy.max()-g.log_rel_proxy).to_numpy()
    mixed = np.ptp(g.two_qubit.to_numpy()[d <= unit]) > 0
    last = min(len(d), 3 if mixed else 1)-1
    return d <= np.partition(d, last)[last] + EPS


def by_count(g, unit):
    """Keep the best proxy tie in every two-qubit gate count within an edge of the leader."""
    d = (g.log_rel_proxy.max()-g.log_rel_proxy).to_numpy()
    local = g.groupby("two_qubit").log_rel_proxy.transform("max")
    return (d <= unit) & (local.to_numpy()-g.log_rel_proxy.to_numpy() <= EPS)


def transfer(training, stage):
    # Freeze both thresholds on the complete earlier archive before evaluating E6.
    limits = training[["raw", "std"]].max()
    rows = []
    if stage == "e9":
        data = pd.read_csv(POOL.with_name("e9_calibrations.csv"))
        pools = [("medium_shuffle",data)]
    elif stage == "e8":
        data = pd.read_csv(POOL.with_name("e8_networks.csv"))
        pools = [(size + ("_complete" if complete else "_new"), part)
                 for (size,complete),part in data.groupby(["backend","old_complete"])]
    else:
        names = ["small", "medium"]
        if stage == "e7":
            names += ["small_rotated", "medium_rotated"]
        pools = [(label, pd.read_csv(POOL.with_name(f"{stage}_{label}.csv"))) for label in names]
    for label, pool in pools:
        size = label.split("_")[0]
        backend = POOL.parents[2] / f"backends/{size}/{size}_snapshot_a.json"
        errors = json.loads(backend.read_text())["two_qubit_error"].values()
        unit = -np.log1p(-np.median(list(errors)))
        for circuit, g in pool.groupby("benchmark"):
            gap = gaps(g)
            order = np.argsort(gap["raw"], kind="stable")
            use = {key: gap[key] <= limits[key] for key in limits.index}
            use["union"] = use["raw"] | use["std"]
            use["all_ties"] = gap["raw"] <= EPS
            use["structural"] = structural(g, unit)
            use["combined"] = use["structural"] | use["union"]
            use["by_count"] = by_count(g, unit) | use["union"]
            for k in [1, 2, 3, 4]:
                use[f"first_{k}"] = np.isin(np.arange(len(g)), order[:k])
            scores = g.exact.to_numpy()
            assert np.isfinite(scores).all()
            for rule, selected in use.items():
                regret = scores.max() - scores[selected].max()
                rows.append(dict(backend=label, circuit=circuit, family=g.family.iat[0], rule=rule,
                                 pool=len(scores), calls=selected.sum(), regret=regret, matched=regret <= EPS))
    details = pd.DataFrame(rows)
    summary = details.groupby(["backend", "rule"]).agg(
        circuits=("circuit", "size"), candidates=("pool", "sum"), calls=("calls", "sum"),
        largest_list=("calls", "max"), matched=("matched", "sum"), worst=("regret", "max"),
        mean=("regret", "mean"))
    name = {"e6":"transfer", "e7":"structural", "e8":"network", "e9":"calibration"}[stage]
    return {name: summary.reset_index(), name + "_circuits": details}


if __name__ == "__main__":
    tables = analyse()
    for stage in ("e6", "e7", "e8", "e9"):
        tables.update(transfer(tables["shortlist_thresholds"], stage))
    for name, table in tables.items():
        table.to_csv(OUT / (name + ".csv"), index=False, float_format="%.14g", lineterminator="\n")
    print(tables["shortlist"].to_string(index=False))
    print(tables["transfer"].to_string(index=False))
    print(tables["structural"].to_string(index=False))
    print(tables["network"].to_string(index=False))
    print(tables["calibration"].to_string(index=False))
