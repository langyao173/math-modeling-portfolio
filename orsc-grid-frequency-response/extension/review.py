"""Recompute the paired comparisons from the published event and daily counts."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension"


def summarize(daily):
    rows = []
    for source, part in daily.groupby("source"):
        val = part[(part.split == "validation") & part.rule.str.startswith("gain_")]
        totals = val.groupby("rule")[["minutes", "energy"]].sum()
        test = part[part.split == "test"]
        rules = [("none", "gain_0"), ("full", "gain_1"), ("droop", "droop")]
        # One series has a gap throughout the prespecified validation month.
        # Leave its selected result undefined. Do not borrow test hours.
        if not totals.empty:
            chosen = totals.sort_values(["minutes", "energy", "rule"]).index[0]
            rules.append(("validated", chosen))
        for method, rule in rules:
            g = test[test.rule == rule].set_index("day")
            ref = test[test.rule == "gain_0"].set_index("day")
            assert g.hours.equals(ref.hours)
            delta = g.minutes - ref.minutes
            rows.append(dict(source=source, method=method, rule=rule,
                             val_hours=val[val.rule == "gain_0"].hours.sum(), test_hours=g.hours.sum(),
                             minutes=g.minutes.sum(), change=delta.sum(), area=g.area.sum(), energy=g.energy.sum(),
                             days_better=(delta < 0).sum(), days_worse=(delta > 0).sum()))
    return pd.DataFrame(rows)


def select_control(totals):
    """Choose once per source across three validation gains. Never switch by test gain."""
    records = []
    for source, part in totals[totals["tail"] == .05].groupby("source"):
        val = part[(part.split == "validation") & (part.rule != "none")]
        assert val.groupby("rule").gain.nunique().eq(3).all()
        risks = val.groupby("rule").agg(peak=("minutes", "max"), mean=("minutes", "mean"),
                                         effort=("effort", "mean"))
        ranked = risks.sort_values(["peak", "mean", "effort"])
        affordable = ranked[ranked.effort <= risks.at["droop", "effort"]]
        strategies = {"minimax": ranked.index[0], "limited": affordable.index[0]}
        test = part[part.split == "test"]
        for name in ["none", "plan", "droop", "band", "project", "selective"]:
            strategies[name] = name
        for choice, rule in strategies.items():
            chosen = test[test.rule == rule].copy()
            assert len(chosen) == 3
            chosen["choice"] = choice
            records.append(chosen)
    return pd.concat(records, ignore_index=True)

TAGS = ["mode","method","price","adaptive"]


def select_effort(validation):
    # Use the same setting at all three gains for this record and quarter.
    scores = validation.groupby(TAGS,as_index=False).agg(
        worst=("minutes","max"),mean=("minutes","mean"),effort=("effort","mean"))
    ranked = scores.sort_values(["worst","mean","effort","method","price","adaptive"])
    result = {row["mode"]:tuple(row[TAGS]) for _,row in ranked.drop_duplicates("mode").iterrows()}
    result["selected"] = tuple(ranked.iloc[0][TAGS])
    result["equal"] = ("blend",8,0.,False)
    return result


def effort_summary():
    validation = pd.read_csv(OUT / "effort_training.csv")
    periods = pd.read_csv(OUT / "effort_periods.csv")
    keys = ["source","lag_days","budget"]
    groups = periods.groupby(keys)
    assert len(groups) == 96
    for key, part in validation.groupby(keys):
        choices = select_effort(part)
        test = groups.get_group(key)
        assert len(test) == len(choices)*3
        for label,settings in choices.items():
            t = test[test.choice==label]
            assert set(t.gain) == {7,14,28}
            assert all(tuple(values)==settings for values in t[TAGS].to_numpy())
    assert (periods.effort <= periods.hours*periods.budget+1e-7).all()
    fields = ["hours","starts","minutes","area","effort","saturated","active"]
    totals = periods.groupby(["budget","gain","choice"],as_index=False)[fields].sum()
    assert totals.hours.eq(50166).all()
    pd.testing.assert_frame_equal(totals,pd.read_csv(OUT/"effort_summary.csv"),check_dtype=False)
    return totals


def event_summary(events):
    assert len(events) == events.event_id.nunique() == 593
    assert events.same_scenarios.all() and np.array_equal(events.archive, events.replay)
    np.testing.assert_array_equal(events.no_alarm_no_action,
                                  np.where(events.matched, events.replay, events.baseline))
    prior = events[events.prior_windows >= 30]
    assert prior.shape[0] == 412
    rows = []
    for group, rules in [(events, ["archive", "no_alarm_no_action"]),
                         (prior, ["all_labelled", "prior_labelled", "prior_initial"])]:
        use = group.baseline > 0
        for rule in rules:
            assert group[rule].notna().all()
            delta = group.baseline - group[rule]
            rows.append(dict(rule=rule, events=len(group), positive=int(use.sum()),
                             baseline=int(group.baseline.sum()), minutes=int(group[rule].sum()),
                             event_mean=(delta[use] / group.baseline[use]).mean(),
                             pooled=delta.sum()/group.baseline.sum(), better=int((delta > 0).sum()),
                             worse=int((delta < 0).sum()), new_minutes=int(group.loc[~use, rule].sum())))
    return pd.DataFrame(rows)


def aggregate(source=OUT):
    earlier = pd.read_csv(source / "rolling.csv")
    latest = pd.read_csv(source / "feedback.csv").assign(lag_days=0)
    raw = pd.concat([earlier, latest], ignore_index=True)
    raw = raw[raw["tail"] == .05]
    assert raw.groupby(["lag_days", "source", "split", "gain"]).rule.nunique().eq(10).all()
    assert raw.groupby(["lag_days", "source", "split"]).hours.nunique().eq(1).all()
    assert raw[raw.split == "validation"].hours.min() > 0
    chosen = pd.concat([select_control(d) for _, d in raw.groupby("lag_days")], ignore_index=True)
    saved = pd.concat([pd.read_csv(source / "rolling_choices.csv"),
                       pd.read_csv(source / "policy.csv").assign(lag_days=0)], ignore_index=True)
    sort = ["lag_days", "source", "choice", "gain"]
    fields = sort+["rule", "hours", "minutes", "area", "effort"]
    def ordered(d):
        return d[fields].sort_values(sort).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(chosen), ordered(saved), check_dtype=False)
    assert chosen.groupby(["lag_days", "source", "choice"]).rule.nunique().eq(1).all()
    selected = chosen[chosen.choice.isin(["minimax", "limited"])]
    test = pd.concat([raw[raw.split == "test"].assign(choice=lambda df: df.rule), selected])
    cols = ["hours", "minutes", "area", "effort"]
    summary = test.groupby(["gain", "choice"], as_index=False)[cols].sum()
    assert summary.hours.eq(50166).all()
    summary["minutes_per_1000_hours"] = 1000*summary.minutes / summary.hours
    table = test[test.gain == 14].pivot(index=["source", "lag_days"], columns="choice", values="minutes")
    assert table.shape == (24, 12) and table.notna().all().all()
    return summary, table.reset_index()


if __name__ == "__main__":
    daily = pd.read_csv(OUT / "daily.csv")
    rebuilt = summarize(daily)
    pd.testing.assert_frame_equal(rebuilt, pd.read_csv(OUT / "chronological.csv"), check_dtype=False)
    hourly = pd.read_csv(OUT / "feedback_days.csv")
    keys = ["split", "source", "tail", "gain", "rule"]
    sums = hourly.groupby(keys, as_index=False)[["hours", "starts", "minutes", "area",
                                                "effort", "saturated", "active"]].sum()
    pd.testing.assert_frame_equal(sums, pd.read_csv(OUT / "feedback.csv"), check_dtype=False)
    event = event_summary(pd.read_csv(OUT / "events.csv"))
    overall, sources = aggregate()
    constrained = effort_summary()
    print(constrained[(constrained.gain == 14) & (constrained.budget==4.5)].round(2).to_string(index=False))
    for name, tab in [("event_summary", event), ("overall", overall), ("by_period", sources)]:
        tab.to_csv(OUT / (name+".csv"), index=False, float_format="%.12g", lineterminator="\n")
    print(overall[overall.gain == 14].round(2).to_string(index=False))
    print(event.round(4).to_string(index=False))
