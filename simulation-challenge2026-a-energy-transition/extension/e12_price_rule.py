"""Require the same investment action to work with step and smooth scarcity prices."""
import pandas as pd

from e9_scenario_cuts import OUT, AXES, SETTINGS, FIELDS, TOL, evaluator


def compare(step, smooth):
    frame = pd.concat([step.assign(price="step"),smooth.assign(price="smooth")],ignore_index=True)
    assert not frame.duplicated(SETTINGS+AXES+["price"]).any()
    assert frame.groupby(SETTINGS+["price"]).size().eq(1734).all()
    frame["breach"] = (frame[FIELDS[:3]]>TOL).any(axis=1)
    summary = frame.groupby(SETTINGS+["price"],as_index=False).agg(
        power=("power_shortage","max"),fuel_gap=("fuel_shortage","max"),
        spending=("spending_tn","max"),worst=("cumulative_net_mt","max"),
        average=("cumulative_net_mt","mean"),violations=("breach","sum"))
    decisions = summary.groupby(SETTINGS,as_index=False).agg(
        violations=("violations","sum"),worst=("worst","max"),average=("average","mean"))
    decisions["improves"] = (decisions.violations==0)&(decisions.worst<0)
    decisions = decisions.sort_values(["violations","worst","average"]+SETTINGS)
    return summary,decisions


def main():
    steps = pd.read_csv(OUT/"e11_grid.csv")
    lags = pd.read_csv(OUT/"e7_choices.csv").query("scenario=='policy'").set_index("cell")
    difference, _ = evaluator(lags.representative, mechanisms={"market_price_rule":"smooth"})
    rows = []
    for cell,frame in steps.groupby("cell"):
        for row in frame[SETTINGS+AXES].itertuples(index=False,name=None):
            delta = difference(row[:6], row[6:])
            rows.append(dict(zip(SETTINGS+AXES+FIELDS, (*row,*delta))))
        print(cell,len(rows),flush=True)
    smooth = pd.DataFrame(rows)
    summary, decisions = compare(steps,smooth)
    for tag,d in [("smooth",smooth),("summary",summary),("common",decisions)]:
        d.to_csv(OUT/f"e12_{tag}.csv",index=False,float_format="%.15g",lineterminator="\n")
    print(summary[summary.price=="smooth"].round(3).to_string(index=False))
    print(decisions.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
