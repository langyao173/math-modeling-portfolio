"""Monochrome figures for Decisions under changing constraints."""
from figures import HERE, ROOT, ROBOT, INK, GREY, finish
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 9.8, "legend.fontsize": 8.8, "axes.titlesize": 11.0})

POWER = ROOT/"ising-challenge2026-datacenter-qubo/results/extension"
ENERGY = ROOT/"simulation-challenge2026-a-energy-transition/results/extension"


def pair(height=3.35, widths=(1, 1)):
    return plt.subplots(1, 2, figsize=(8.75, height), width_ratios=widths, layout="constrained")


def stable_service():
    folder = ROBOT/"results/extension"
    q = pd.read_csv(folder/"pledges.csv").query("count==2 and rule=='cash'")
    g = pd.read_csv(folder/"obstructions.csv").query("count==2 and rule=='cash'")
    fig, (a, b) = pair(widths=(1.26, 1))
    a.step(q.benchmark/100, (q.preserve_every_component-q.benchmark)/100, where="post", lw=1,
           color="0.6", label="Keep all past sector maxima")
    a.step(q.benchmark/100, q.extra/100, where="post", color=INK, lw=1.2, label="Plan the sequence jointly")
    a.axhline(q.extra.max()/100, color=GREY, lw=.85, ls="--")
    a.set(title="A   Extra normal NPV forgone", xlabel="Benchmark loss (CNY million)",
          ylabel="Extra loss (CNY million)", xlim=(0, 40), ylim=(0, 4.15), yticks=[0, 1, 1.805, 3, 4])
    a.set_yticklabels(["0", "1", "1.805", "3", "4"])
    a.legend(loc="upper left", borderaxespad=0)
    b.set(title="B   A strictly smaller reserve", xlabel="Budget record in ascending order",
          ylabel="Minimal promise vectors", xticks=range(len(g)), xticklabels=g.record,
          yticks=[0, 2, 4, 6, 8], ylim=(-.55, 9.8), xlim=(-.4, 6.4))
    b.plot(range(len(g)), g.alternatives, ls="--", marker="o", mfc="white", color=GREY,
           lw=1.15, ms=5, label="Each budget alone")
    b.plot(range(len(g)), g.surviving, ls="-", marker="s", color=INK, lw=1.35, ms=4, label="Earlier promises kept")
    b.annotate("None", (6, 0), (4, .3), arrowprops=dict(arrowstyle="-", color=GREY, lw=.8))
    b.legend(loc="upper left", borderaxespad=0)
    finish(fig, HERE/"figures/stable_service")


def dispatch_steps():
    early = pd.read_csv(POWER/"e13_paths.csv").query("cents==1")
    connected = pd.read_csv(POWER/"e15_ramps.csv")
    sweep = pd.read_csv(POWER/"e17_sweep.csv")
    fig, (a, b) = pair()
    for x, ls, color, label in [(early, "-", "0.68", "Archived profiles"),
                                (connected, "--", GREY, "Connected path"), (sweep, "-", INK, "Revised path")]:
        a.step(x.first_tick/1e6, x.edits.cumsum()/1000, color=color, ls=ls, where="post",
               lw=1.5 if color == INK else 1.2, label=label)
    a.set(title="A   Raising the cap through every offer", xlabel="Power cap (kW)",
          ylabel="Cumulative edits (thousands)", xlim=(24.4, 43.4), ylim=(0, 18.5), xticks=[25, 30, 35, 40])
    a.legend(loc="upper left")
    a.text(42.8, 9.25, "9,795", ha="right", va="top")
    jump = pd.read_csv(POWER/"e17_sweep_jumps.csv")
    assert list(jump.largest) == [99, 100]
    b.hlines(99, .001, 4.416, color=INK, lw=2)
    b.hlines(100, 4.417, 10., color=INK, lw=2)
    b.plot([4.416, 4.417], [99, 100], ls=":", color=GREY, lw=.9)
    b.scatter([.001, 4.416, 4.417, 10.], [99, 99, 100, 100], color=INK, s=20, clip_on=False)
    b.annotate("4.416 W", (4.416, 99), (4.1, 98.76), ha="right",
               arrowprops=dict(arrowstyle="-", color=GREY, lw=.8))
    b.annotate("4.417 W", (4.417, 100), (4.8, 100.18),
               arrowprops=dict(arrowstyle="-", color=GREY, lw=.8))
    b.set(title="B   Sharp limit for an unknown next cap", xlabel="Maximum permitted change (W)",
          ylabel="Minimum worst-case edits", yticks=[99, 100], xlim=(0, 10), ylim=(98.52, 100.45))
    finish(fig, HERE/"figures/dispatch_steps")


def energy_timing():
    x = pd.read_csv(ENERGY/"e19_challenge.csv").query("through==2060 and cell>=0")
    fig, (a, b) = pair()
    for policy, label, col, ls, marker in [
        ("staged", "Two phases", INK, "-", "o"), ("separate_constant", "Separate fixed design", GREY, "--", "s"),
        ("constant", "Best matched fixed rule", GREY, ":", "^")]:
        q = x.query("policy==@policy")
        a.plot(q.cell, -q.cumulative_net_mt/1000, marker=marker, ls=ls, ms=4, color=col, lw=1.4, label=label)
    a.set(title="A   Emissions by commissioning delay", xlabel="Construction class", xticks=range(11),
          ylabel="Minimum saving through 2060 (Gt)", ylim=(0, 22.5), yticks=[0, 5, 10, 15, 20])
    a.legend(loc="upper right", borderaxespad=0)
    b.tick_params(axis="y", pad=8)
    g = x.groupby("policy").violations.sum()
    order = ["staged", "constant", "separate_constant", "mean", "reversed"]
    values = g.loc[order].to_numpy()
    b.barh(np.arange(5), values/1000, height=.3, color=INK)
    b.scatter(values/1000, np.arange(5), s=16, color=INK, clip_on=False)
    for k, v in enumerate(values):
        b.text(v/1000+4, k, f"{v:,}", va="center")
    b.set(title="B   Supply or spending violations", xlabel="Cases out of 180,224 (thousands)",
          yticks=np.arange(5), yticklabels=["Two phases", "Matched fixed", "Separate fixed",
          "Same mean", "Reverse order"], xlim=(0, 231), xticks=[0, 50, 100, 150, 200], ylim=(4.6, -.6))
    finish(fig, HERE/"figures/energy_timing")


def opening():
    x = pd.read_csv(ENERGY/"e22_profiles.csv")
    c = pd.read_csv(ENERGY/"e21_starts.csv")
    fig, (a, b) = pair()
    for key, label, style, m, shift in [("immediate", "Start in 2025", "-", "o", -.075),
                                         ("wait", "Start in 2026", "--", "s", .075)]:
        a.plot(c.cell+shift, c[key], color=INK if m == "o" else GREY, ls=style, marker=m, ms=4,
               mfc="white" if m == "s" else INK, label=label)
    a.axvline(5.5, color=GREY, lw=.8, ls=":")
    a.set(title="A   Opening rules passing all corners", ylabel="Survivors out of 2,187",
          xlabel="Construction class", xticks=range(11), xlim=(-.5, 10.5), ylim=(-80, 2320))
    a.legend(loc="upper right")
    for name, desc, style, col in [("unchanged", "Two phases", "--", GREY), ("conditional", "With opening rule", "-", INK)]:
        y = x[x.policy == name].groupby("year").max_net_mt.max().loc[:2037]
        b.plot(y.index, y.values, style, color=col, lw=1.5, marker="o" if col == INK else "s", ms=3.5, label=desc)
    b.axhline(0, color=GREY, lw=.85)
    b.set(title="B   Largest cumulative emissions change", xlabel="Year", ylabel="Change from reference (Mt)",
          xticks=[2025, 2028, 2031, 2034, 2037])
    b.legend(loc="lower left")
    finish(fig, HERE/"figures/energy_opening")


def admission():
    q = pd.read_csv(ROOT/"qpool-quantum-ridepooling/results/extension/e10_summary.csv")
    fig, (a, b) = pair(widths=(1, 1.12))
    exact = q[q.rule.str.startswith("exact")]
    single = q[q.rule.str.startswith("single")]
    a.plot(exact.locations, exact.total_dropped, color=INK, marker="s", ms=4.5, lw=1.1)
    a.set(title="A   Least driving at every quota", xlabel="Periods allowed to depart from price",
          ylabel="Minimum total withdrawals", xticks=[2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
          yticks=[98, 100, 102, 104, 106, 107], ylim=(97.6, 107.9), xlim=(1.6, 11.5))
    a.text(2.15, 99.3, "One exception at a time\n47 quotas need it", va="center")
    b.plot(single.total_extra, single.total_dropped, color=INK, lw=1.1, marker="o", ms=4.4, mfc="white")
    b.set(title="B   At most one withdrawal per step", xlabel="Quotas costing one extra minute",
          ylabel="Minimum total withdrawals", xticks=[6, 10, 14, 18, 23, 25],
          yticks=[75, 78, 81, 84, 87, 90, 93], ylim=(74, 95), xlim=(5, 26))
    b.annotate("The last reduction\ncosts two minutes", (24, 75.5), (25, 84), ha="right",
               arrowprops=dict(arrowstyle="->", color=GREY, lw=.85))
    b.text(6, 77, "No path below 75")
    finish(fig, HERE/"figures/admission")


def score_intervals():
    folder = ROOT/"fintechathon2026-credit-score-stability/results/extension"
    subset = "cohort=='development' and model=='strong_S'"
    q = pd.read_csv(folder/"e12_direction.csv").query(subset)
    lines = pd.read_csv(folder/"e12_pooled.csv").query(subset)
    fig, (a, b) = pair()
    styles = [("both", INK, "-", "s", "Both directions"),
              ("lower", GREY, "--", "o", "Learned direction")]
    for rule, color, ls, marker, label in styles:
        x = q[q.rule.eq(rule)].groupby("halfwidth_ticks").sum(numeric_only=True)
        a.plot(x.index/1e10, x.changed, marker=marker, ms=4, lw=1.2, color=color,
               ls=ls, label=label, mfc="white" if rule == "lower" else color)
    a.set(title="A   Cost of a wider forecast band", xlabel="Half-width (percentage points)",
          ylabel="First scores changed", xticks=[0, .25, .5, .75, 1],
          xticklabels=["0", "0.25", "0.50", "0.75", "1.00"], ylim=(-30, 650))
    a.annotate("347", (.5, 347), (.52, 305), ha="left")
    a.annotate("26", (.5, 26), (.49, 61), ha="center")
    a.legend(loc="upper left", borderaxespad=0)
    for rule, ls, color, label in [("distance", "--", GREY, "Minimise distance"),
                                   ("count", "-", INK, "Minimise rows, then distance")]:
        x = lines[lines.priority.eq(rule)]
        b.plot(x.cap, x.changed, ls=ls, lw=1.4, color=color, label=label)
    b.set(title="B   Price of a worst-case guarantee", xlabel="Allowed excess exceptions across folds",
          ylabel="First scores changed", xlim=(-4, 270), ylim=(-12, 369), xticks=[0, 50, 100, 150, 200, 264])
    b.legend(loc="upper right", borderaxespad=0)
    b.annotate("278 rows", (20, 278), (17, 177), ha="left",
               arrowprops=dict(arrowstyle="->", color=GREY, lw=.85))
    finish(fig, HERE/"figures/score_intervals")


def dispatch_clock():
    folder = ROOT/"orsc-grid-frequency-response/results/extension"
    z = pd.read_csv(folder/"tail_clock.csv").groupby(["rule", "minute"]).sum(numeric_only=True)
    q = pd.read_csv(folder/"tail_duty_test.csv").query("gain==14")
    d = q.groupby("start")[["minutes", "floor"]].sum()
    full = int(q[q.start == q.selected].minutes.sum())
    fig, (a, b) = pair(3.55)
    x = np.arange(-10, 13)
    for method, column, ls, color, name in [
            ("full", "uncontrolled", ":", "0.55", "No response"),
            ("no_cross", "minutes", "--", GREY, "Stop forecast at hour"),
            ("full", "minutes", "-", INK, "Forecast across hour")]:
        y = z.loc[method, column].reindex(x % 60)
        a.plot(x, y, lw=1.6, ls=ls, color=color, label=name)
    a.set(title="A   Where violations occur", xlabel="Reading relative to the hour (min)",
          ylabel="Violation minutes", ylim=(0, 2350), xticks=[-10, -5, 0, 5, 10], xlim=(-10, 12))
    a.legend(loc="upper left", borderaxespad=0)
    b.plot(d.index, d.minutes/1000, color=INK, lw=1.35, label="Tail controller")
    b.plot(d.index, d.floor/1000, color=GREY, lw=1.35, ls="--", label="Physical lower bound")
    b.axhline(full/1000, ls=":", color=INK, lw=1.1, label="Historical choice")
    b.set(title="B   A 30-minute dispatch window", xlabel="Starting minute of the window",
          ylabel="Violation minutes (thousands)", xticks=[0, 10, 20, 30, 40, 50, 59], xlim=(-1, 60), ylim=(0, 12.7))
    b.legend(loc="upper right", borderaxespad=0)
    b.scatter(0, d.floor.iloc[0]/1000, marker="o", s=18, color=INK)
    b.annotate("5,473", (0, 5.473), (4, 2.1), arrowprops=dict(arrowstyle="-", lw=.7, color=INK))
    finish(fig, HERE/"figures/dispatch_clock")


def match_access():
    folder = HERE/"results"
    table = pd.read_csv(folder/"minimax_bounds.csv").groupby("year").first()
    hourly = pd.read_csv(folder/"minimax_continuation.csv").query("year==2026")
    release = pd.read_csv(folder/"release.csv").query("contender").set_index("year")
    seq = pd.read_csv(folder/"sequential.csv").set_index("year")
    fig, (a, b) = pair(3.45)
    for y in range(3):
        a.plot([seq.iloc[y].lower, table.iloc[y].upper], [y, y], lw=1.05, color="0.65")
    for d, label, marker, fill in [(seq, "Every result", "o", "white"), (release, "One early match", "s", GREY),
                                    (table, "All at once each day", "|", INK)]:
        a.plot((d.lower+d.upper)/2, range(3), ls="none", marker=marker, ms=10 if marker == "|" else 6,
               mfc=fill, mec=INK, mew=1.3, label=label)
    a.set(title="A   Both expert boards fixed", yticks=range(3), yticklabels=table.index, ylim=(-1.3, 2.5),
          xlabel="Minimax regret (nats)", xlim=(.4, 1.45), xticks=[.5, .7, .9, 1.1, 1.3])
    a.legend(loc="lower left", borderaxespad=0)
    days = np.arange(1, len(hourly)+1)
    b.plot(days, hourly.upper, color=INK, lw=1.45, label="Before results")
    b.plot(days, hourly.regret, color=GREY, ls="--", lw=1.2, label="Realised regret")
    b.set(title="B   Future forecasts unknown, 2026", xlabel="Match day", ylabel="Cumulative regret (nats)",
          xlim=(1, 34), xticks=[1, 8, 17, 25, 34], ylim=(-1, 4.7))
    b.annotate("Last six-match day", (17, 1.29), (33, 3.4), ha="right",
               arrowprops=dict(arrowstyle="->", color=GREY, lw=.85))
    b.legend(loc="lower right", ncols=2, columnspacing=.8, handlelength=1.6, handletextpad=.5, borderaxespad=0)
    finish(fig, HERE/"figures/match_access")


def early_information():
    folder = HERE/"results"
    c = pd.read_csv(folder/"small_disagreements.csv")
    e = np.maximum(abs(c.lower-c.quadratic), abs(c.upper-c.quadratic))/c.quadratic
    errors = e.groupby(c.epsilon).agg(["median", "max"])
    q = pd.read_csv(folder/"within_day.csv")
    dates = q.groupby("date")
    gaps = (q.lower+q.upper)/2
    saves = gaps.groupby(q.date).transform("max")-gaps
    fig, (a, b) = pair(3.4)
    for column, label, ls, fill in [("max", "Maximum", "--", "white"), ("median", "Median", "-", INK)]:
        a.plot(errors.index, 100*errors[column], color=INK, lw=1.2, ls=ls, marker="o",
               ms=4.5, mfc=fill, label=label)
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set(title="A   Controlled disagreement", xlabel="Fraction of original disagreement",
          ylabel="Relative error bound (%)", xticks=errors.index, xticklabels=["1/32", "1/16", "1/8", "1/4", "1/2", "1"],
          yticks=[.001, .01, .1, 1., 10., 100.], yticklabels=["0.001", "0.01", "0.1", "1", "10", "100"])
    a.legend(loc="upper left")
    match = dates.optimal.sum()
    assert match.eq(1).all()
    for name, marker, w, label in [("largest_tv", "s", -0.11, "Individual disagreement"),
                                     ("largest_covariance", "o", 0.11, "Covariance score")]:
        chosen = q[q[name]]
        best = saves.groupby(q.date).transform("max")
        regret = ((best-saves)[chosen.index]*1000).to_numpy()
        rank = pd.Series(regret).sort_values(ascending=False).to_numpy()
        b.plot(np.arange(1, len(rank)+1)[:10]+w, rank[:10], ls="none", marker=marker, markersize=5.2,
               markeredgecolor=INK, markerfacecolor=INK if w > 0 else "white", label=label)
    b.set(title="B   Cost of a different early choice", xlabel="Dates ranked by loss for each rule",
          ylabel="Gap to best choice (nats × 1,000)", xticks=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    b.legend(loc="upper right")
    b.annotate("One miss in 46 dates", (1.11, .004), (3.3, 3.5),
               arrowprops=dict(arrowstyle="->", color=GREY, lw=.85))
    finish(fig, HERE/"figures/early_information")


def chip_menu():
    import json
    from fractions import Fraction
    r = json.loads((HERE/"results/chip_menu.json").read_text())
    fig, (a, b) = pair(height=3.06, widths=(1.04, 1))
    for y, i in enumerate([558, 93, 312]):
        lo, hi = [100*float(Fraction(r["intervals"][str(i)][k])) for k in ("low", "high")]
        a.plot([lo, hi], [y]*2, color="0.72", lw=7, solid_capstyle="butt")
        a.plot([lo+2, hi-2], [y]*2, color=INK, lw=2, solid_capstyle="butt")
    for x in [57.8, 62.7]:
        a.axvline(x, ymin=.14, ymax=.855, lw=.8, ls="--", color=GREY)
        a.text(x, 2.32, str(x), ha="center", fontsize=8.8)
    a.plot([], [], color="0.72", lw=5, label="Exact weight")
    a.plot([], [], color=INK, lw=2, label="Up to 2 points of error")
    a.legend(loc="lower left", ncol=2, borderaxespad=0)
    a.set(title="A   Where each design works", xlabel="Reported thermal weight (%)",
          xlim=(52, 70), ylim=(-.78, 2.66), xticks=range(52, 71, 3),
          yticks=[0, 1, 2], yticklabels=["Row 558", "Row 93", "Row 312"])
    for ticks in range(11, 16):
        step = 70/(ticks-1)
        j = round((60-10)/step)
        x = 10+step*j
        policy = r["ticks"]["common_width"]["finite_cases"][str(ticks)]
        b.plot([x-step/2, x+step/2], [ticks]*2, color=INK,
               lw=1.3, marker="|", ms=9, ls="-" if policy else "--")
        b.plot(x, ticks, marker="o" if policy else "x", ms=4.5, color=INK)
        b.text(x+step/2+.4, ticks, f"Row {policy[j]}" if policy else "None",
               va="center", fontsize=8.8)
    b.set(title="B   The cell containing 60%", xlabel="True thermal weight (%)",
          xlim=(54, 68.5), ylim=(15.55, 10.45), xticks=range(54, 69, 2),
          yticks=range(11, 16), ylabel="Equally spaced ticks")
    finish(fig, HERE/"figures/chip_menu")


def panel_pairs():
    folder = ROOT/"mathorcup2026-bigdata-a-beer/results/extension/pairing"
    j = pd.read_csv(folder/"joint.csv")
    fig, (a, b) = pair(height=3.08, widths=(1.04, 1))
    a.plot(j.budget, j.uniform, color=GREY, ls="--", lw=1.2, label="Random pair")
    a.plot(j.budget, j.projected, color=INK, lw=1.4, label="Learned pair")
    a.axhline(j.full[0], color=GREY, ls=":", lw=1.2, label="Random, all 100")
    a.set(title="A   Same allocation of ratings", ylabel="Standardised mean squared error",
          xlabel="Ratings on two beers", xlim=(0, 100), ylim=(.825, .865))
    a.legend(loc="upper right")
    b.fill_between(j.budget, j.worst_omission*1000, j.best_omission*1000,
                   color="0.86", label="Omit any one style")
    b.plot(j.budget, 1000*(j.full-j.projected), color=INK, lw=1.35, label="All styles")
    b.axhline(0, color=INK, lw=.75)
    b.plot(77, 1000*(j.full[77]-j.projected[77]), "o", ms=4, color=INK)
    b.plot(81, j.worst_omission[81]*1000, "o", ms=4, mfc="white", mec=INK)
    for i, y in [(77, .05), (81, .28)]:
        b.annotate(str(i), xy=(i, y), xytext=(i+2, -1.32), ha="left",
                   arrowprops=dict(arrowstyle="-", lw=.7))
    b.set(title="B   Gain over a full random pair", xlabel="Ratings on the learned pair",
          ylabel="MSE reduction (thousandths)", xlim=(70, 100), ylim=(-2.35, 5.5))
    b.legend(loc="upper left")
    finish(fig, HERE/"figures/panel_pairs")


def assay_stock():
    folder = ROOT/"mathorcup2026-bigdata-a-beer/second_round/results/extension/stock"
    q = pd.read_csv(folder/"frontier.csv")
    fig, (a, b) = pair(height=3.06, widths=(1.22, 1))
    for scenario, label, color, style in [("intact", "Intact", GREY, "--"),
                                           ("single_loss", "One lost kit", INK, "-")]:
        g = q[q.scenario == scenario]
        xx = np.arange(g.capacity.min(), 19)
        yy = np.interp(xx, g.capacity, g.guaranteed)*100
        a.step(xx, yy, where="post", lw=1.3, color=color, ls=style, label=label)
        a.plot(xx, yy, "o", color=color, ms=3)
    low = q[q.scenario == "all_types_no_spares"].guaranteed.iloc[0]*100
    a.axhline(low, color=GREY, lw=1, ls=":")
    a.text(17.9, low+1.7, "All 47, one loss, no spares", ha="right", fontsize=8.8)
    a.set(title="A   Worst retained information", xlabel="Number of kits", ylabel="Share of full maximum (%)",
          xlim=(2.7, 18.3), xticks=[3, 4, 6, 8, 10, 12, 14, 16, 18], ylim=(33, 103))
    a.legend(loc="lower right", bbox_to_anchor=(1, .19))
    f = pd.read_csv(folder/"outages.csv").nsmallest(6, "after_loss")
    y = np.arange(len(f))
    b.plot(f.after_loss*100, y, "o", ms=4, color=INK)
    for r, v in zip(y, f.after_loss):
        b.text(v*100+1.8, r, f"{v*100:.1f}", va="center", fontsize=8.8)
    b.set(title="B   Losing one of 47 types", xlabel="Share of full maximum (%)",
          yticks=y, yticklabels=["Eugenol", "Decadienal", "Cis-3-hexenol", "4-Vinylguaiacol",
                                 "E-2-nonenal", "Furfural"], xlim=(33, 103), ylim=(5.55, -.55))
    finish(fig, HERE/"figures/assay_stock")


def partition_games():
    import json
    folder = ROOT/"mathorcup2026-bigdata-a-beer/second_round/results/extension/stock"
    counts = pd.read_csv(folder/"partition_counts.csv")
    results = json.loads((folder/"trade.json").read_text())
    fig, (a, b) = pair(height=3.35, widths=(1.03, 1))
    for k, label, ls, colour in [("routine", "Routine fields", ":", "0.4"),
                                 ("sequential", "Sequential", "--", "0.2"),
                                 ("field145_25", "Eugenol", "-", INK)]:
        w = counts[counts.policy == k]
        a.plot(w.hits, 100*w.partitions/w.partitions.sum(), ls=ls, lw=1.4, color=colour, label=label)
    a.set(title="A   All 1,362,350 partitions", xlabel="Flags found in 50 reviews",
          ylabel="Share of partitions (%)", xticks=[2, 6, 10, 14, 18, 22, 26],
          xlim=(0, 27), ylim=(0, 17.5))
    a.legend(loc="upper left", borderaxespad=0)
    pts = pd.DataFrame(results["vertices"])
    b.plot(pts.lower, pts.expected, color=INK, lw=1.3, marker="o", ms=4)
    b.set(title="B   One assay chosen before grouping", xlabel="Minimum expected hits across partitions",
          ylabel="Mean hits", xlim=(3.96, 5.08), ylim=(13.41, 14.03), xticks=[4, 4.25, 4.5, 4.75, 5])
    for i, label, xx, yy in [(0, "Eugenol", 4.16, 13.983),
                             (1, "Two assays", 4.22, 13.736),
                             (6, "Seven assays", 4.32, 13.47)]:
        b.annotate(label, xy=(pts.lower[i], pts.expected[i]), xytext=(xx, yy),
                   va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=.75), fontsize=8.5)
    b.plot(5, 13.5238401082, marker="o", ms=5, mfc="white", mec=INK)
    b.annotate("Six required for 5", xy=(5, 13.5238401082), xytext=(4.23, 13.60),
               arrowprops=dict(arrowstyle="-", color=GREY, lw=.75), fontsize=8.5)
    finish(fig, HERE/"figures/partition_games")


def diagnostic_tests():
    path = ROOT/"shuwei2026-c-restocking/results/extension/comparisons"
    t = pd.read_csv(path/"summary.csv")
    g = pd.read_csv(path/"seed_means.csv")
    fig, (a, b) = pair(height=3.25, widths=(1.06, 1))
    for label, key, ls, color in [("Static tests only", "static_tests", ":", GREY),
                                   ("Fixed schedule", "fixed", "--", GREY),
                                   ("Adaptive", "adaptive", "-", INK)]:
        u = t[t.rule == key]
        a.plot(u.cap, 1000*u.regret, marker="o", markersize=2.8, color=color, ls=ls, lw=1.1, label=label)
    a.set(title="A   Hard budget in the simulator", ylabel="Worst regret (thousandths)",
          xlim=(-.3, 24.3), xticks=[0, 6, 9, 12, 15, 18, 21, 24], ylim=(4.5, 21),
          xlabel="Maximum calls per decision")
    a.legend(loc="upper right", borderaxespad=0)
    labels = ["Earlier menu", "Two duels", "Static tests", "Fixed schedule", "Pairs only", "Adaptive"]
    order = ["old_menu", "two_duels", "static_tests", "fixed", "pairs", "adaptive"]
    for pos, key in enumerate(order):
        values = g[g.rule == key].regret.to_numpy()*1000
        b.plot(values, np.full(len(values), pos), "o", ms=4, mfc="white", mec=GREY, mew=.7)
        b.plot(values.max(), pos, "o", ms=4.4, color=INK)
        b.text(values.max()+.55, pos, f"{values.max():.2f}", va="center", fontsize=8.8)
    b.set(title="B   Unseen seed blocks", yticks=np.arange(len(labels)), yticklabels=labels,
          xlabel="Regret by condition (thousandths)", xlim=(0, 17), ylim=(5.6, -.6))
    finish(fig, HERE/"figures/diagnostic_tests")


def saving_curve(table):
    from fractions import Fraction
    steps = table["plans"]
    x = np.array([1., *[float(Fraction(row[0])) for row in steps]])
    y = [100*(1-sum(row[1:4])/sum(table["lines"][row[4]])) for row in steps]
    return x, np.array([y[0], *y])


def capacity():
    from reserve_tool import load
    tables = load()
    df = pd.read_csv(HERE/"results/capacity.csv")
    fig, (a, b) = pair(height=3.32)
    for r, ls, c in [(1, "--", GREY), (2, "-", INK), (4, ":", "0.39")]:
        x, y = saving_curve(tables[str(r)])
        a.step(x, y, where="pre", color=c, lw=1.5, ls=ls,
               label=f"{r} unit"+("s" if r > 1 else "")+" per dog")
    t = df.loc[df.dog_units == 2]
    b.axhline(10, ls="--", color="0.5", lw=1.)
    b.text(1.15, 10.55, "10% limit", fontsize=8.8, va="bottom", color=GREY)
    b.plot(t.cap, t.unrestricted_bad*100/(277*128), color=INK, marker="o", ms=4, lw=1.5,
           label="Worst unrestricted pairing")
    b.plot(t.cap, t.independent_bad*100/(277*128), ls="--", color=GREY, marker="s", ms=4,
           lw=1.35, mfc="white", label="Independent pairs")
    for ax in (a, b):
        ticks = 2**np.arange(8)
        ax.set(xscale="log", xlim=(.92, 145), xticks=ticks, xticklabels=ticks,
               xlabel="Pair probability cap relative to independence")
        ax.minorticks_off()
        ax.legend(loc="upper right")
    a.set(title="A   Value of sharing a line", ylabel="Reserve saved (%)", ylim=(-1, 42), yticks=range(0, 41, 10))
    b.set(title="B   Risk under a different pairing", ylabel="Three-year failure probability (%)",
          ylim=(0, 23), yticks=range(0, 21, 5))
    finish(fig, HERE/"figures/capacity")


def near_independence():
    from fractions import Fraction
    from reserve_tool import load
    table = load()["2"]
    fig, (a, b) = pair(3.48)
    x, y = saving_curve(table)
    x = 100*(x-1)
    a.step(x, y, where="pre", color=INK, lw=1.32)
    for k, value, label, xy in [(277/275, 39.921856, "39.922%", (.44, 39.97)),
                                (8033/7865, 39.907747, "39.908%", (1.84, 39.96))]:
        u = 100*(k-1)
        a.annotate(label, (u, value), xy, ha="center", va="bottom",
                   arrowprops=dict(arrowstyle="-", lw=.8, color=INK))
    a.set(title="A   Two increases in the saving", ylabel="Reserve saved (%)", xlim=(-.03, 2.62),
          xticks=[0, .5, 1, 1.5, 2, 2.5], ylim=(39.3, 40.06), xlabel="Increase in the pair cap above independence (%)")
    for k in (277/275, 8033/7865):
        u = 100*(k-1)
        j = abs(x-u).argmin()
        a.scatter([x[j]], [y[j]], color=INK, s=17, zorder=3)
        a.scatter([x[j]], [y[j+1]], facecolor="white", edgecolor=INK, s=18, zorder=3)
    intervals = table["risk"]
    k = np.array([1., *[float(Fraction(row[0])) for row in intervals]])
    v = np.array([3545., *[c+d*u for (_, c, d), u in zip(intervals, k[1:])]])
    samples = np.unique(np.r_[k, np.geomspace(1, 128, 1025)])
    b.plot(samples, 100*np.interp(samples, k, v)/35456, lw=1.6, color=INK)
    b.axhline(10, color=GREY, ls="--", lw=1)
    b.set(title="B   No change to the original reserve", ylabel="Worst shortage probability (%)",
          xscale="log", xlim=(.97, 140), ylim=(8, 21.7), xticks=2**np.arange(8),
          xticklabels=2**np.arange(8), yticks=[8, 10, 12, 14, 16, 18, 20], xlabel="Pair cap relative to independence")
    b.minorticks_off()
    b.text(120, 10.23, "10% limit", ha="right")
    b.annotate("20.324%", (128, 100*v[-1]/35456), (34, 18.2),
               arrowprops=dict(arrowstyle="-", lw=.75, color=INK))
    b.annotate("12.692%", (2, 100*4500/35456), (1.18, 15.8),
               arrowprops=dict(arrowstyle="-", lw=.75, color=INK))
    finish(fig, HERE/"figures/near_independence")


def excess_reserve():
    from fractions import Fraction
    q = pd.read_csv(HERE/"results/capacity_excess.csv")
    fig, axes = pair(2.88)
    for ax, d, title in zip(axes, [2, 4], ["A   Two units per dog", "B   Four units per dog"]):
        g = q[q.dog_units == d]
        start, end = [np.array([100*float(Fraction(v)-1) for v in vals]) for vals in (g.start, g.end)]
        y = g.excess.to_numpy()/1e5
        ax.bar(start, y, width=end-start, align="edge", facecolor="0.78", edgecolor=INK, lw=.85)
        ax.set(title=title, xlabel="Increase in the pair cap above independence (%)",
               xticks=[0, .2, .4, .6, .8], yticks=range(0, 36, 10), ylim=(0, 38), xlim=(0, .82))
        i = y.argmax()
        ax.text((start[i]+end[i])/2, y[i]+.65, f"{y[i]:.2f}", ha="center", va="bottom")
        ax.text(.80, 36, f"{len(g)} intervals", ha="right", va="top", color=GREY)
    axes[0].set_ylabel("Excess reserve (thousand units)")
    finish(fig, HERE/"figures/excess_reserve")


def mailing():
    folder = ROOT/"meituan2026-coupon-uplift/results/extension"
    q = pd.read_csv(folder/"e6_summary.csv")
    q = q.query("learner=='boosting' and rate==30 and pct_A>=0").pivot(
        index="pct_A", columns="policy", values="model")
    d = pd.read_csv(folder/"e6_folds.csv").query("pct_A==-1")
    d = d.groupby(["learner", "rate", "repeat", "policy"])[["model", "dr"]].mean().unstack()
    gain = d.xs("free", axis=1, level=1)-d.xs("protected", axis=1, level=1)
    fig, (a, b) = pair(height=3.48, widths=(1, 1.12))
    for label, column, ls, c in [("Equal weights", "equal", "--", GREY),
                                  ("Protected list", "protected", "-", INK)]:
        a.plot(q.index, q.free-q[column], color=c, lw=1.55, ls=ls, label=label)
    a.set(title="A   Locking 3,840 names", xlabel="Share of message A (%)",
          ylabel="Predicted visits forgone per 1,000", xlim=(0, 100), ylim=(0, 2.7), xticks=range(0, 101, 25))
    a.legend(loc="upper center")
    b.axvline(0., color=GREY, lw=.9)
    for j, (model, rate) in enumerate([("logit", 10), ("logit", 30), ("logit", 50),
                                       ("boosting", 10), ("boosting", 30), ("boosting", 50)]):
        series = gain.loc[(model, rate)]
        b.hlines(-j+.115, series.dr.min(), series.dr.max(), color=GREY, lw=1.25)
        b.scatter(series.dr.mean(), -j+.115, marker="o", color=INK, s=27, zorder=3,
                  label="Held-out" if not j else None)
        b.scatter(series.model.mean(), -j-.115, marker="s", edgecolor=INK, facecolor="white", s=26,
                  zorder=4, label="Predicted" if not j else None)
    b.set(title="B   Gain from waiting for the quota", xlabel="Additional visits per 1,000",
          yticks=-np.arange(6), yticklabels=[f"{m} {r}%" for m in ("Logit", "Boosting") for r in (10, 30, 50)],
          xticks=range(-2, 3), xlim=(-2.45, 2.5), ylim=(-5.43, 1.41))
    b.legend(ncol=2, loc="upper center", handletextpad=.3)
    finish(fig, HERE/"figures/mailing")


def calibration():
    folder = ROOT/"lxb-noise-adaptive-quantum-compiler/results/extension"
    d = pd.read_csv(folder/"e19_alarms.csv")
    m = pd.read_csv(folder/"e20_permutations.csv").groupby("method").mean(numeric_only=True)
    fig, (a, b) = pair(height=3.6)
    x, y = 100*(d["none"]-d.precise), 100*(d.precise-d.fixed)
    a.axvline(0, lw=.8, color=GREY)
    a.axhline(0, lw=.8, color=GREY)
    a.scatter(x, y, s=14, facecolors="none", edgecolors="0.24", alpha=.63, linewidths=.85)
    both = (abs(x) < 1e-6) & (y > 1e-6)
    a.scatter(x[both], y[both], marker="o", s=13, color=INK)
    a.annotate(f"{int(both.sum())} cases", (0, y[both].max()), (.26, 2.13),
               arrowprops=dict(arrowstyle="-", color=GREY, lw=.9))
    a.set(title="A   When the second wire matters", xlabel="Gain from one precise reading (pp)",
          ylabel="Additional gain from two alarms (pp)", xlim=(-.11, 2.7), ylim=(-.11, 2.62),
          xticks=np.arange(0, 2.6, .5), yticks=np.arange(0, 2.6, .5))
    t = m.loc[["none", "one", "adaptive"]]
    for pref, marker, style, c, label in [("robust_", "o", "-", INK, "Minimise worst loss"),
                                         ("", "s", "--", GREY, "Maximise mean success")]:
        p, q = 100*t[pref+"worst"], 100*t[pref+"mean"]
        b.plot(p, q, marker=marker, ls=style, lw=1.3, ms=5, color=c, label=label)
        for j, (px, py) in enumerate(zip(p, q)):
            dx, dy = [(0., .075), (.08, .045), (.085, .04)][j] if pref else [(-.11, .006), (-.12, -.008), (-.09, .04)][j]
            b.text(px+dx, py+dy, str(j), fontsize=9, va="center", ha="left" if pref else "right")
    b.set(title="B   Two different calibration objectives", xlabel="Mean worst loss (percentage points)",
          ylabel="Mean success over permutations (%)", xlim=(9.28, 12.2), ylim=(78.98, 80.08),
          xticks=[9.5, 10, 10.5, 11, 11.5, 12], yticks=np.arange(79., 80.1, .2))
    b.legend(loc="upper left", frameon=True, framealpha=1, edgecolor="none", borderaxespad=.1)
    finish(fig, HERE/"figures/calibration")


def third_route():
    folder = ROOT/"lxb-noise-adaptive-quantum-compiler/results/extension"
    leaves = pd.read_csv(folder/"e19_leaves.csv")
    fig, (a, b) = pair(height=3.26)
    for ax, seed, family, wire, title in [
            (a, 1354, "toffoli_n3", 6, "A   Toffoli, map 1354"),
            (b, 1363, "sat_n7", 11, "B   SAT, map 1363")]:
        key = f"{seed}_qasmbench_{family}"
        block = 1345+4*((seed-1345)//4)
        with np.load(folder/f"e18_{block}.npz") as group:
            wires, table = group[key+"_wires"], group[key+"_corners"]
        axes = sorted(set(wires.ravel()))
        z = np.empty((len(table),)+(2,)*len(axes))
        for i, (w, f) in enumerate(zip(wires, table)):
            z[i] = f.reshape(tuple(2 if q in w else 1 for q in axes))
        stack = np.moveaxis(z, 1+axes.index(wire), 0).reshape(2, len(table), -1)
        cells = leaves.loc[(leaves.seed == seed) & (leaves.family == "qasmbench_"+family)
                           & (leaves.method == "precise")]
        assert len(cells) == 3 and (cells.wire1 == wire).all()
        x = np.unique(np.r_[np.linspace(0., 1., 161), cells.hi1.to_numpy()])
        curves = []
        for t in x:
            values = (1-t)*stack[0]+t*stack[1]
            curves.append((values.max(0)-values).max(1))
        y = np.array(curves)*100
        err = .44+5.56*x
        for rank, style, c in zip(cells["rank"], ["--", ":", "-."], ["0.24", "0.4", "0.28"]):
            ax.plot(err, y[:, rank-1], color=c, ls=style, lw=1.15, label=f"Rank {rank}")
        ax.plot(err, y.min(1), color=INK, lw=2.1, label="Best")
        ax.axhline(100*cells.worst.max(), lw=.8, color="0.53", zorder=0)
        ax.set(title=title, xlabel=f"Readout error on wire {wire} (%)", xlim=(.44, 6),
               ylabel="Worst loss (percentage points)", xticks=range(1, 7))
        ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=1, edgecolor="none",
                  columnspacing=1., handlelength=2.5, borderaxespad=.12)
        lo, hi = y[:, cells["rank"].to_numpy()-1].min(), y[:, cells["rank"].to_numpy()-1].max()
        ax.set_ylim(lo-.08*(hi-lo), hi+.08*(hi-lo))
    finish(fig, HERE/"figures/third_route")


def one_truth():
    folder = ROOT/"lxb-noise-adaptive-quantum-compiler/results/extension"
    q = pd.read_csv(folder/"e22_limits.csv")
    q = q[q.quartets > 0].copy()
    q["gain"] = 100*(q.none-q.adaptive)
    q = q.sort_values("gain")
    names = {"cat": "Cat", "hs4": "HS4", "lpn": "LPN", "toffoli": "Toffoli"}
    labels = [f"{names[t.family.split('_')[1]]} {t.seed}" for t in q.itertuples()]
    fig, (a, b) = pair(3.8, widths=(1.05, 1))
    y = np.arange(len(q))
    fixed = 100*(q.none-q.fixed)
    a.hlines(y, fixed, q.gain, color=GREY, lw=1.2)
    a.scatter(fixed, y, label="Prewritten", marker="s", edgecolor=INK, facecolor="white", s=29, zorder=3)
    a.scatter(q.gain, y, label="Adaptive", color=INK, s=15, zorder=4)
    a.set(title="A   Two questions with one false reply allowed", yticks=y, yticklabels=labels,
          xticks=np.arange(0., .91, .2), xlim=(-.035, .9), ylim=(-.65, 9.65),
          xlabel="Reduction in worst loss (percentage points)")
    a.legend(loc="lower right", borderaxespad=.2)
    panel = pd.read_csv(folder/"e23_panel.csv")
    k = np.arange(10)
    for name, color, ls, label, marker in [("fixed", GREY, "--", "Prewritten", "s"),
                                          ("adaptive", INK, "-", "Adaptive", "o")]:
        counts = (panel[name+"_target"].to_numpy()[:, None] <= k).sum(0)
        b.step(k, counts, where="post", label=label, color=color, ls=ls, lw=1.55)
        i = np.r_[True, np.diff(counts) > 0]
        b.plot(k[i], counts[i], marker, ms=4, color=color, mfc="white" if name == "fixed" else color)
    b.set(title="B   Cases reaching the original target", xticks=k, xlim=(-.2, 9.3), ylim=(0, 289),
          xlabel="Available questions", ylabel="Cases out of 264", yticks=[0, 50, 100, 150, 200, 264])
    b.text(5.18, 244, "All 264 by five", fontsize=9)
    b.annotate("Two more at eight", (8, 130), (6.8, 181), ha="center",
               arrowprops=dict(arrowstyle="-", lw=.75, color=GREY), fontsize=9)
    b.legend(loc="upper left", borderaxespad=0)
    finish(fig, HERE/"figures/one_truth")


if __name__ == "__main__":
    stable_service()
    dispatch_steps()
    energy_timing()
    opening()
    admission()
    score_intervals()
    dispatch_clock()
    match_access()
    early_information()
    chip_menu()
    panel_pairs()
    assay_stock()
    partition_games()
    diagnostic_tests()
    capacity()
    near_independence()
    excess_reserve()
    mailing()
    calibration()
    third_route()
    one_truth()
