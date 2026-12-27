"""Monochrome figures for Decisions under changing constraints."""
from figures import HERE, ROOT, ROBOT, INK, GREY, finish
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    b.legend(loc="upper right", borderaxespad=0, fontsize=7.8)
    b.annotate("278 rows", (20, 278), (17, 177), ha="left",
               arrowprops=dict(arrowstyle="->", color=GREY, lw=.85))
    finish(fig, HERE/"figures/score_intervals")


if __name__ == "__main__":
    stable_service()
    dispatch_steps()
    energy_timing()
    opening()
    admission()
    score_intervals()
