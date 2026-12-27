"""Draw the December studies from versioned result tables."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROBOT = ROOT / "math-weekly2026-robot-deployment"
BEER = ROOT / "mathorcup2026-bigdata-a-beer/second_round"
HERE = ROOT / "reanalysis"
INK, GREY = "0.08", "0.38"
mpl.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": INK, "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "0.3", "xtick.color": GREY,
                     "ytick.color": GREY, "ytick.major.size": 0, "axes.axisbelow": True,
                     "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42})


def finish(fig, dst):
    for ax in fig.axes:
        ax.grid(axis="y", color="0.89", linewidth=.7)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst.with_suffix(".png"), dpi=200, facecolor="white")
    fig.savefig(dst.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def robot():
    path = ROBOT / "results/extension"
    one, two = (pd.read_csv(path / f"{prefix}stress.csv") for prefix in ("", "pair_"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.42), layout="constrained")
    for ax, k in [(a, 1), (b, 2)]:
        ax.set_title(f"{'A' if k == 1 else 'B'}    {['One supplier lost', 'Two suppliers lost'][k-1]}", pad=10)
        for df, tag, color, marker in [(one, "Protect against one", INK, "o"),
                                        (two, "Protect against two", GREY, "s")]:
            s = df[df["count"] == k].groupby("policy", sort=False).npv.min()
            s = s.drop(["cap_0", "cap_100"], errors="ignore")
            ax.plot(range(len(s)), s / 100, marker=marker, label=tag, color=color, ms=5,
                    markerfacecolor="white" if marker == "s" else color, ls="--" if marker == "s" else "-", lw=1.4, markeredgewidth=1.2)
        ax.set_xticks(range(6), ["0", "0.5", "1", "2", "5", "10"])
        ax.set_xlabel("Normal NPV loss cap (%, discrete cases)", labelpad=7)
        ax.set_ylabel("Worst NPV (million CNY)" if k == 1 else "")
        ax.set_ylim((36, 72) if k == 1 else (10, 47))
        ax.legend(loc="lower right" if k == 1 else "lower center")
    finish(fig, ROBOT / "figures/extension/outages")


def joint():
    data = pd.read_csv(ROBOT / "results/extension/joint.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.15), layout="constrained")
    y = [6, 5, 4, 2.5, 1.5, .5]
    for ax, field, factor, title in [
            (a, "guarantee", 100, "A    Minimum target retained (%)"),
            (b, "worst_npv", .01, "B    Worst NPV (million CNY)")]:
        t = data.pivot(index=["count", "cap_pct"], columns="priority", values=field) * factor
        ax.hlines(y, t.value, t.service, color="0.55", lw=1.4)
        ax.scatter(t.value, y, s=28, marker="o", color=INK, label="Value first", zorder=3)
        ax.scatter(t.service, y, s=30, marker="s", edgecolor=INK, facecolor="white",
                   linewidth=1.15, label="Service first", zorder=3)
        ax.set_yticks(y, [f"{n} loss{'es' if n > 1 else ''}   {cap:g}%" for n, cap in t.index] if ax == a else [])
        ax.set_title(title, pad=8)
        ax.set_ylim(0, 7.5)
        ax.set_xlim(-2, 70)
        ax.set_xticks(np.arange(0, 71, 10))
        ax.legend(loc="upper left", ncol=2)
    finish(fig, ROBOT / "figures/extension/joint")


def beer():
    data = pd.read_csv(BEER / "results/extension/screening.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.42), layout="constrained")
    styles = [("mcar00", "No added mask", INK, "o"), ("blk_calibrated70", "Fixed 70 assays", INK, "s"),
              ("mcar70", "70% random loss", GREY, "D"), ("blk_routine23", "Routine 23 assays", GREY, "^")]
    for (key, label, color, marker), ls in zip(styles, ["-", "--", "-.", ":"]):
        x = data[data.scenario == key]
        a.plot(x.slots * 2, x.hits, marker=marker, color=color, label=label, lw=1.3, ms=4, ls=ls, markerfacecolor="white" if marker in "s^" else color)
        if key != "mcar00":
            b.plot(x.slots * 2, 100 * x.turnover, marker=marker, color=color, label=label, lw=1.3, ms=4, ls=ls, markerfacecolor="white" if marker in "s^" else color)
    a.plot([10, 50], [5.9, 29.5], color="0.65", lw=1.1, ls="-", label="Random review")
    a.set_title("A    Sensory positives detected (n = 59)", pad=10)
    b.set_title("B    Replacement of selected beers", pad=10)
    a.set_ylabel("Mean hits per 250 beers")
    b.set_ylabel("Turnover vs no added mask (%)")
    for ax in (a, b):
        ax.set_xticks(range(10, 51, 10))
        ax.set_xlabel("Review capacity (%)", labelpad=7)
    a.set_ylim(0, 45)
    b.set_ylim(0, 70)
    a.legend(loc="upper left", fontsize=7.6)
    b.legend(loc="upper right")
    finish(fig, BEER / "figures/extension/review")


def panels():
    path = BEER / "results/extension"
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.45), layout="constrained")
    for prefix, label, col, marker, offset in [("", "Any 70", INK, "o", -.12),
                                                 ("matched_", "Matched counts", GREY, "s", .12)]:
        data = pd.read_csv(path / f"{prefix}panel_repeats.csv")
        means = data.groupby(["slots", "panel"]).hits.mean().unstack("panel")
        fixed = means.pop("p00")
        assert means.shape == (5, 99)
        x = np.sort(means.loc[10].values)
        a.step(np.r_[14, x, 23], np.r_[0, np.arange(1, 100), 99], where="post", lw=1.55,
               ls="--" if prefix else "-", color=col, label=label)
        delta = means.rsub(fixed, axis=0)
        y = np.arange(5) + offset
        b.hlines(y, delta.quantile(.1, axis=1), delta.quantile(.9, axis=1), color=col, lw=1.6)
        b.scatter(delta.median(axis=1), y, marker=marker, edgecolor=col,
                  facecolor="white" if prefix else col, s=30, label=label, zorder=3)
    a.axvline(fixed.loc[10], color=GREY, ls=":", lw=1.3)
    a.text(fixed.loc[10]+.19, 7, "Fixed 70", color=INK, fontsize=8)
    a.set_title("A    Fifty reviews, 99 panels per group", pad=8)
    a.set_xlabel("Mean hits per 250 beers", labelpad=7)
    a.set_ylabel("Panels at or below this hit count")
    a.set_xlim(14, 23)
    a.set_ylim(-3, 104)
    a.set_xticks([14, 16, 18, 20, 22])
    a.legend(loc="upper left")
    b.axvline(0, ymin=.15, lw=.85, color=GREY)
    b.set_yticks(np.arange(5), [25, 50, 75, 100, 125])
    b.set_ylim(5.4, -.7)
    b.set_ylabel("Reviews per 250 beers")
    b.set_title("B    Fixed panel advantage across budgets", pad=8)
    b.set_xlabel("Mean hits with fixed panel minus control", labelpad=7)
    b.legend(loc="lower center", ncol=2)
    finish(fig, BEER / "figures/extension/panels")


def pricing():
    folder = ROBOT / "results/extension"
    choice = pd.read_csv(folder / "menu.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for d, marker, col in [(1, "o", INK), (2, "s", GREY)]:
        x = choice[choice["count"] == d]
        target = np.arange(x.groupby("sector").last_pct.max().min()+1)
        value = np.array([x[(x.first_pct <= z) & (x.last_pct >= z)].normal.sum() for z in target])
        a.step(target, (value[0]-value)/100, where="post", color=col, lw=1.6, ls="-" if d == 1 else "--",
               label=["One lost", "Two lost"][d-1])
        a.scatter(target[-1], (value[0]-value[-1])/100, marker=marker, color=col, s=23)
    a.set_xlabel("Common target retained (%)")
    a.set_ylabel("Normal NPV forgone (million CNY)")
    a.set_title("A    Price of a uniform promise", pad=9)
    a.set_xticks([0, 20, 40, 60, 80])
    a.set_xlim(-2, 90)
    a.set_ylim(-.4, 8)
    a.legend(loc="upper left")
    part = pd.read_csv(folder / "sectors.csv")
    tab = part[(part["count"] == 2) & (part.from_pct >= 20)].pivot(
        index="sector", columns="from_pct", values="increment")/100
    tab.loc[7] = tab.loc[:3].sum()
    for t, col, dy in [(20, INK, .17), (30, GREY, -.17)]:
        y = np.arange(4)+dy
        v = tab.loc[[7, 6, 4, 5], t]
        b.barh(y, v, height=.29, color=col if t == 20 else "white", edgecolor=col, lw=1.1,
               label=f"{t}% to {t+10}%", zorder=2)
        for i, p in zip(y, v):
            b.text(p+.05, i, "<0.01" if 1e-7 < p < .005 else f"{p:.2f}", va="center", fontsize=8)
    b.set_yticks(range(4), ["Other four", "Science education", "Public reception", "Emergency response"])
    b.set_xlim(0, 3.7)
    b.set_ylim(-1.1, 3.6)
    b.set_title("B    Two losses, cost of the next ten points", pad=9)
    b.set_xlabel("Additional loss (million CNY)")
    b.legend(loc="lower center", ncol=2)
    finish(fig, ROBOT / "figures/extension/pricing")


def acquisition():
    path = BEER / "results/extension/acquisition"
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.55), layout="constrained", sharey=True)
    curves = [("adaptive", "Choose by gain", INK, "o", "-"), ("boundary", "Nearest cutoff", GREY, "s", "--"),
              ("frozen", "Frozen order", INK, "^", ":"), ("random", "Random", GREY, "D", "-.")]
    for ax, layout, title in zip(axes, ["original", "style"], ["A    Original folds", "B    Whole styles held out"]):
        table = pd.read_csv(path / f"{layout}_summary.csv").query("slots == 10")
        baseline = table.loc[table.rule == "routine", "hits"].item()
        for key, label, col, marker, ls in curves:
            x = table[table.rule == key].sort_values("queries")
            ax.plot(np.r_[0, x.queries], np.r_[baseline, x.hits], label=label,
                    marker=marker, color=col, lw=1.5, ls=ls, ms=4,
                    markerfacecolor=col if key == "adaptive" else "white", zorder=4 if key == "adaptive" else 2)
        ax.set_title(title, pad=9)
        ax.set_xticks([0, 10, 25, 50, 75, 100])
        ax.set_yticks(np.arange(12, 24, 2))
        ax.set_ylim(11.3, 22.7)
        ax.set_xlabel("Additional assays per batch of 50")
    axes[0].set_ylabel("Flags found per 250 beers")
    axes[0].legend(ncol=2, loc="lower center", columnspacing=.9, fontsize=7.8)
    finish(fig, BEER / "figures/extension/acquisition")


def control():
    path = ROOT / "orsc-grid-frequency-response"
    table = pd.read_csv(path / "results/extension/overall.csv")
    policy = pd.concat([pd.read_csv(path / "results/extension/rolling_choices.csv"),
                        pd.read_csv(path / "results/extension/policy.csv")])
    base = policy[policy.gain == 14].groupby(["source", "choice"])[["minutes", "hours"]].sum()
    rate = (1000*base.minutes/base.hours).unstack()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.3, 3.6), layout="constrained")
    labels = ["DE 2020–22", "DE 2012–19", "FI 2020–26", "FI 2015–19", "FR 2015–19", "GB 2014–19"]
    for k, label, marker, col, off in [("plan", "Plan", "^", GREY, -.16), ("droop", "Droop", "s", GREY, 0),
                                        ("minimax", "Selected", "o", INK, .16)]:
        a.scatter(rate[k], np.arange(6)+off, marker=marker, s=32, label=label,
                  facecolor="white" if k == "droop" else col, edgecolor=col)
    a.set_title("A    Violations per 1,000 test hours", pad=9)
    a.set_xlabel("Minutes outside the band at reference gain")
    a.set_yticks(range(6), labels)
    a.set_ylim(5.55, -1.65)
    a.set_xlim(left=0)
    a.legend(loc="upper left", ncol=3, columnspacing=1.1)
    data = table[table.gain == 14].set_index("choice")
    for key, tag, offset in [
            ("droop", "Droop", (4, 6)), ("limited", "Effort limit", (-65, -11)),
            ("blend_50", "Equal blend", (-60, 4)), ("project", "Projected plan", (-77, -6)),
            ("minimax", "Selected", (5, -8)), ("plan", "Plan", (-25, 7)),
            ("band", "Band only", (5, 4))]:
        x, y = data.loc[key, ["effort", "minutes"]]
        b.scatter(x/1000, y/1000, color=INK, marker="o" if key=="minimax" else "s",
                  s=40 if key=="minimax" else 22, facecolor=INK if key=="minimax" else "white")
        b.annotate(tag, (x/1000, y/1000), xytext=offset, textcoords="offset points", fontsize=8)
    b.set_title("B    Operating effort and violations", pad=9)
    b.set_xlabel("Sum of absolute inputs (thousands)")
    b.set_ylabel("Violation minutes (thousands)")
    b.set_xlim(0, 615)
    b.set_ylim(3, 10.4)
    finish(fig, path / "figures/extension/control")


def portfolio():
    fig, axs = plt.subplots(2, 2, figsize=(10.6, 6.7), layout="constrained")
    a, b, c, d = axs.flat
    data = HERE / "results"
    cup = pd.read_csv(data / "worldcup.csv")
    for prefix, name, color, y in [("combined", "Features + Elo", INK, -.11),
                                    ("contest features", "Features refit", GREY, .11)]:
        m = cup[cup.model.str.startswith(prefix)].set_index("weighting")
        t = m.loc[["match_weighted", "equal_cups", "omit_2018", "omit_2022", "omit_2026"]]
        a.scatter(t.loss_minus_elo, np.arange(5) + y, color=color, label=name, s=32, marker="o" if y < 0 else "s", facecolors="none" if y > 0 else color)
    a.axvline(0, color=GREY, lw=.9)
    a.set_yticks(range(5), ["By match", "By cup", "Omit 2018", "Omit 2022", "Omit 2026"])
    a.set_ylim(4.5, -1.7)
    a.set_xlim(-.05, .03)
    a.set_xlabel("Log loss minus Elo (lower is better)")
    a.set_title("A    World Cup  /  unit of averaging")
    a.legend(loc="upper left", ncol=2)
    comp = pd.read_csv(data / "compiler.csv")
    b.plot(range(len(comp)), 57 - comp.matched, color=INK, lw=2, marker="o")
    b.set_xticks(range(len(comp)), comp.budget)
    b.set_yticks(range(5))
    b.set_ylim(-.3, 4.6)
    b.set_xlabel("Candidates scored exactly per circuit, at most")
    b.set_ylabel("Misses among 57 circuits")
    b.set_title("B    Compiler  /  proxy shortlist")
    b.annotate("228 scores recover all 57 maxima", xy=(3, 0), xytext=(2.02, 2.9),
               arrowprops=dict(arrowstyle="->", color=GREY), color=INK, fontsize=9)
    runs = pd.read_csv(data / "dispatch.csv")
    runs = runs[runs.run.str.contains("_e60$")].reset_index(drop=True)
    for i, label, color in [(0, "16 vehicles per 240 requests", INK), (1, "32 vehicles per 240 requests", GREY)]:
        g = runs.iloc[i::2]
        for metric, style in [("share_periods", "--"), ("share_optimum", "-")]:
            c.plot(range(5), 100*g[metric], color=color, lw=1.8, ls=style, marker=("o" if i == 0 else "s") if style == "-" else "",
                   label=label if style == "-" else None, ms=4)
    c.set_xticks(range(5), ["1", "2", "4", "8", "12.5"])
    c.set_ylim(-5, 108)
    c.set_title("C    Ride pooling  /  eligible value vs periods")
    c.set_ylabel("Share fitting the device (%)")
    c.set_xlabel("Demand multiplier at 60 s · solid = value, dashed = periods")
    c.legend(loc="lower left")
    delta = pd.read_csv(data / "beer.csv").sort_values("mean_change")
    d.bar(range(50), delta.mean_change, color=INK, width=.86)
    d.set_xlabel("Sensory attributes ordered by mean change")
    d.set_ylabel("Change in mean test R²")
    d.set_title("D    Beer  /  adding style to chemistry")
    d.set_xticks([])
    d.text(.04, .9, "31 attributes gain · 19 lose", transform=d.transAxes, color=INK)
    d.axhline(0, color=GREY, lw=.8)
    finish(fig, HERE / "figures/comparisons")


def fairness():
    frontier = pd.read_csv(ROBOT / "results/extension/fair_prices.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.35), layout="constrained")
    for d, color, line, name in [(1, GREY, "--", "One supplier"), (2, INK, "-", "Two suppliers")]:
        df = frontier[frontier["count"] == d]
        a.step(df.min_cost, df.lowest, where="post", color=color, ls=line, label=name)
    a.set(xlim=(-5, 650), ylim=(0, 90), ylabel="Lowest promise (%)")
    a.set_title("A    Guarantee across all seven sectors")
    a.legend(loc="lower right")
    df = frontier[frontier["count"] == 2]
    for key, ls, color, name in [("sector_1", "-", INK, "Hotels & retail"),
                                  ("sector_2", "--", GREY, "Elder care"),
                                  ("sector_5", ":", INK, "Emergency")]:
        b.step(df.min_cost, df[key], where="post", color=color, ls=ls, lw=1.5, label=name)
        chosen = [df[df.min_cost <= v][key].iat[-1] for v in [150,153]]
        b.scatter([150,153],chosen,s=18,color=color,zorder=4)
    b.set(xlim=(140, 175), ylim=(24, 63), yticks=[27,30,40,48,52], ylabel="Sector promise (%)")
    b.set_title("B    Protection against two outages")
    b.legend(loc="upper center",ncol=3,fontsize=7.7,columnspacing=1.25,handlelength=2)
    for ax in (a, b):
        ax.set_xlabel("Allowed loss of normal NPV (10,000 CNY)")
    finish(fig, ROBOT / "figures/extension/fairness")


def plates():
    results = pd.read_csv(BEER / "results/extension/acquisition/plate_totals.csv")
    rows = [(1,"individual","25 rounds · sequential"),
            (5,"joint","5 rounds · joint"),
            (5,"individual","5 rounds · individual"),
            (5,"single_joint","5 rounds · one field, joint"),
            (5,"single_sum","5 rounds · one field, sum"),
            (25,"joint","1 round · joint"),
            (25,"individual","1 round · individual")]
    fig, axes = plt.subplots(1, 2, figsize=(9,3.6), sharey=True, layout="constrained")
    for a, (layout, title) in zip(axes, [("original","A    Original folds"), ("style","B    Unseen styles")]):
        d = results[results.layout == layout]
        for j, (width, rule, _) in enumerate(rows):
            v = d[(d.width==width)&(d.rule==rule)].hits.to_numpy()
            a.hlines(j,v.min(),v.max(),color=GREY, lw=1)
            a.scatter(v,[j]*3,s=23,edgecolor=GREY,facecolor="white",zorder=2)
            a.scatter(v.mean(),j,s=20,marker="D",color=INK,zorder=3)
            a.text(24.2,j,f"{v.mean():.2f}",horizontalalignment="right",va="center",fontsize=8.5)
        a.set(xlim=(10.9,24.4),xticks=[12,14,16,18,20,22],xlabel="Flags in 50 reviews")
        a.set_title(title)
    axes[0].set_yticks(range(len(rows)),[x[2] for x in rows])
    axes[0].set_ylim(6.5,-.5)
    finish(fig, BEER / "figures/extension/plates")


if __name__ == "__main__":
    fairness()
    plates()
    robot()
    joint()
    beer()
    panels()
    pricing()
    acquisition()
    control()
    portfolio()
