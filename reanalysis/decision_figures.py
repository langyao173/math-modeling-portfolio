"""Figures for the decision studies. Run from the repository root."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures import HERE, ROOT, INK, GREY, finish


def study(folder, file):
    return pd.read_csv(ROOT / folder / "results/extension" / file)


def paired():
    return plt.subplots(1, 2, figsize=(9, 3.38), layout="constrained")


def dispatch():
    x = study("qpool-quantum-ridepooling", "e5_frontier.csv")
    x["price"] = x.from_seconds_numerator / x.denominator / 60
    x["new"] = x.groupby(["run", "period"]).requests.diff().fillna(x.requests)
    totals = x.groupby("price").new.sum().cumsum()
    case = x[(x.run == "f8_e300_s11") & (x.period == 1)]
    fig, (a, b) = paired()
    a.step([*totals.index, 36], [*totals, totals.iat[-1]], where="post", color=INK, lw=1.7)
    for p, label, position in [(10, "10 min · 737", (1, 1010)), (20, "20 min · 1,351", (18, 855)),
                               (32, "32 min · 1,407", (23, 1110))]:
        y = totals.loc[:p].iat[-1]
        a.scatter(p, y, color=INK, s=12)
        a.annotate(label, (p, y), position, arrowprops=dict(arrowstyle="-", color=GREY), fontsize=8.5)
    a.set(xlim=(0, 36), ylim=(0, 1510), ylabel="Accepted request opportunities",
          yticks=[0, 350, 700, 1050, 1400])
    a.set_title("A    All 435 dispatch periods")
    b.step([*case.price, 19], [*case.requests, case.requests.iat[-1]], where="post", color=INK, lw=1.7)
    b.scatter(case.price, case.requests, color=INK, s=14)
    b.annotate("2 → 6 requests\n+28 vehicle minutes", (7, 5), (8.8, 2.0),
               arrowprops=dict(arrowstyle="->", color=GREY))
    b.set(xlim=(0, 19), ylim=(0, 10.7), ylabel="Accepted requests", xticks=[0, 3, 6, 7, 10, 14, 16, 19])
    b.set_title("B    One period with eight vehicles")
    for ax in (a, b):
        ax.set_xlabel("Value of one request (vehicle minutes)")
    finish(fig, HERE / "figures/dispatch_prices")


def tournament():
    weights = pd.read_csv(HERE / "results/daily_weights.csv")
    losses = pd.read_csv(HERE / "results/daily_scores.csv").set_index("method")
    fig, (a, b) = paired()
    for name, col, ls, desc in [("2_full_reset", INK, "-", "Restart"),
                                ("2_full_carry", GREY, "--", "Carry forward")]:
        g = weights.loc[weights.method == name].reset_index(drop=True)
        for year, t in g.groupby(g.date.str[:4]):
            xx = t.index
            a.step([*xx, xx[-1]+1], [*t.w_combined, t.post_combined.iloc[-1]], where="post",
                   color=col, lw=1.5, ls=ls, label=desc if year == "2018" else None)
            if name == "2_full_reset":
                a.text(np.mean(xx), 1.05, year, ha="center", fontsize=8.5)
                if xx[0]:
                    a.axvline(xx[0], ls=":", lw=.8, color=GREY)
    a.set(xlim=(0, len(g)), ylim=(-.03, 1.16), xlabel="Match dates elapsed across three tournaments",
          ylabel="Weight on the Elo combination")
    a.legend(loc="lower left", bbox_to_anchor=(.0, -.01))
    a.set_title("A    Daily weights at full learning rate")
    years = ["2018", "2022", "2026"]
    for j, (name, desc, m) in enumerate([("2_full_carry", "Carry forward", "o"),
                                          ("2_full_reset", "Restart", "s"),
                                          ("2_bounded_reset", "Restart, rate 1/6", "^")]):
        diff = losses.loc[name, years]-losses.loc["2_half", years]
        b.scatter(np.arange(3)+.16*(j-1), 1000*diff, marker=m, s=32, label=desc,
                  color=INK, facecolors="white" if j != 1 else INK, zorder=3)
    b.set_xticks(range(3), years)
    b.axhline(0, color=GREY, lw=1)
    b.set(xlim=(-.55, 2.5), ylim=(-22, 31), xlabel="Tournament",
          ylabel="Log loss vs 50:50 mix (× 1,000)")
    b.set_title("B    Change in loss per match")
    b.legend(loc="upper left")
    finish(fig, HERE / "figures/tournament")


def small_samples():
    fig, (a, b) = paired()
    raw = pd.read_csv(HERE / "results/trend_patterns.csv")
    for j, (name, label, marker) in enumerate([("short_drift", "Full drift", "o"), ("pool5", "Shared weight", "^"),
                                               ("group5", "Pattern weight", "s")]):
        y = raw[raw.method == name].set_index("pattern").loc[["turn", "slower", "faster"]]
        a.scatter(np.arange(3)+.15*(j-1), y.mean_ape*100, marker=marker, s=31, label=label, color=INK,
                  facecolors=INK if j == 2 else "white", zorder=3)
    a.set_xticks(range(3), ["Turn / flat\n373", "Slower\n405", "Faster\n310"])
    a.set(ylabel="Three-horizon mean APE (%)", ylim=(7, 10.8), xlim=(-.4, 2.4))
    a.legend(loc="upper right")
    a.set_title("A    How far should a recent drift continue?")
    x = study("mathorcup2026-bigdata-a-beer", "e4_attributes.csv")
    g = x[x.k == 2].drop(columns="k").set_index("rule")
    delta = (g.loc["learned_shrinkage"]-g.loc["chemistry"]).sort_values()
    b.bar(np.arange(len(delta)), delta, width=.85, color=INK)
    b.axhline(0, color=GREY, lw=.7)
    b.set(xlabel="Sensory attributes, ranked by change", xticks=[], ylabel="Change in standardised MSE")
    b.set_title("B    Tasting two beers of a new style")
    b.text(.92, .35, f"{sum(delta < 0)} / 50 improve", ha="right", transform=b.transAxes)
    finish(fig, HERE / "figures/small_samples")


def policy_choice():
    fig, (a, b) = paired()
    x = study("shuwei2026-c-restocking", "e6_summary.csv")
    for name, lab, marker, ls in [("static_pair", "2 rules", "o", "-"), ("rollouts", "4 rules", "s", "--"),
                                  ("all_five", "5 rules", "^", ":")]:
        g = x[x.rule == name]
        a.plot(g.simulations, 1000*g.worst_regret, color=INK, lw=1.2, ls=ls, marker=marker, ms=4, label=lab)
    a.axhline(1000*x.loc[x.rule == "retrospective_minimax", "worst_regret"].item(), color=GREY, lw=1)
    a.text(27, 7.44, "Best fixed lottery", color=GREY, fontsize=8)
    a.set(ylim=(4.8, 19.2), xlabel="Pilot simulations", ylabel="Worst mean regret (× 1,000)",
          xticks=[6, 12, 18, 24, 30, 36, 45])
    a.legend(loc="upper right")
    a.set_title("A    Selecting a restocking rule")
    x = study("meituan2026-coupon-uplift", "e5_summary.csv")
    for name, lab, m in [("logit", "Logistic", "s"), ("boosting", "Boosting", "o")]:
        g = x[(x.capacity == .3) & (x.learner == name)].set_index("rule").loc[
            ["random", "pooled", "match_only", "joint_50"]]
        xx = np.arange(4)+(.085 if name == "logit" else -.085)
        b.errorbar(xx, g.estimated, yerr=[g.estimated-g.minimum, g.maximum-g.estimated],
                   color=INK, marker=m, mfc=INK if name == "logit" else "white", ms=5, capsize=3,
                   label=lab, lw=1, ls="none")
    b.set_xticks(range(4), ["Random", "List\nonly", "Match on\nfixed list", "Joint"])
    b.set(ylim=(17, 28.6), xlim=(-.48, 3.48), ylabel="Additional visits per 1,000 eligible")
    b.legend(loc="lower right")
    b.set_title("B    Allocating two equal email quotas")
    finish(fig, HERE / "figures/policy_choice")


def guarded():
    fig, (a, b) = paired()
    x = pd.read_csv(HERE / "results/guarded_paths.csv")
    x = x[x.method == "2_guarded_reset"].reset_index(drop=True)
    days = np.arange(1,len(x)+1)
    a.vlines(days, x.share, 1, color=GREY, lw=.75)
    a.scatter(days, x.share, s=12, color=INK)
    j = x.unrestricted_remaining.idxmin()
    a.annotate("27 Jun 2026 · 60.16%", (j+1,x.share.iat[j]), (30,.22),
               arrowprops=dict(arrowstyle="->", color=GREY), fontsize=8.5)
    a.set(ylim=(-.04,1.11), ylabel="Feasible share of the fast forecast")
    a.set_title("A    How far can the weights move?")
    b.plot(days,x.unrestricted_remaining, color=GREY, ls="--", lw=1.25, label="Full update")
    b.plot(days,x.worst_remaining, color=INK, lw=1.25, label="Constrained update")
    b.axhline(0,color=GREY,lw=.65)
    b.set_ylabel("Worst remaining slack (log-loss units)")
    b.set_title("B    Least favourable result on each date")
    b.legend(loc="upper left")
    for ax in [a,b]:
        for _,g in x.groupby(x.date.str[:4]):
            if g.index[0]:
                ax.axvline(g.index[0]+.5, color=GREY, ls=":", lw=.7)
        ax.set(xlim=(0,83),xlabel="Match date, in order across three tournaments")
    finish(fig, HERE / "figures/guarded")


def storage():
    fig, (a, b) = paired()
    folder = ROOT / "orsc-grid-frequency-response"
    totals = pd.read_csv(folder / "results/extension/effort_summary.csv")
    periods = pd.read_csv(folder / "results/extension/effort_periods.csv")
    for name, label, ls, marker in [("droop","Droop","--","o"), ("blend","Blend",":","s"),
                                     ("fixed","Fixed penalty","-","^"), ("variable","Variable penalty","-.","D")]:
        g = totals[(totals.gain==14)&(totals.choice==name)]
        a.plot(g.effort/1000,g.minutes/1000,lw=1.2,marker=marker,ms=4,ls=ls,label=label,
               color=INK if name in ("fixed","droop") else GREY,mfc="white" if name!="fixed" else INK)
    a.set(xlabel="Absolute input (thousands)",ylabel="Minutes outside band (thousands)",
          ylim=(2.4,11.8), xlim=(26,277))
    a.legend(loc="upper right")
    a.set_title("A    Four hourly effort budgets")
    g = periods[(periods.gain==14)&(periods.budget==4.5)]
    paired_loss = g.pivot(index=["source","lag_days"],columns="choice",values="minutes")
    reduction = (paired_loss.droop-paired_loss.fixed).unstack().iloc[:,::-1]
    for j,row in enumerate(reduction.values):
        b.plot([min(row),max(row)],[j,j],color=GREY,lw=.8)
        b.scatter(row,np.full(4,j),s=24,facecolors="white",edgecolors=INK,zorder=3)
    b.set_yticks(np.arange(6),["DE · Netztransparenz","DE · TransnetBW","FI · Fingrid",
                               "FI · Zenodo","FR · RTE","GB · National Grid"])
    b.invert_yaxis()
    b.set_xlabel("Fewer minutes outside band per 90 days")
    b.set_xlim(left=0)
    b.set_title("B    Fixed penalty vs droop at 4.5 units/h")
    finish(fig, folder / "figures/extension/effort")


def power_schedule():
    folder = "ising-challenge2026-datacenter-qubo"
    x = study(folder, "e8_cuts.csv").query("case=='free'")
    prices = study(folder, "e9_prices.csv")
    fig, (a, b) = paired()
    a.plot(x.slot, x.dense_pairs, "o-", ms=3.6, lw=1.1, color=INK, label="All pairs")
    a.plot(x.slot, x.sweep_bound, "s--", ms=3, lw=1.1, color=GREY, mfc="white", label="Sweep bound")
    a.set(yscale="log", xticks=[0,4,8,12,16,20,23], yticks=[1,1e2,1e4,1e6,1e8,1e10],
          ylabel="Pairs or entries scanned", xlabel="Hour index", ylim=(1,2e11))
    a.set_title("A    Transitions without a peak limit")
    a.legend(loc="lower left")
    b.plot(prices.cap/1e6, prices.cost, "o", color=INK, ms=4)
    for i, label, xy in [(0,"Minimum feasible\n24.604 kW",(27,88.0)),
                         (8,"Submitted cap\n31.646 kW",(33.6,84.5)),
                         (17,"Risk optimum\n43.437 kW",(39.5,82.6))]:
        row = prices.iloc[i]
        b.annotate(label, (row.cap/1e6, row.cost), xy, arrowprops=dict(arrowstyle="-",color=GREY),
                   ha="left",fontsize=8.4)
    b.set(xlabel="Peak allowance (kW)",ylabel="Expected cost + tail cost (USD)",
          xticks=[25,30,35,40,45], ylim=(80.2,89.6),xlim=(23.8,45))
    b.set_title("B    Optimal costs at specified limits")
    finish(fig, HERE/"figures/peak_cost")


def construction():
    proj = "simulation-challenge2026-a-energy-transition"
    short = study(proj,"e9_panels.csv")
    short = short[short["round"]==short["round"].max()]
    candidates = study(proj,"e11_grid.csv")
    long = candidates.query("variable==1.125 and fuel==1.25 and gas==1.25")
    assert len(short)==867 and len(long)==1734
    fig,(a,b) = paired()
    for table,col,shift,name in [(short,INK,-.18,"Through 25%"),(long,".62",.18,"Through 50%")]:
        carbon = -table.groupby("cell").cumulative_net_mt.max()/1000
        a.bar(carbon.index+shift,carbon,width=.35,label=name,color=col)
    a.set(xticks=range(6),xticklabels=["0","20","25","33⅓","40","50"],ylim=(0,6.1),
          ylabel="Smallest CO₂ reduction (Gt)",xlabel="Upper endpoint of delay regime (%)")
    a.set_title("A    Worst case over 289 expectations")
    a.legend(loc="upper right")
    limiting = -long[long.cell==5].pivot(index="solar_persistence",columns="wind_persistence",
                                         values="cumulative_net_mt")/1000
    radius = 1/32
    img = b.imshow(limiting.to_numpy(),origin="lower",extent=(-radius,1+radius,-radius,1+radius),
                   cmap="Greys",interpolation="nearest",aspect="auto")
    ix,j = np.unravel_index(limiting.to_numpy().argmin(),limiting.shape)
    b.scatter([j/16],[ix/16],s=32,facecolor="white",edgecolor=INK,linewidth=1.2)
    b.set(xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1],
          xlabel="Wind persistence",ylabel="Solar persistence")
    b.set_title("B    CO₂ reduction at 40–50% delay")
    fig.colorbar(img, ax=b, shrink=.88, label="Gt")
    b.set_axisbelow(True)
    img.set_zorder(2)
    for mark in b.collections:
        mark.set_zorder(3)
    finish(fig,HERE/"figures/construction")


def compiler_budget():
    work = pd.read_csv(HERE / "results/reinvest.csv")
    work = work[work["rank"] == 2].set_index("rule").loc[["original", "compact", "local", "pooled"]]
    family = study("lxb-noise-adaptive-quantum-compiler", "e15_decisions.csv")
    loss = family.pivot_table(index="family", columns="rule", values="loss", aggfunc="mean")
    loss = loss[["original", "conditional"]].mul(1000).sort_values("original")
    loss = loss[loss.max(axis=1) > 0]
    fig, (a, b) = paired()
    y = np.arange(len(work))[::-1]
    a.barh(y, work.flops / 1e9, height=.36, color=GREY)
    for i, row in zip(y, work.itertuples()):
        a.text(row.flops / 1e9 + .035, i, f"{row.misses}", ha="left", va="center")
    a.set(yticks=y, yticklabels=["Top two", "Cheaper plan", "Local refill", "Pool savings"],
          xlabel="Estimated operations (billions)", xlim=(0, 1.85), xticks=[0, .4, .8, 1.2, 1.6])
    a.set_title("A    Work budget · labels count misses")
    y = np.arange(len(loss))
    b.hlines(y, loss.original, loss.conditional, color=GREY, lw=1)
    b.scatter(loss.original, y, facecolor="white", edgecolor=INK, s=36, label="Top two", zorder=2)
    b.scatter(loss.conditional, y, marker="x", color=INK, s=26, label="Gap rule", zorder=3)
    b.legend(loc="lower right", frameon=False)
    b.set(yticks=y, yticklabels=loss.index.str.replace("qasmbench_", "", regex=False),
          xlabel="Mean success probability lost (×1,000)", xlim=(-.07, 2.35))
    b.set_title("B    Time budget · loss by circuit")
    finish(fig, HERE / "figures/compiler_budget")


def robot_sharing():
    folder = ROOT / "math-weekly2026-robot-deployment"
    sites = pd.read_csv(folder / "results/q3_sharing_cost.csv")
    sites = sites.iloc[:,[0,1,3,4,8]]
    sites.columns = ["radius","charge","value","units","links"]
    baseline = pd.read_csv(folder / "results/q3_sharing.csv").iloc[0,5]
    fig, (a,b) = paired()
    for r,col,ls,m in [(1, GREY, "--","o"),(1.5,INK,"-","s")]:
        g = sites[sites.radius==r]
        assert len(g)==9
        for ax,y in [(a,(g.value-baseline)/100),(b,g.links)]:
            ax.plot(g.charge*10,y,marker=m,ls=ls,color=col,ms=4,mfc="white",lw=1.4,label=f"{r:g} km")
    a.set_title("A    Value of transfers")
    a.set(ylabel="NPV gain (million CNY)",ylim=(-.5,9.3))
    b.set_title("B    Routes retained")
    b.set(ylabel="Active transfer routes",ylim=(-1,18),yticks=[0,4,8,12,16])
    for ax in (a,b):
        ax.set(xlabel="Annual cost per route (thousand CNY)",xticks=[0,30,60,90,120,150,180])
        ax.legend(loc="upper right")
    finish(fig,folder / "figures/extension/sharing")


def beer_original():
    folder = ROOT / "mathorcup2026-bigdata-a-beer/second_round"
    runs = pd.read_csv(folder / "q2/imp_summary.csv").set_index("group")
    main = pd.read_csv(folder / "q2/main_summary.csv").set_index("group")
    fig, (a, b) = paired()
    rates = [0, 30, 50, 70]
    for suffix, method, style, marker in [
        ("", "Copula", "-", "o"), ("@knn_z", "Scaled neighbours", "--", "s"),
        ("@iter_z", "Scaled iterative", "-.", "^"), ("@median", "Median", ":", "D")
    ]:
        ids = ["mcar00"] + [f"mcar{x}{suffix}" for x in rates[1:]]
        a.plot(rates, runs.loc[ids, "r2_t40"], label=method, linestyle=style,
               marker=marker, markersize=4, lw=1.45, color=INK, markerfacecolor="white")
    a.set(xticks=rates, xlabel="Assays masked at random (%)", ylabel="Mean sensory $R^2$")
    a.set_title("a   Recovering the profile", loc="left")
    a.legend(loc="lower left", frameon=False, fontsize=8)
    for key, label, marker, offset in [
        ("mcar00", "Complete", "o", (-26, 7)),
        ("mcar70", "70% random", "s", (-29, -15)),
        ("blk_no_hops_spices", "No hops or spices", "D", (-30, -15)),
        ("blk_routine23", "Routine 23", "^", (6, -2)),
        ("blk_no_yeast", "No yeast block", "v", (-78, -1))
    ]:
        point = main.loc[key, ["r2_t40", "fault_auc"]]
        b.plot(*point, marker=marker, color=INK, ms=5, ls="none")
        b.annotate(label, point, xytext=offset, textcoords="offset points", fontsize=8.5)
    b.set(xlim=(.205, .259), ylim=(.545, .67), xlabel="Mean sensory $R^2$", ylabel="Warning AUC")
    b.set_title("b   Separating two prediction tasks", loc="left")
    finish(fig, folder / "figures/extension/missing")


def grid_original():
    folder = ROOT / "orsc-grid-frequency-response"
    results = folder / "results/problem3/tables"
    capacity = pd.read_csv(results / "capacity_sensitivity.csv")
    delay = pd.read_csv(results / "delay_sensitivity.csv")
    fig, (a, b) = paired()
    for field, marker, style, label in [
        ("mean_violation_time_reduction_rate", "o", "-", "Violation time"),
        ("mean_risk_reduction_rate", "s", "--", "Risk integral")
    ]:
        a.plot(capacity.pmax_scale, capacity[field] * 100, color=INK, marker=marker,
               ls=style, label=label, lw=1.45, ms=5, mfc="white")
    a.set(xscale="log", xlabel="Capacity multiplier", ylabel="Mean reduction (%)", ylim=(-3, 36))
    a.set_xticks([.25, .5, 1, 2], labels=["0.25", "0.5", "1", "2"])
    a.set_xticks([], minor=True)
    a.legend(frameon=False, fontsize=8.5, loc="center left")
    a.set_title("a   Capacity and response", loc="left")
    levels = delay.groupby("b_response_mhz_per_pu_min")
    for (gain, rows), marker, style in zip(levels, ["o", "s", "^"], ["-", "--", ":"]):
        b.plot(rows.delay_min, rows.mean_violation_time_reduction_rate * 100,
               color=INK, marker=marker, ls=style, lw=1.45, ms=5, mfc="white",
               label=f"Gain {gain:g}")
    b.set(xlabel="Command delay (minutes)", ylabel="Violation time reduction (%)",
          xticks=[0, 1, 2, 5], ylim=(10, 34))
    b.legend(frameon=False, fontsize=8.5, loc="center left")
    b.set_title("b   Gain and lag", loc="left")
    finish(fig, folder / "figures/extension/capacity")


def demand():
    scores = pd.read_csv(HERE / "results/demand_scores.csv")
    pars = pd.read_csv(HERE / "results/demand_coefficients.csv")
    fig, (a, b) = paired()
    ratio = scores.under / (scores.under + scores.over)
    turn = pars[pars.pattern == "turn"].copy()
    turn["ratio"] = turn.under / (turn.under + turn.over)
    for rule, label, marker, ls in [
        ("both", "One coefficient", "s", "--"), ("rising", "Rising", "^", "-"),
        ("falling", "Falling", "v", ":")
    ]:
        avg = turn[turn.rule == rule].groupby("ratio").estimate.mean()
        a.plot(avg.index, avg, marker=marker, label=label, color=INK, lw=1.3, ls=ls, ms=5, mfc="white")
    a.set(ylabel="Retained slope fraction", ylim=(-.06, 1.06))
    a.set_title("a   After a turn or a flat segment", loc="left")
    a.legend(loc="center left", fontsize=8.2)
    for name, label, marker, ls in [
        ("priced", "Shared", "s", "--"), ("by_sign", "By sign", "o", "-"),
        ("level_reserve", "Level + reserve", "^", "-."), ("trend_reserve", "Trend + reserve", "D", ":")
    ]:
        b.plot(ratio, 100*(1-scores[name]/scores.symmetric), label=label, marker=marker,
               color=INK, mfc="white", lw=1.35, ls=ls, ms=4.5)
    b.set(ylabel="Loss reduction (%)", ylim=(-10, 45))
    b.set_title("b   Relative to a symmetric trend fit", loc="left")
    b.legend(loc="upper center", ncol=2, fontsize=7.6, columnspacing=.8, handlelength=1.9)
    for ax in [a, b]:
        ax.set(xticks=[.1, .25, .5, .75, .9], xlabel="Shortage share of unit costs")
    finish(fig, HERE / "figures/demand")


def chip_area():
    import json

    folder = HERE / "results"
    scores = pd.read_csv(folder/"chip_area.csv").set_index("candidate")
    winner = json.loads((folder/"chip_polygons.json").read_text(encoding="utf-8"))["cubic"]["winner"]
    fig, (a, b) = paired()
    a.plot([.1,.8,.1,.1], [.1,.1,.8,.1], color=INK, lw=1)
    x, y = np.array([(u/w, v/w) for u, v, w in winner["inner"]]).T
    a.fill(x, y, color=".85", ec=INK, lw=.8)
    a.set(xlabel="Thermal resistance weight", ylabel="Pressure weight", aspect="equal",
          xticks=[.1, .3, .5, .7], yticks=[.1, .3, .5, .7])
    a.text(.29, .32, "At least\n94.575%", ha="center", va="center", fontsize=9)
    a.set_title("a   Covered weights at width 0.2225", loc="center")
    ids = [779, 312, 311, 310]
    q = scores.loc[ids]
    levels = np.arange(len(q))
    b.hlines(levels-.11, 100*q.cubic_lower, 100*q.cubic_upper, lw=3, color=INK)
    b.plot([], [], lw=3, color=INK, label="All compatible cubics")
    b.plot(50*(q.archive_lower+q.archive_upper), levels+.11, "o", mfc="white",
           mec=INK, ms=5, label="Archived predictions")
    b.set_yticks(levels, labels=[f"{v:.5f}" for v in q.beta])
    b.set(xlabel="Preference area (%)", ylabel="Width ratio", ylim=(-.46, 4.25),
          xticks=[94.46, 94.50, 94.54, 94.58, 94.62])
    b.set_title("b   Who covers the largest area?", loc="left")
    b.legend(ncol=2, loc="upper center", fontsize=7.7, columnspacing=1.1)
    finish(fig, HERE/"figures/chip_area")


def temperature():
    paths = pd.read_csv(HERE/"results/adaptive_paths.csv")
    fig, axes = paired()
    for j, (k, a) in enumerate(zip([2, 6], axes)):
        g = paths[paths.method == f"{k}_adaptive_reset"].reset_index(drop=True)
        x = np.arange(1, len(g)+1)
        a.axhline(6*np.log(k), c=GREY, ls="--", lw=1.2, label="Fixed bound")
        a.step(x, g.bound, where="post", c=INK, lw=1.5, label="Adaptive bound")
        a.plot(x, g.regret, c=INK, lw=1, ls=":", label="Realised regret")
        eras = g.groupby("year", sort=True).size()
        for i in eras.cumsum().values[:-1]:
            a.axvline(i+.5, color=".7", lw=.6)
        a.set(xticks=eras.cumsum()-eras/2+.5, xticklabels=eras.index,
              ylim=(min(-.25, g.regret.min()-.18), 6.95*np.log(k)), xlim=(0,83),
              ylabel="Cumulative log-loss units")
        a.set_title(f"{'ab'[j]}   {k} models, reset at each tournament", loc="left")
        a.legend(ncol=3, frameon=False, loc="upper center", fontsize=7.2,
                 columnspacing=.85, handlelength=1.6, borderaxespad=.15)
    finish(fig, HERE/"figures/adaptive_bound")


def exceptions():
    folder = "fintechathon2026-credit-score-stability"
    historic = study(folder, "e8_frontier.csv")
    development = study(folder, "e9_development.csv").query("fold=='joint'")
    fig, axes = paired()
    for i, (a, frame) in enumerate(zip(axes, [historic, development])):
        for model, label, marker, ls in [("base_reference", "Reference", "s", "-"),
                                         ("strong_S", "Strong S", "o", "--")]:
            part = frame[frame.model == model].sort_values("ungated_changes")
            a.step([*part.ungated_changes, frame.ungated_changes.max()],
                   [*part.exceptions, part.exceptions.iat[-1]], where="post", color=INK, lw=1.1,
                   label=label, ls=ls)
            for status, group in part.groupby("status"):
                a.plot(group.ungated_changes, group.exceptions, marker=marker, color=INK,
                       ls="none", ms=4, mfc="white" if status == "unsupported" else INK)
        a.set(xlabel="Changes outside the gate", ylabel="Stability exceptions")
        a.legend(loc="upper right", fontsize=8)
        a.set_title(["a   Historical panel", "b   Three development folds"][i], loc="left")
    axes[0].annotate("28 changes, 11 exceptions", (28, 11), (4, 10.35), fontsize=8.4,
                     arrowprops=dict(arrowstyle="-", color=GREY, lw=.7))
    axes[0].set(ylim=(9.5, 22.5))
    finish(fig, HERE/"figures/exception_curves")


def stopping():
    folder = "shuwei2026-c-restocking"
    expected = study(folder, "e9_frontier.csv")
    hard = study(folder, "e9_hard.csv").drop_duplicates("budget")
    fig, (a, b) = paired()
    a.step(hard.budget, hard.regret*1000, where="post", ls="--", color=GREY,
           label="Cap on each trial", lw=1.55)
    a.plot(expected.budget, expected.regret*1000, lw=1.9, color=INK, label="Cap on the expectation")
    a.scatter(hard.budget, hard.regret*1000, s=18, color=GREY, zorder=4)
    a.set(xlabel="Simulation budget (calls)", xticks=[0, 6, 12, 18, 24, 27],
          ylabel="Worst mean regret (× 1,000)", ylim=(8.9, 20.5))
    a.set_title("A    A hard cap gives only three choices")
    a.legend(loc="lower left")
    b.axhline(0, color=GREY, lw=1)
    for key, lab, m, colour in [("e8", "Ten conditions", "o", GREY),
                                ("e9", "Every composition", "s", INK)]:
        y = study(folder, f"{key}_transfer.csv")
        if key == "e8":
            y = y[y.omit == "alpha+beta"]
        g = y.groupby("budget").calls.max()
        b.scatter(g.index, g - g.index, marker=m, color=colour, label=lab, s=27,
                  facecolors="none" if key == "e8" else colour)
    b.set(xlabel="Expected budget (calls)", ylabel="Largest excess over budget (calls)",
          xticks=[0, 6, 12, 18, 21, 24, 27], ylim=(-.60, 1.23))
    b.legend(loc="upper left", title="Spending constrained on", title_fontsize=8)
    b.set_title("B    Predicting an omitted duration setting")
    finish(fig, HERE / "figures/stopping")


def quotas():
    folder = "qpool-quantum-ridepooling"
    single = study(folder, "e6_quotas.csv")
    pooled = study(folder, "e6_pooled.csv")
    fig, (a, b) = paired()
    g = single[(single.run == "f8_e300_s11") & (single.period == 1) & single.quota.between(2, 6)]
    a.plot(g.quota, 6+7*(g.quota-2), color=GREY, ls="--", lw=1.4)
    a.plot(g.quota, g.exact/60, marker="o", lw=1.35, color=INK, markersize=4)
    a.annotate("4 requests take 21 min", (4, 21), (2.04, 28.5), fontsize=8.7,
               arrowprops=dict(arrowstyle="->", color=GREY))
    a.annotate("7 min per request", (5.25, 28.75), (4.05, 12), fontsize=8.7,
               arrowprops=dict(arrowstyle="-", color=GREY))
    a.set(xlabel="Requests served in the period", ylabel="Added driving (vehicle minutes)",
          xticks=[2, 3, 4, 5, 6], xlim=(1.9, 6.1), ylim=(4, 36))
    a.set_title("A    Which counts can a price reach?")
    z = pooled[(pooled.run == "all") & (pooled.supported == 0)]
    b.scatter(z.quota, (z.quoted-z.floor)/60, color=INK, s=15)
    b.annotate("14 min saved", (1080, 14), (520, 14.1), fontsize=8.7,
               arrowprops=dict(arrowstyle="->", color=GREY))
    b.set(xlim=(0, 1420), ylim=(0, 15.5), xlabel="Pooled request quota",
          ylabel="Driving saved (vehicle minutes)", xticks=[0, 350, 700, 1050, 1400])
    b.set_title("B    One exception at 47 pooled quotas")
    finish(fig, HERE / "figures/dispatch_quotas")


def revisions():
    folder = "ising-challenge2026-datacenter-qubo"
    scores = study(folder, "e12_changes.csv")
    single = study(folder, "e13_bottleneck.csv")
    edits = scores[(scores.priority == "edits") & (scores.expanded == 1)]
    fig, (a, b) = paired()
    for ax, metric, label in [(a, "edits", "Sum of changed job assignments"),
                              (b, "largest", "Most jobs changed at one step")]:
        for data, name, ls, mark, col in [(edits, "Minimise total changes", "-", "o", INK),
                                         (single, "Minimise largest change", "--", "s", GREY)]:
            ax.plot(data.cents, data[metric], linestyle=ls, marker=mark, color=col,
                    markersize=4, lw=1.5, label=name, markerfacecolor="white")
        ax.set(xlabel="Maximum excess risk cost (US cents)", xticks=edits.cents, ylabel=label)
    a.set_title("A    Following the full range of caps")
    a.set_ylim(0, 18500)
    a.legend(loc="upper right")
    b.set_title("B    The most demanding transition")
    b.set_ylim(140, 180)
    finish(fig, HERE / "figures/revisions")


def jump():
    folder = "ising-challenge2026-datacenter-qubo"
    groups = study(folder, "e5_groups.csv")
    job = study(folder, "e5_jobs.csv").merge(study(folder, "e14_jobs.csv"), on="job", validate="1:1")
    delta = np.zeros(24)
    for row in job[job.before != job.after].itertuples():
        g = groups.loc[int(row.group)]
        v = g.power_ticks/1e6*(1 if row.after == row.alternative else -1)
        delta[g.origin] -= v
        delta[g.destination] += v
    assert abs(delta.sum()) < 1e-9
    search = study(folder, "e14_search.csv")
    fig, (a, b) = paired()
    a.axhline(0, color=GREY, lw=.8)
    a.bar(range(24), delta, color=INK, width=.7)
    a.set(xlabel="Hourly slot", ylabel="New load minus previous load (kW)",
          xticks=[0, 3, 5, 7, 9, 11, 13, 15, 18, 21, 23], ylim=(-15.8, 18.4))
    for t in [5, 9, 11]:
        a.text(t, delta[t]+(.9 if t == 11 else -2.5), f"{delta[t]:+.2f}", ha="center", fontsize=8)
    a.set_title("A    Moving 99 jobs")
    b.semilogy(search.hour[:-1], search.labels[:-1], marker="o", ms=3.7, lw=1.4, color=INK)
    b.text(17, 2, "×", fontsize=16, ha="center")
    b.annotate("No prefix survives", (17, 4.5), (9, 28), fontsize=8.5,
               arrowprops=dict(arrowstyle="->", color=GREY))
    b.set(xlabel="Last processed slot", ylabel="Nondominated prefixes (log scale)",
          xticks=[0, 3, 6, 9, 12, 15, 17], xlim=(-.5, 18), ylim=(1, 1e6))
    b.set_title("B    Searching for a pair with at most 98")
    finish(fig, HERE / "figures/revision_jump")


def fused():
    folder = "lxb-noise-adaptive-quantum-compiler"
    timing = study(folder, "e16_timings.csv").pivot(index="seed", columns="method", values="seconds")
    pools = study(folder, "e16_pools.csv")
    best = pools.groupby(["seed", "family"]).exact.transform("max")
    first = pools[pools.exact >= best-1e-10].groupby(["seed", "family"])["rank"].min()
    fig, (a, b) = paired()
    a.plot([0, .85], [0, .85], ls="--", color=GREY, lw=.9)
    for name, mark, color in [("fused2", "o", GREY), ("fused8", "^", INK)]:
        a.scatter(timing.original, timing[name], color=color, marker=mark, s=18,
                  label=f"Fused, {name[-1]} per input")
    a.set(xlabel="Time for two original scores per input (s)", ylabel="Time with fused channels (s)",
          xlim=(0, .85), ylim=(0, .85), xticks=[0, .2, .4, .6, .8], yticks=[0, .2, .4, .6, .8])
    a.set_title("A    Paired times for eleven decisions")
    a.legend(loc="upper left")
    loss = np.array([(first > k).sum() for k in range(1, 9)])
    b.bar(np.arange(1, 9), loss, color=INK, width=.6)
    for k, count in enumerate(loss, 1):
        b.text(k, count+loss.max()*.025, str(count), ha="center", fontsize=8.7)
    b.set(xlabel="Number of candidates scored per input", ylabel="Missed maxima in 264 pools",
          xticks=range(1, 9), ylim=(0, loss.max()*1.15))
    b.set_title("B    The same ranking at eight depths")
    finish(fig, HERE / "figures/fused")


def merit_order():
    folder = "simulation-challenge2026-a-energy-transition"
    coarse = study(folder, "e16_slice.csv")
    boundaries = study(folder, "e16_thresholds.csv")
    data = pd.concat([coarse, boundaries], ignore_index=True)
    fig, (a, b) = paired()
    for key, label, colour, style in [("reference", "Unit priorities", GREY, "--"),
                                      ("repaired", "Gas priority 269 / 256", INK, "-")]:
        g = data[data.policy == key].sort_values("weight")
        a.plot(g.weight*100, g.gas_twh, label=label, color=colour, ls=style, lw=1.65)
    a.set_title("A    Gas dispatch in 2053")
    a.set(ylabel="Gas generation (TWh)", ylim=(-60, 1470), yticks=[0, 300, 600, 900, 1200])
    a.legend(loc="upper left")
    g = data[data.policy == "repaired"].sort_values("weight")
    b.plot(g.weight*100, g.saving_mt, color=INK, lw=1.55)
    b.scatter([12.5], [g[g.weight == .125].saving_mt.iloc[0]], color=INK, s=22)
    b.annotate("Nine-price grid", (12.5, 124.451), (14, 26), fontsize=8.3,
               arrowprops=dict(arrowstyle="-", color=GREY))
    b.annotate("Reference switches", (10.57119, 500), (0.7, 802), fontsize=8.2,
               arrowprops=dict(arrowstyle="->", color=GREY))
    b.annotate("Policy switches", (18.0224, 388), (12, 924), fontsize=8.2,
               arrowprops=dict(arrowstyle="->", color=GREY))
    b.set(ylabel="CO₂ reduction, 2025–2060 (Mt)", ylim=(-45, 1020))
    b.set_title("B    Savings relative to unit priorities")
    for ax in (a, b):
        ax.set(xlabel="Smooth share of the price rule (%)", xlim=(0, 25), xticks=range(0, 26, 5))
    finish(fig, HERE / "figures/merit_order")


def dispatch_cover():
    from collections import Counter

    all_rows = pd.read_csv(HERE/"results/dispatch_overrides.csv")
    rows = all_rows[all_rows.overrides == 1].reset_index(drop=True)
    table = study("qpool-quantum-ridepooling", "e6_quotas.csv")
    size = table.groupby(["run", "period"]).ngroups
    tally = Counter(key for s in rows.periods for key in s.split())
    coverage = sorted([*tally.values(), *([0]*(size-len(tally)))], reverse=True)
    fig, (a, b) = paired()
    a.scatter(np.arange(len(rows)), rows.possible_periods, s=14, color=INK)
    for q, x, y in [(470, 5, 18), (471, 19, 69), (1080, 31, 145)]:
        k = rows.index[rows.quota.eq(q)][0]
        a.annotate(f"q = {q}", (k, rows.possible_periods[k]), (x, y),
                   arrowprops=dict(arrowstyle="-", color=GREY), fontsize=8.5)
    a.set(xlabel="Quota (ordered, equal spacing)", ylabel="Eligible periods",
          xticks=[0, 7, 15, 22, 28, 35, 46],
          xticklabels=rows.quota.iloc[[0, 7, 15, 22, 28, 35, 46]], ylim=(0, 158))
    a.set_title("A    Where can the single override occur?")
    b.step(np.arange(1, size+1), coverage, where="post", color=INK, lw=1.6)
    b.axhline(len(rows), color=GREY, ls="--", lw=.9)
    b.text(431, 48, "All 47 quotas", ha="right", va="bottom", fontsize=8.5)
    b.annotate(f"Best period covers {coverage[0]}", (1, coverage[0]), (60, 39),
               arrowprops=dict(arrowstyle="-", color=GREY), fontsize=8.5)
    b.set(xlim=(0, size), ylim=(-1, 55), xticks=[1, 100, 200, 300, size],
          xlabel="Period rank by coverage", ylabel="Quotas covered")
    b.set_title("B    How much can one period cover?")
    finish(fig, HERE/"figures/dispatch_cover")


def price_tradeoff():
    from fractions import Fraction

    table = study("fintechathon2026-credit-score-stability", "e9_development.csv")
    data = table[table.model == "strong_S"]
    joint = data[data.fold == "joint"]
    record = pd.read_csv(HERE/"results/common_prices.csv")
    row = record[(record.model == "strong_S") & (record.exceptions == 30)].iloc[0]
    p = np.unique(np.r_[np.linspace(0, 6, 181), 38/9])
    bounds = np.min(joint.ungated_changes.to_numpy()[:, None]
                    + (joint.exceptions.to_numpy()[:, None]-30)*p, axis=0)
    fig, (a, b) = paired()
    a.plot(p, bounds, color=INK, lw=1.6)
    a.axhline(row.edits, color=GREY, ls="--", lw=.9)
    a.text(.2, row.edits+1, "Minimum feasible cost = 38", fontsize=8.5)
    for field, label, xy in [("dual_price", "38/9", (4.75, 31)), ("price", "5/3", (.45, 21))]:
        price = float(Fraction(row[field]))
        y = np.interp(price, p, bounds)
        a.plot(price, y, marker="o", ms=4, color=INK)
        a.annotate(f"p = {label}", (price, y), xy, fontsize=8.5,
                   arrowprops=dict(arrowstyle="-", color=GREY))
    a.set(ylabel="Lower bound on edits", ylim=(0, 44))
    a.set_title("A    Best lower bound at p = 38/9")
    for i in range(3):
        f = data[(data.fold == str(i)) & (data.exceptions == row[f"exceptions_{i}"])].iloc[0]
        if f.status == "unsupported":
            b.text(.3, 2-i+.07, "No supporting price", fontsize=8.5)
            continue
        start, stop = [float(Fraction(x)) for x in (f.price_from, f.price_to)]
        b.plot([start, stop], [2-i]*2, "-o", lw=2.5, ms=5, color=INK)
    b.axvspan(1, 5/3, color=".90", zorder=-1)
    b.axvline(38/9, color=GREY, ls="--", lw=1)
    b.text(38/9+.12, 1.03, "38/9", va="bottom", fontsize=8.5)
    b.set(yticks=[2, 1, 0], yticklabels=["Fold 0", "Fold 1", "Fold 2"], ylim=(-.55, 2.55))
    b.set_title("B    Prices supporting each local choice")
    for ax in (a, b):
        ax.set(xlabel="Price per exception (edits)", xlim=(-.08, 6), xticks=range(7))
    finish(fig, HERE/"figures/price_tradeoff")


if __name__ == "__main__":
    dispatch_cover()
    price_tradeoff()
    merit_order()
    fused()
    revisions()
    jump()
    quotas()
    stopping()
    exceptions()
    temperature()
    chip_area()
    demand()
    grid_original()
    beer_original()
    robot_sharing()
    compiler_budget()
    construction()
    power_schedule()
    dispatch()
    tournament()
    small_samples()
    policy_choice()
    guarded()
    storage()
