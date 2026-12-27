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


if __name__ == "__main__":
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
