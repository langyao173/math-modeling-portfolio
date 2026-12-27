"""Plot the supporting line and a minimum-distance pair of quota distributions."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from e8_quota_shift import grid, OUT, RATES
import figstyle as fs


def main():
    with np.load(OUT/"e8_curves.npz") as data:
        low, high = [data[f"boosting_{r}"][:, 0, 2].mean(0) for r in RATES]
    ticks, den, a, b = grid(low, high)
    x = ticks/den
    diff = b-a
    fit = linprog(diff, A_eq=[np.ones(len(x)), x], b_eq=[1, .5])
    assert fit.success
    line = fit.eqlin.marginals
    active = fit.x > 1e-8
    witness = pd.read_csv(OUT/"e8_witness.csv").query(
        "learner=='boosting' and fixed=='protected' and estimate=='dr' and "
        "repeat=='mean' and metric=='w1'").sort_values("tick30")
    fs.apply(10.5)
    fig, (upper, lower) = fs.plt.subplots(2, 1, figsize=(6.5, 5.15),
                                         gridspec_kw={"height_ratios": [1.35, 1], "hspace": .65})
    upper.set_title("A    Does waiting help more at 50% reach than at 30%?", loc="left", weight="bold")
    upper.plot(100*x, diff, color=".26", lw=.7)
    upper.plot(100*x, line[0]+x*line[1], color="black", ls="--", lw=1.1)
    upper.scatter(100*x[active], diff[active], s=25, color="black", zorder=4)
    upper.axhline(0, color=".55", lw=.6)
    upper.set(ylim=(-.3, 5), ylabel="Difference in visits\nper 1,000 eligible", xlabel="Share of message A (%)")
    upper.annotate("Lower bound at a 50% mean mix", xy=(50, fit.fun), xytext=(44, 3.42),
                   arrowprops={"arrowstyle": "->", "lw": .7}, ha="left")
    lower.set_title("B    Smallest average change that erases the difference", loc="left", weight="bold")
    for row in witness.itertuples():
        start, stop = 100*row.tick30/den, 100*row.tick50/den
        lower.plot([start, stop], [1, 0], lw=1.2, color=".25", marker="o", ms=4)
        lower.text(start, 1.20, f"{row.probability:.1%}", ha="center", va="center",
                   bbox={"edgecolor": "none", "facecolor": "white", "pad": .9})
    lower.set(yticks=[0, 1], yticklabels=["50% reach", "30% reach"], ylim=(-.18, 1.40),
              xlabel="Share of message A (%)")
    for ax in [upper, lower]:
        ax.set(xticks=np.arange(0, 101, 10), xlim=(0, 100))
    fs.save(fig, OUT.parents[1]/"figures/extension/quota_shift")


if __name__ == "__main__":
    main()
