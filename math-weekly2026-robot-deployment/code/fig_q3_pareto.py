# -*- coding: utf-8 -*-
"""图：Pareto 前沿与代表性方案。(a) 成本—有效替代人力平面上的全部认证解（颜色为基尼系数）；
(b) 四个目标与净现值的平行坐标（各轴向上为优）。"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

from common import RES
from figstyle import ACCENT, EMPH, INK, INK2, INK3, W_FULL, light, save

pf = pd.read_csv(os.path.join(RES, "q3_pareto_front.csv"), encoding="utf-8-sig")
ex = pd.read_csv(os.path.join(RES, "q3_exact_front_f1f2.csv")).sort_values("f2")
rep = pd.read_csv(os.path.join(RES, "q3_representative.csv"), encoding="utf-8-sig")
rep["tag"] = rep["方案"].str[0]

Wmm, Hmm = 160.0, 72.0
fig = plt.figure(figsize=(W_FULL, W_FULL * Hmm / Wmm))

# ---------- (a) 成本—有效替代人力平面 ----------
ax = fig.add_axes([12.5 / Wmm, 11.5 / Hmm, 68 / Wmm, 56 / Hmm])
cmap = LinearSegmentedColormap.from_list("g", ["#1c3f73", "#5d86b8", "#b9cbe0", "#ecd9b0", "#d9a441"])
norm = Normalize(pf["f3_基尼系数"].min(), pf["f3_基尼系数"].max())
light(ax, "both")
on = pf["在三目标精确前沿上"].values
sc = ax.scatter(pf["f2_全周期成本"], pf["f1_有效替代人力"], s=4.5, c=pf["f3_基尼系数"], cmap=cmap, norm=norm, lw=0, zorder=2, rasterized=True)
ax.plot(ex["f2"], ex["f1"], color=INK, lw=0.8, zorder=3)
off = {"A": (30, -0.55, "left"), "K": (-26, 1.1, "right"), "N": (-14, 1.75, "right"), "B": (-30, 1.3, "right")}
for _, r in rep.iterrows():
    hot = r["tag"] == "N"
    ax.scatter([r["全周期成本"]], [r["有效替代人力"]], s=70 if hot else 26, marker="*" if hot else "o", color=ACCENT if hot else "white",
               ec=ACCENT if hot else INK, lw=0 if hot else 1.0, zorder=5)
    dx, dy, ha = off[r["tag"]]
    ax.text(r["全周期成本"] + dx, r["有效替代人力"] + dy, f"{r['tag']}（{int(r['台数'])} 台）", fontsize=8, va="center", ha=ha,
            color=ACCENT if hot else INK, **(EMPH if hot else {}))
ax.set_xlim(3310, 4170); ax.set_ylim(188.2, 214.5)
ax.set_xlabel("全周期成本 / 万元"); ax.set_ylabel("有效替代人力 / 人")
ax.plot([3345, 3395], [212.6, 212.6], color=INK, lw=0.8)
ax.text(3405, 212.6, "成本—人力双目标精确前沿", fontsize=7.3, va="center", ha="left", color=INK2)
cax = fig.add_axes([52.5 / Wmm, 20.0 / Hmm, 25 / Wmm, 1.7 / Hmm])
cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[0.033, 0.038, 0.043])
cb.ax.tick_params(labelsize=7, length=2, width=0.4, pad=1.5); cb.outline.set_linewidth(0.4)
fig.text(65.0 / Wmm, 24.3 / Hmm, "基尼系数", fontsize=7.5, va="center", ha="center", color=INK2)
fig.text(1.0 / Wmm, 69.0 / Hmm, "(a)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)

# ---------- (b) 平行坐标 ----------
bx = fig.add_axes([96 / Wmm, 10.5 / Hmm, 58 / Wmm, 57.5 / Hmm])
AX = [("f2_全周期成本", "成本", "$f_2$", True, "{:.0f}"), ("f1_有效替代人力", "替代人力", "$f_1$", False, "{:.1f}"),
      ("f4_危险度加权覆盖", "高危覆盖", "$f_4$", False, "{:.3f}"), ("f3_基尼系数", "基尼系数", "$f_3$", True, "{:.3f}"),
      ("净现值", "净现值", "NPV", False, "{:.0f}")]
Z = np.zeros((len(pf), len(AX)))
for k, (c, _, _, rev, _) in enumerate(AX):
    v = pf[c].values
    Z[:, k] = (v.max() - v) / np.ptp(v) if rev else (v - v.min()) / np.ptp(v)
xs = np.arange(len(AX))
order = np.argsort(pf["台数"].values, kind="stable")
ucm = LinearSegmentedColormap.from_list("u", ["#c9d6e6", "#7fa3c7", "#2f6db5", "#1f3f6e"])
un = Normalize(pf["台数"].min(), pf["台数"].max())
segs = [np.column_stack([xs, Z[i]]) for i in order]
bx.add_collection(LineCollection(segs, colors=[ucm(un(pf["台数"].values[i])) for i in order], linewidths=0.25, alpha=0.22, zorder=2, rasterized=True))
for x in xs:
    bx.plot([x, x], [0, 1], color=INK, lw=0.7, zorder=3)
for k, (c, lab, sym, rev, fmt) in enumerate(AX):
    v = pf[c].values
    best, worst = (v.min(), v.max()) if rev else (v.max(), v.min())
    bx.text(k, 1.185, lab, fontsize=7.6, ha="center", va="center", color=INK)
    bx.text(k, 1.115, sym, fontsize=7.4, ha="center", va="center", color=INK2)
    bx.text(k, 1.045, fmt.format(best), fontsize=6.8, ha="center", va="center", color=INK2)
    bx.text(k, -0.04, fmt.format(worst), fontsize=6.8, ha="center", va="center", color=INK2)
COL = {"A": "#7a7a7a", "K": "#2f8a5f", "N": ACCENT, "B": "#7a57a8"}
for _, r in rep.iterrows():
    i = int(r["前沿编号"])
    hot = r["tag"] == "N"
    bx.plot(xs, Z[i], color=COL[r["tag"]], lw=1.8 if hot else 1.2, zorder=6 if hot else 5, marker="o", ms=2.8 if hot else 2.2, mew=0)
    bx.text(len(AX) - 1 + 0.16, Z[i, -1] + {"K": -0.045, "N": 0.0}.get(r["tag"], 0), r["tag"], fontsize=8, ha="left", va="center", color=COL[r["tag"]], fontweight="bold")
bx.set_xlim(-0.25, len(AX) - 0.62); bx.set_ylim(-0.08, 1.22); bx.axis("off")
bx.annotate("", xy=(-0.42, 0.98), xytext=(-0.42, 0.72), arrowprops=dict(arrowstyle="-|>", color=INK3, lw=0.7, mutation_scale=6), annotation_clip=False)
bx.text(-0.42, 0.60, "向\n上\n为\n优", fontsize=6.8, ha="center", va="center", color=INK3, linespacing=1.05)
cax2 = fig.add_axes([108 / Wmm, 4.2 / Hmm, 22 / Wmm, 1.5 / Hmm])
cb2 = fig.colorbar(plt.cm.ScalarMappable(norm=un, cmap=ucm), cax=cax2, orientation="horizontal", ticks=[33, 37, 41])
cb2.ax.tick_params(labelsize=6.8, length=2, width=0.4, pad=1.2); cb2.outline.set_linewidth(0.4)
fig.text(132.0 / Wmm, 5.0 / Hmm, "细线颜色：方案台数", fontsize=7.0, va="center", ha="left", color=INK2)
fig.text(86.0 / Wmm, 69.0 / Hmm, "(b)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)
save(fig, "fig_q3_pareto")
print(len(pf), int(on.sum()), rep[["tag", "前沿编号", "台数"]].values.tolist())
