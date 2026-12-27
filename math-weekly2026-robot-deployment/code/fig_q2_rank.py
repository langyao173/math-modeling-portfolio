# -*- coding: utf-8 -*-
"""图：综合评价排名的联排图。准则得分、综合得分与权重扰动下的名次分布同列展示。"""
import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from common import RES
from figstyle import ACCENT, EMPH, INK, INK2, INK3, TYPE_COLOR, W_FULL, save

rk = pd.read_csv(os.path.join(RES, "q2_ranking.csv"), encoding="utf-8-sig").sort_values("排名").reset_index(drop=True)
rd = pd.read_csv(os.path.join(RES, "q2_rank_distribution.csv"), encoding="utf-8-sig", index_col=0)
wc = pd.read_csv(os.path.join(RES, "q2_weights_criteria.csv"), encoding="utf-8-sig", index_col=0)
crit = list(wc.sort_values("组合", ascending=False).index)
CC = dict(zip(crit, ["#1f3a57", "#3d6187", "#6f93b5", "#a3bdd4", "#c3d3e3"]))
SHORT = {"适配性": "适配", "安全合规": "合规", "经济": "经济", "性能": "性能", "成熟度": "成熟"}

NROW, NRK = 20, 22
Wmm, Hmm = 160.0, 86.0
fig = plt.figure(figsize=(W_FULL, W_FULL * Hmm / Wmm))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wmm); ax.set_ylim(0, Hmm); ax.axis("off")
pitch, ytop = 3.42, 74.6
X_RANK, X_DOT, X_NAME = 4.0, 7.6, 9.6
X_CR, CW = 25.0, 8.0                         # 准则得分列
X_SC, L_SC = 71.0, 26.0                      # 综合得分条
X_HT, HW = 106.0, 1.72                       # 名次分布热条
X_P = X_HT + NRK * HW + 1.6
s_lo, s_hi = 0.44, 0.67
cmap = LinearSegmentedColormap.from_list("p", ["#ffffff", "#c9d6e6", "#5d86b8", "#1c3f73"])


def yrow(k):
    return ytop - pitch * k - (1.9 if k >= 15 else 0.0)


# 表头
ax.text(X_RANK, ytop + 4.6, "名次", fontsize=7.5, va="center", ha="center", color=INK2)
ax.text(X_NAME, ytop + 4.6, "型号", fontsize=7.5, va="center", ha="left", color=INK2)
for k, c in enumerate(crit):
    ax.text(X_CR + CW * k + (CW - 1.4) / 2, ytop + 4.6, SHORT[c], fontsize=7.5, va="center", ha="center", color=INK2)
ax.text(X_CR + CW * 2.5 - 0.7, ytop + 8.6, "准则得分（0—1）", fontsize=8, va="center", ha="center", color=INK, **EMPH)
ax.text(X_SC + L_SC / 2, ytop + 8.6, "综合得分", fontsize=8, va="center", ha="center", color=INK, **EMPH)
ax.text(X_HT + NRK * HW / 2, ytop + 8.6, "权重扰动下的名次分布", fontsize=8, va="center", ha="center", color=INK, **EMPH)
ax.text(X_P + 4.6, ytop + 8.6, "入围概率", fontsize=8, va="center", ha="center", color=INK, **EMPH)
for r in (1, 5, 10, 15, 20):
    ax.text(X_HT + (r - 0.5) * HW, ytop + 4.6, f"{r}", fontsize=7, va="center", ha="center", color=INK2)
ax.plot([0, Wmm], [ytop + 2.5, ytop + 2.5], color=INK, lw=0.8)

for k in range(NROW):
    r = rk.iloc[k]; y = yrow(k); dim = k >= 15
    tc = INK3 if dim else INK
    ax.text(X_RANK, y, f"{int(r['排名'])}", fontsize=8, va="center", ha="center", color=tc)
    ax.scatter([X_DOT], [y], s=13, color=TYPE_COLOR[r["机型"]], lw=0, alpha=0.45 if dim else 1.0)
    ax.text(X_NAME, y, r["型号"], fontsize=8, va="center", ha="left", color=tc)
    for j, c in enumerate(crit):
        x0 = X_CR + CW * j
        ax.add_patch(Rectangle((x0, y - 1.15), CW - 1.4, 2.3, fc="#f1f1f1", ec="none"))
        ax.add_patch(Rectangle((x0, y - 1.15), (CW - 1.4) * r[c], 2.3, fc=CC[c], ec="none", alpha=0.45 if dim else 1.0))
    L = (r["综合得分"] - s_lo) / (s_hi - s_lo) * L_SC
    ax.add_patch(Rectangle((X_SC, y - 1.15), L, 2.3, fc="#bfbfbf" if dim else "#4a4a4a", ec="none"))
    ax.text(X_SC + L + 1.0, y, f"{r['综合得分']:.3f}", fontsize=7.5, va="center", ha="left", color=tc)
    pr = rd.loc[r["产品"]].values[:NRK]
    for q in range(NRK):
        if pr[q] > 0.004:
            ax.add_patch(Rectangle((X_HT + q * HW, y - 1.3), HW, 2.6, fc=cmap(pr[q] ** 0.6), ec="none"))
    p15 = r["P前15_0.2"]
    ax.text(X_P + 8.2, y, f"{p15:.3f}", fontsize=7.5, va="center", ha="right", color=tc if p15 >= 0.8 else ACCENT)
# 截止线与网格
yc = (yrow(14) + yrow(15)) / 2
ax.plot([0, Wmm], [yc, yc], color=ACCENT, lw=0.8, ls=(0, (4, 2)))
ax.text(X_SC + L_SC + 7.0, yc + 0.55, "前 15 名", fontsize=7.5, va="bottom", ha="right", color=ACCENT)
ax.plot([X_HT + 15 * HW, X_HT + 15 * HW], [yrow(NROW - 1) - 1.6, ytop + 2.0], color=ACCENT, lw=0.6, ls=(0, (4, 2)))
ax.add_patch(Rectangle((X_HT, yrow(NROW - 1) - 1.5), NRK * HW, ytop + 1.5 - yrow(NROW - 1) + 1.5, fc="none", ec="#cfcfcf", lw=0.5))
ax.plot([0, Wmm], [yrow(NROW - 1) - 2.4, yrow(NROW - 1) - 2.4], color=INK, lw=0.8)
# 图例
xl = 0.5
for t in ["轮式双臂", "履带特种", "四足", "轮式单臂", "双足人形"]:
    ax.scatter([xl + 1.0], [1.9], s=13, color=TYPE_COLOR[t], lw=0)
    ax.text(xl + 2.8, 1.9, t, fontsize=7.5, va="center", ha="left", color=INK2)
    xl += 4.6 + 2.72 * len(t)
for q, v in enumerate([0.05, 0.2, 0.5, 0.9]):
    ax.add_patch(Rectangle((X_HT + 2 + q * 9.2, 0.75), 2.6, 2.3, fc=cmap(v ** 0.6), ec="#cfcfcf", lw=0.3))
    ax.text(X_HT + 5.2 + q * 9.2, 1.9, f"{v:g}", fontsize=7, va="center", ha="left", color=INK2)
ax.text(X_HT + 1.2, 1.9, "概率", fontsize=7.5, va="center", ha="right", color=INK2)
save(fig, "fig_q2_rank")
