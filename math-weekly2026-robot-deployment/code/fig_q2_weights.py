# -*- coding: utf-8 -*-
"""图：准则层权重的主客观组合与 17 项指标权重的展开。"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle

from common import RES
from figstyle import EMPH, INK, INK2, INK3, W_FULL, save

wc = pd.read_csv(os.path.join(RES, "q2_weights_criteria.csv"), encoding="utf-8-sig", index_col=0)
wi = pd.read_csv(os.path.join(RES, "q2_weights.csv"), encoding="utf-8-sig", index_col=0)
crit = list(wc.sort_values("组合", ascending=False).index)
CC = dict(zip(crit, ["#1f3a57", "#3d6187", "#6f93b5", "#a3bdd4", "#d2dfeb"]))
TXT = dict(zip(crit, ["white", "white", "white", INK, INK]))

Wmm, Hmm = 160.0, 72.0
fig = plt.figure(figsize=(W_FULL, W_FULL * Hmm / Wmm))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wmm); ax.set_ylim(0, Hmm); ax.axis("off")
y_top, Hc, bw = 62.0, 58.0, 6.0
xcol = {"AHP": 17.0, "CRITIC": 43.0, "组合": 69.0}
seg = {}
for name, x in xcol.items():
    y = y_top
    for c in crit:
        h = wc.loc[c, name] * Hc
        ax.add_patch(Rectangle((x, y - h), bw, h, fc=CC[c], ec="white", lw=0.8, zorder=3))
        ax.text(x + bw / 2, y - h / 2, f"{wc.loc[c, name]:.3f}"[1:], fontsize=7.5, va="center", ha="center", color=TXT[c], zorder=4)
        seg[(name, c)] = (y, y - h)
        y -= h
for c in crit:
    ya, yb = seg[("AHP", c)]
    ax.text(xcol["AHP"] - 1.5, (ya + yb) / 2, c, fontsize=8.5, va="center", ha="right", color=INK)


def ribbon(xa, sa, xb, sb, color, alpha):
    t = np.linspace(0, 1, 40); s = 3 * t ** 2 - 2 * t ** 3
    xs = xa + (xb - xa) * t
    up = sa[0] + (sb[0] - sa[0]) * s; lo = sa[1] + (sb[1] - sa[1]) * s
    ax.add_patch(Polygon(np.r_[np.c_[xs, up], np.c_[xs[::-1], lo[::-1]]], closed=True, fc=color, ec="none", alpha=alpha, zorder=1))


for a, b in [("AHP", "CRITIC"), ("CRITIC", "组合")]:
    for c in crit:
        ribbon(xcol[a] + bw, seg[(a, c)], xcol[b], seg[(b, c)], CC[c], 0.33)
for name, sub in [("AHP", "层次分析（主观）"), ("CRITIC", "CRITIC（客观）"), ("组合", "最小相对熵组合")]:
    ax.text(xcol[name] + bw / 2, y_top + 5.6, sub, fontsize=8, va="center", ha="center", color=INK, **EMPH)

# 指标层展开
pitch, gap = 3.18, 1.0
x_name, x_bar, L = 112.5, 114.5, 34.0
wmax = wi["组合权重"].max()
y = y_top
ax.text(x_bar, y_top + 5.6, "17 项指标的组合权重", fontsize=8, va="center", ha="left", color=INK, **EMPH)
for c in crit:
    d = wi[wi["准则"] == c].sort_values("组合权重", ascending=False)
    yb0 = y
    for nm, r in d.iterrows():
        yc = y - pitch / 2
        ax.text(x_name, yc, nm, fontsize=7.8, va="center", ha="right", color=INK)
        ax.add_patch(Rectangle((x_bar, yc - 1.05), r["组合权重"] / wmax * L, 2.1, fc=CC[c], ec="none"))
        ax.text(x_bar + r["组合权重"] / wmax * L + 1.0, yc, f"{r['组合权重']:.3f}", fontsize=7.5, va="center", ha="left", color=INK2)
        y -= pitch
    ribbon(xcol["组合"] + bw, seg[("组合", c)], 91.0, (yb0 - 0.15, y + 0.15), CC[c], 0.20)
    ax.plot([91.6, 91.6], [yb0 - 0.3, y + 0.3], color=CC[c], lw=1.6, solid_capstyle="butt")
    y -= gap
ax.text(xcol["AHP"] - 1.5, 1.2, "一致性比率 CR = 0.007", fontsize=7.5, va="center", ha="left", color=INK3)
save(fig, "fig_q2_weights")
