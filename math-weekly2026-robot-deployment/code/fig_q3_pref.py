# -*- coding: utf-8 -*-
"""图：偏好相图。成本、效益、均衡三类权重在单纯形上取遍时，加权切比雪夫折中解的
(a) 采购台数；(b) 相对方案 N 的净现值损失。"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Polygon

from common import RES
from figstyle import ACCENT, EMPH, INK, INK2, W_FULL, save

g = pd.read_csv(os.path.join(RES, "q3_preference_map.csv"), encoding="utf-8-sig")
pr = pd.read_csv(os.path.join(RES, "q3_preference.csv"), encoding="utf-8-sig")
js = json.load(open(os.path.join(RES, "q3_preference.json"), encoding="utf-8"))
npv_n = json.load(open(os.path.join(RES, "q3_summary.json"), encoding="utf-8"))["推荐方案"]["净现值"]
STEP = js["网格步长"]
H3 = np.sqrt(3) / 2


def xy(a, b, c):
    """权重 (成本 a, 效益 b, 均衡 c) -> 平面坐标：成本在左下，效益在右下，均衡在顶点。"""
    return b + c / 2, c * H3


def hexagon(a, b, c, s=STEP):
    """以权重点为中心的小六边形，恰好铺满单纯形网格。"""
    x, y = xy(a, b, c)
    r = s / np.sqrt(3)
    ang = np.deg2rad(np.arange(0, 360, 60) + 30)
    return np.c_[x + r * np.cos(ang), y + r * np.sin(ang)]


Wmm, Hmm = 160.0, 70.0
fig = plt.figure(figsize=(W_FULL, W_FULL * Hmm / Wmm))
ucols = ["#f3e3c3", "#e8d3a2", "#c9dbe9", "#9dbcda", "#5a8fcb", "#2f6db5", "#27528c", "#1f3f6e", "#162b4d"]
umin, umax = int(g["台数"].min()), int(g["台数"].max())
ucm = ListedColormap(ucols[:umax - umin + 1])
lcm = LinearSegmentedColormap.from_list("l", ["#ffffff", "#f6e3d4", "#e6b58f", "#c9642c", "#7d2f12"])
loss = g["净现值损失"].values / npv_n * 100
LV = [0, 0.5, 1, 2, 4, 7, 11]
ln = BoundaryNorm(LV, lcm.N)
MARK = {"三者并重": "s", "成本优先": "v", "效益优先": "^", "均衡优先": "D"}
wn = js["方案N隐含权重"]

for k, (x0, title) in enumerate([(4.0, "折中解的采购台数"), (84.0, "相对方案 N 的净现值损失")]):
    ax = fig.add_axes([x0 / Wmm, 6.0 / Hmm, 60 / Wmm, 60 * H3 * 1.12 / Hmm]); ax.set_xlim(-0.11, 1.11); ax.set_ylim(-0.115, H3 + 0.075)
    ax.set_aspect("equal"); ax.axis("off")
    for (a, b, c), u, l in zip(g[["w_成本", "w_效益", "w_均衡"]].values, g["台数"].values, loss):
        ax.add_patch(Polygon(hexagon(a, b, c), closed=True, fc=ucm(u - umin) if k == 0 else lcm(ln(l)), ec="none", zorder=2))
    ax.add_patch(Polygon([xy(1, 0, 0), xy(0, 1, 0), xy(0, 0, 1)], closed=True, fc="none", ec=INK, lw=0.8, zorder=4))
    for (px, py), lab, ha, va in [(xy(1, 0, 0), "成本", "right", "top"), (xy(0, 1, 0), "效益", "left", "top"), (xy(0, 0, 1), "均衡", "center", "bottom")]:
        ax.text(px + {"right": -0.012, "left": 0.012, "center": 0}[ha], py + (0.02 if va == "bottom" else -0.02), lab, fontsize=8.5, ha=ha, va=va, color=INK, **EMPH)
    for t in (0.25, 0.5, 0.75):                              # 三组等权重参考线
        for p, q in [((t, 1 - t, 0), (t, 0, 1 - t)), ((1 - t, t, 0), (0, t, 1 - t)), ((1 - t, 0, t), (0, 1 - t, t))]:
            ax.plot(*zip(xy(*p), xy(*q)), color="white", lw=0.5, alpha=0.75, zorder=3)
    for _, r in pr.iterrows():
        ax.scatter(*xy(r["w_成本"], r["w_效益"], r["w_均衡"]), marker=MARK[r["偏好情景"]], s=24, fc="white", ec=INK, lw=0.9, zorder=6)
    ax.scatter(*xy(wn["成本"], wn["效益"], wn["均衡"]), marker="*", s=95, color=ACCENT, ec="white", lw=0.5, zorder=7)
    ax.text(0.5, H3 + 0.135, title, fontsize=8.5, ha="center", va="center", color=INK, **EMPH)
    fig.text((x0 - 3.0 + (1.0 if k else 0)) / Wmm, 67.0 / Hmm, "(a)" if k == 0 else "(b)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)
    lx = (x0 + 62.5) / Wmm
    if k == 0:
        for i, u in enumerate(range(umax, umin - 1, -1)):
            fig.patches.append(plt.Rectangle((lx, (58.2 - 3.75 * i) / Hmm), 3.2 / Wmm, 3.05 / Hmm, fc=ucm(u - umin), ec="none", transform=fig.transFigure))
            fig.text(lx + 4.4 / Wmm, (59.7 - 3.75 * i) / Hmm, f"{u} 台", fontsize=7.2, va="center", ha="left", color=INK2)
    else:
        for i in range(len(LV) - 1):
            j = len(LV) - 2 - i
            fig.patches.append(plt.Rectangle((lx, (58.2 - 3.75 * i) / Hmm), 3.2 / Wmm, 3.05 / Hmm, fc=lcm(ln((LV[j] + LV[j + 1]) / 2)), ec="#d0d0d0" if j == 0 else "none", lw=0.4,
                                             transform=fig.transFigure))
            fig.text(lx + 4.4 / Wmm, (59.7 - 3.75 * i) / Hmm, f"{LV[j]:g}—{LV[j + 1]:g}%", fontsize=7.2, va="center", ha="left", color=INK2)
# 权重点的图例
la = fig.add_axes([66.0 / Wmm, 1.5 / Hmm, 17 / Wmm, 21.5 / Hmm]); la.axis("off"); la.set_xlim(0, 1); la.set_ylim(0, 1)
for i, (nm, mk) in enumerate(list(MARK.items()) + [("方案 N", "*")]):
    star = mk == "*"
    la.scatter([0.08], [0.9 - 0.2 * i], marker=mk, s=70 if star else 22, fc=ACCENT if star else "white", ec="white" if star else INK, lw=0.5 if star else 0.9)
    la.text(0.22, 0.9 - 0.2 * i, nm, fontsize=7.0, va="center", ha="left", color=ACCENT if star else INK2)
save(fig, "fig_q3_pref")
print(g["台数"].value_counts().sort_index().to_dict(), round(loss.max(), 2))
