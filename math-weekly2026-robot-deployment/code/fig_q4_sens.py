# -*- coding: utf-8 -*-
"""图：方案的稳定域与全局灵敏度。(a) 单价系数、任务量系数逐点扫描得到的方案稳定域；
(b) 六个参数对推荐方案净现值的 Sobol 指数；(c) 256 个联合随机情景下沿用方案 N 的后悔值。"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from common import RES
from figstyle import ACCENT, INK, INK2, TYPE_COLOR, W_FULL, light, save

sc = pd.read_csv(os.path.join(RES, "q4_scan.csv"), encoding="utf-8-sig")
sb = pd.read_csv(os.path.join(RES, "q4_sobol.csv"), encoding="utf-8-sig")
mc = pd.read_csv(os.path.join(RES, "q4_mc_regret.csv"), encoding="utf-8-sig")
BLUE = TYPE_COLOR["轮式双臂"]
COLS = {0: BLUE, 1: "#f1dcc9", 2: "#e6b58f", 3: "#d98a5b"}
DEEP = "#b9552f"

Wmm, Hmm = 160.0, 80.0
fig = plt.figure(figsize=(W_FULL, W_FULL * Hmm / Wmm))

# ---------- (a) 稳定域色带 ----------
ax = fig.add_axes([21 / Wmm, 56.5 / Hmm, 60 / Wmm, 16.5 / Hmm]); ax.set_xlim(0.595, 1.505); ax.set_ylim(0, 2.9)
for k, (f, lab) in enumerate([("price", "单价系数"), ("demand", "任务量系数")]):
    d = sc[sc["因素"] == f]
    y0 = 1.62 - 1.3 * k
    for v, n in zip(d["取值"], d["变化站点数"]):
        ax.add_patch(Rectangle((v - 0.005, y0), 0.0102, 0.82, fc=COLS.get(int(n), DEEP), ec="none"))
    ok = d[d["变化站点数"] == 0]["取值"]
    ax.text(0.585, y0 + 0.41, lab, fontsize=8, va="center", ha="right", color=INK, clip_on=False)
    ax.text((ok.min() + ok.max()) / 2, y0 + 1.03, f"{ok.min():.2f}—{ok.max():.2f}", fontsize=7.5, va="center", ha="center", color=BLUE)
ax.set_yticks([]); ax.set_xticks([0.6, 0.8, 1.0, 1.2, 1.4]); ax.spines["left"].set_visible(False)
ax.tick_params(axis="x", labelsize=7.5, pad=1.5)
xl = 21.0
for n, lab, w_ in [(0, "方案不变", 14.5), (1, "调整 1 站", 15.0), (2, "2 站", 9.3), (3, "3 站", 9.3), (9, "≥ 4 站", 0)]:
    fig.patches.append(Rectangle((xl / Wmm, 47.4 / Hmm), 2.4 / Wmm, 2.0 / Hmm, fc=COLS.get(n, DEEP), ec="none", transform=fig.transFigure))
    fig.text((xl + 3.1) / Wmm, 48.4 / Hmm, lab, fontsize=7, va="center", ha="left", color=INK2)
    xl += w_
fig.text(1.2 / Wmm, 76.8 / Hmm, "(a)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)

# ---------- (b) Sobol 指数 ----------
bx = fig.add_axes([36.5 / Wmm, 9.5 / Hmm, 44.5 / Wmm, 30.5 / Hmm])
sb = sb.sort_values("全效应指数").reset_index(drop=True)
light(bx, "x")
ys = np.arange(len(sb))
NAME = {"2029年后人力成本年增速": "2029 年后人力\n成本年增速"}
bx.barh(ys + 0.19, sb["全效应指数"], height=0.36, color="#c7cdd6", lw=0, zorder=2, label="全效应指数")
bx.barh(ys - 0.19, sb["一阶指数"], height=0.36, color="#44546a", lw=0, zorder=2, label="一阶指数")
bx.errorbar(sb["全效应指数"], ys + 0.19, xerr=[sb["全效应指数"] - sb["全效应_2.5%"], sb["全效应_97.5%"] - sb["全效应指数"]], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.3, zorder=3)
bx.errorbar(sb["一阶指数"], ys - 0.19, xerr=[sb["一阶指数"] - sb["一阶_2.5%"], sb["一阶_97.5%"] - sb["一阶指数"]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.3, zorder=3)
for y, r in zip(ys, sb.itertuples()):
    bx.text(max(r.全效应指数, r._9) + 0.02, y, f"{r.全效应指数:.3f}", fontsize=7.3, va="center", ha="left", color=INK2)
bx.set_yticks(ys); bx.set_yticklabels([NAME.get(n, n) for n in sb["参数"]], fontsize=7.8, linespacing=1.05)
bx.tick_params(axis="y", length=0)
bx.set_xlim(0, 0.83); bx.set_ylim(-0.6, len(sb) - 0.4)
bx.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); bx.tick_params(axis="x", labelsize=7.5)
bx.set_xlabel("对净现值方差的贡献份额")
bx.legend(loc="lower right", fontsize=7.2, handlelength=1.0, handletextpad=0.5, borderaxespad=0.2, labelspacing=0.3)
fig.text(1.2 / Wmm, 43.0 / Hmm, "(b)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)

# ---------- (c) 联合情景的后悔值 ----------
cx = fig.add_axes([100 / Wmm, 9.5 / Hmm, 57.5 / Wmm, 64.5 / Hmm])
light(cx, "both")
grp = mc["变化站点数"].clip(upper=4)
for n, lab in [(0, "方案不变"), (1, "调整 1 站"), (2, "2 站"), (3, "3 站"), (4, "4 站及以上")]:
    d = mc[grp == n]
    cx.scatter(d["有效需求比"], d["后悔值"], s=13, color=COLS.get(n, DEEP), ec=INK2 if n == 0 else "white", lw=0.35, zorder=3 + (n == 0))
q50, q95, mx = mc["后悔值"].median(), mc["后悔值"].quantile(0.95), mc["后悔值"].max()
for v, lab in [(q50, f"中位数 {q50:.0f}"), (q95, f"95% 分位 {q95:.0f}")]:
    cx.axhline(v, color=INK2, lw=0.6, ls=(0, (4, 2.5)), zorder=2)
    cx.text(1.335, v + 2.6, lab, fontsize=7.3, va="bottom", ha="right", color=INK2)
im = mc["后悔值"].idxmax()
cx.annotate(f"最大 {mx:.0f} 万元\n（净现值的 {mc['后悔值占比'].max() * 100:.1f}%）", (mc.at[im, "有效需求比"], mx), (mc.at[im, "有效需求比"] - 0.035, mx - 4),
            fontsize=7.3, color=ACCENT, ha="right", va="top", arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.6, shrinkA=0, shrinkB=2), linespacing=1.15)
cx.set_xlim(0.73, 1.34); cx.set_ylim(-4, 140)
cx.set_xlabel("有效需求比"); cx.set_ylabel("沿用方案 N 的后悔值 / 万元")
cx.set_xticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
fig.text(86.5 / Wmm, 76.8 / Hmm, "(c)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)
save(fig, "fig_q4_sens")
print(sb.round(4).to_string()); print(mc["变化站点数"].value_counts().sort_index().to_dict(), round(q50, 1), round(q95, 1), round(mx, 1))
