# -*- coding: utf-8 -*-
"""图：购置时点的权衡。(a) 准入产品的补贴后净价路径；(b) 各站推迟一年的得失。"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RES
from figstyle import ACCENT, EMPH, HAZ_COLOR, INK, INK2, TYPE_COLOR, W_FULL, light, panel, save

npx = pd.read_csv(os.path.join(RES, "q4_net_price_by_year.csv"), encoding="utf-8-sig")
wv = pd.read_csv(os.path.join(RES, "q4_wait_value.csv"), encoding="utf-8-sig")

fig = plt.figure(figsize=(W_FULL, 2.7))
ax = fig.add_axes([0.075, 0.16, 0.33, 0.755])
bx = fig.add_axes([0.545, 0.16, 0.44, 0.755])

# ---------- (a) 净价指数 ----------
light(ax, "y")
yrs = [2027, 2028, 2029]
for _, r in npx.iterrows():
    v = np.array([r[f"{y}净购置"] for y in yrs]) / r["2027净购置"] * 100
    ax.plot(yrs, v, color=TYPE_COLOR[r["机型"]], lw=1.0, alpha=0.8, marker="o", ms=2.6, mew=0, zorder=3)
rng = {t: [(d[f"{y}净购置"] / d["2027净购置"] * 100) for y in yrs] for t, d in npx.groupby("机型")}
wa, ld = rng["轮式双臂"], rng["履带特种"]
ax.text(2028.04, wa[1].min() - 1.3, f"{wa[1].min():.0f}—{wa[1].max():.0f}", fontsize=8, va="top", ha="left", color=TYPE_COLOR["轮式双臂"])
ax.text(2029.06, wa[2].mean(), f"{wa[2].min():.0f}—{wa[2].max():.0f}", fontsize=8, va="center", ha="left", color=TYPE_COLOR["轮式双臂"])
ax.text(2028, ld[1].min() - 1.6, f"{ld[1].min():.0f}—{ld[1].max():.0f}", fontsize=8, va="top", ha="center", color=TYPE_COLOR["履带特种"])
ax.text(2029.06, ld[2].mean(), f"{ld[2].min():.0f}—{ld[2].max():.0f}", fontsize=8, va="center", ha="left", color=TYPE_COLOR["履带特种"])
ax.text(2027.7, 99.6, "轮式双臂", fontsize=8, va="center", ha="left", color=TYPE_COLOR["轮式双臂"], **EMPH)
ax.text(2027.0, 81.0, "履带特种", fontsize=8, va="center", ha="left", color=TYPE_COLOR["履带特种"], **EMPH)
ax.set_xlim(2026.85, 2029.62); ax.set_ylim(76, 106)
ax.set_xticks(yrs); ax.set_yticks([80, 90, 100])
ax.set_xlabel("购置年份"); ax.set_ylabel("补贴后净价（2027 年 = 100）")
panel(ax, "(a)", x=-0.19, y=1.0)

# ---------- (b) 推迟一年的得失 ----------
light(bx, "both")
lim = (14, 120)
bx.fill_between([lim[0], lim[1]], [lim[0], lim[1]], lim[0], color="#f3ede4", lw=0, zorder=0)
bx.plot(lim, lim, color=INK, lw=0.8, zorder=2)
hz = wv["危险等级"].map(HAZ_COLOR)
late = wv["损失节省比"] < 1
bx.scatter(wv["推迟一年省下支出"][~late], wv["推迟一年损失节约"][~late], s=22, c=hz[~late], ec=INK, lw=0.5, zorder=3)
bx.scatter(wv["推迟一年省下支出"][late], wv["推迟一年损失节约"][late], s=30, c=hz[late], ec=ACCENT, lw=1.2, zorder=4)
off = {"S034": (1.07, 0.80, "left"), "S035": (1.09, 0.93, "left"), "S036": (1.09, 1.0, "left")}
for _, r in wv[late].iterrows():
    fx, fy, ha = off[r["站点"]]
    bx.text(r["推迟一年省下支出"] * fx, r["推迟一年损失节约"] * fy, r["站点"], fontsize=8, va="center", ha=ha, color=ACCENT)
bx.set_xscale("log"); bx.set_yscale("log"); bx.set_xlim(*lim); bx.set_ylim(lim[0], 205)
tk = [15, 20, 30, 50, 80, 110]
bx.set_xticks(tk); bx.set_xticklabels([str(t) for t in tk]); bx.set_yticks(tk); bx.set_yticklabels([str(t) for t in tk]); bx.minorticks_off()
bx.set_xlabel("推迟一年省下的支出 / 万元"); bx.set_ylabel("推迟一年损失的人工节约 / 万元")
bx.text(62, 70, "得失相等", fontsize=7.5, va="bottom", ha="center", color=INK2, rotation=38.5, rotation_mode="anchor")
bx.text(112, 17.0, "等待更划算", fontsize=8, va="center", ha="right", color="#8a6d3b", **EMPH)
bx.text(15.2, 172, "立即购置更划算", fontsize=8, va="center", ha="left", color=INK, **EMPH)
tot_s, tot_l = wv["推迟一年省下支出"].sum(), wv["推迟一年损失节约"].sum()
bx.text(15.2, 139, f"34 站合计：省 {tot_s:.0f} 万元，失 {tot_l:.0f} 万元", fontsize=7.5, va="center", ha="left", color=INK2)
bx.text(0.485, 1.045, "危险等级", fontsize=7.2, va="center", ha="right", color=INK2, transform=bx.transAxes)      # 图例放在坐标区之外
for k, h in enumerate(["R1", "R2", "R3", "R4", "R5"]):
    bx.scatter([0.515 + 0.098 * k], [1.045], s=20, c=HAZ_COLOR[h], ec=INK, lw=0.5, transform=bx.transAxes, clip_on=False)
    bx.text(0.515 + 0.098 * k + 0.022, 1.045, h, fontsize=6.8, va="center", ha="left", color=INK2, transform=bx.transAxes)
panel(bx, "(b)", x=-0.15, y=1.0)
save(fig, "fig_q4_wait")
print({t: [(round(a.min(), 1), round(a.max(), 1)) for a in v] for t, v in rng.items()}, round(tot_s, 1), round(tot_l, 1))
