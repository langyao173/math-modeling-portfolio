# -*- coding: utf-8 -*-
"""图：36 个站点的需求—供给图谱。横轴为单任务人工成本，纵轴为日均任务量，气泡面积为可替代人力，
颜色为危险等级；准入机型不超过 3 款的站点加粗描边，没有准入机型的站点用红叉标出。"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RES, SCENES
from figstyle import ACCENT, EMPH, HAZ_COLOR, INK, INK2, INK3, SCENE_SHORT, W_FULL, light, save
from model_base import S

st = pd.read_csv(os.path.join(RES, "q1_station_supply.csv"), encoding="utf-8-sig").set_index("站点")
d = S.join(st[["准入"]])
d["单任务成本"] = d["人工成本"] * 1e4 / (d["任务量"] * 365)

fig = plt.figure(figsize=(W_FULL, 2.95))
ax = fig.add_axes([0.075, 0.155, 0.60, 0.815])
light(ax, "both")
lx, ly = np.log10(d["单任务成本"].values), np.log10(d["任务量"].values)

# 场景名称：标在各场景站点群的旁边，用细线指向群的重心
LAB = {"科普教育": (4.5, 62), "酒店商超服务": (21, 250), "养老陪护": (46, 118), "医疗辅助": (118, 78),
       "政务接待": (19.5, 30), "工业巡检": (165, 37), "应急救援": (170, 13.2)}
for g in SCENES:
    m = (d["场景"] == g).values
    cx, cy = 10 ** lx[m].mean(), 10 ** ly[m].mean()
    tx, ty = LAB[g]
    ax.plot([tx, cx], [ty, cy], color=INK3, lw=0.5, zorder=2)
    ax.text(tx, ty, SCENE_SHORT[g], fontsize=8.5, color=INK, ha="center", va="center", zorder=5,
            bbox=dict(fc="white", ec="none", pad=1.2), **EMPH)

# 站点气泡
for s, r in d.iterrows():
    thin = 0 < r["准入"] <= 3
    ax.scatter(r["单任务成本"], r["任务量"], s=r["可替代人力"] * 11, color=HAZ_COLOR[r["危险等级"]],
               ec=INK if thin else "white", lw=1.3 if thin else 0.5, zorder=3)
    if r["准入"] == 0:
        ax.scatter(r["单任务成本"], r["任务量"], s=34, marker="x", color=ACCENT, lw=1.5, zorder=4)
for s, (tx, ty) in {"S008": (48, 15.5), "S030": (27, 19.5)}.items():
    ax.plot([tx, d.at[s, "单任务成本"]], [ty * 1.06, d.at[s, "任务量"]], color=ACCENT, lw=0.6, zorder=2)
    ax.text(tx, ty, s, fontsize=7.5, color=ACCENT, ha="center", va="center", zorder=5, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=0.8))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(3.4, 260); ax.set_ylim(10.5, 340)
ax.set_xticks([5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["5", "10", "20", "50", "100", "200"])
ax.set_yticks([20, 50, 100, 200]); ax.set_yticklabels(["20", "50", "100", "200"]); ax.minorticks_off()
ax.set_xlabel("单任务人工成本 / 元"); ax.set_ylabel("站点日均任务量 / 单")

# 图例栏
lg = fig.add_axes([0.70, 0.155, 0.30, 0.815]); lg.axis("off"); lg.set_xlim(0, 1); lg.set_ylim(0, 1)
lg.text(0.0, 0.955, "危险等级", fontsize=8, color=INK, va="center", **EMPH)
for k, h in enumerate(["R1", "R2", "R3", "R4", "R5"]):
    lg.scatter([0.06 + 0.185 * k], [0.845], s=62, color=HAZ_COLOR[h], ec="white", lw=0.5)
    lg.text(0.06 + 0.185 * k, 0.755, h, fontsize=7.5, color=INK2, ha="center", va="center")
lg.text(0.0, 0.635, "可替代人力", fontsize=8, color=INK, va="center", **EMPH)
for x, v in [(0.06, 3), (0.33, 7), (0.63, 12)]:
    lg.scatter([x], [0.515], s=v * 11, fc="none", ec=INK3, lw=0.7)
    lg.text(x + 0.05 + 0.006 * v, 0.515, f"{v} 人", fontsize=7.5, color=INK2, ha="left", va="center")
lg.text(0.0, 0.375, "准入机型", fontsize=8, color=INK, va="center", **EMPH)
lg.scatter([0.06], [0.262], s=62, color="#e0e0e0", ec=INK, lw=1.3)
lg.text(0.16, 0.262, f"不超过 3 款（{int(((d['准入'] > 0) & (d['准入'] <= 3)).sum())} 站）", fontsize=7.5, color=INK2, va="center")
lg.scatter([0.06], [0.145], s=62, color="#e0e0e0", ec="white", lw=0.5)
lg.scatter([0.06], [0.145], s=34, marker="x", color=ACCENT, lw=1.5)
lg.text(0.16, 0.145, f"没有准入机型（{int((d['准入'] == 0).sum())} 站）", fontsize=7.5, color=INK2, va="center")
lg.scatter([0.06], [0.028], s=62, color="#e0e0e0", ec="white", lw=0.5)
lg.text(0.16, 0.028, f"5 款及以上（{int((d['准入'] >= 5).sum())} 站）", fontsize=7.5, color=INK2, va="center")
save(fig, "fig_q1_demand")
print(d.groupby("场景")[["单任务成本", "任务量", "可替代人力"]].agg(["min", "max"]).round(1))
print(d["准入"].value_counts().sort_index().to_dict())
