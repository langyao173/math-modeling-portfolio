# -*- coding: utf-8 -*-
"""图：产品库的两因子结构。(a) 各指标方差的机型、档位归因；(b) 能力指数—单价阶梯。"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RES
from figstyle import EMPH, INK, INK2, INK3, TYPE_COLOR, TYPE_MARK, W_FULL, panel, save

vd = pd.read_csv(os.path.join(RES, "q1_variance_decomp.csv"), encoding="utf-8-sig")
cl = pd.read_csv(os.path.join(RES, "q1_cluster.csv"), encoding="utf-8-sig")

fig = plt.figure(figsize=(W_FULL, 2.62))
ax = fig.add_axes([0.0, 0.03, 0.47, 0.885])
bx = fig.add_axes([0.555, 0.165, 0.335, 0.75])

# ---------- (a) 归因：背靠背条形 ----------
n = len(vd)
gap = 0.36                                   # 中间留给指标名的半宽
C_T, C_G = "#3a3a3a", "#b3b3b3"
for k, r in vd.iterrows():
    yk = n - 1 - k
    ax.barh(yk, -r["机型解释"], left=-gap, height=0.62, color=C_T, lw=0)
    ax.barh(yk, r["档位解释"], left=gap, height=0.62, color=C_G, lw=0)
    ax.text(0, yk, r["指标"], fontsize=8, va="center", ha="center", color=INK)
    ax.text(-gap - r["机型解释"] - 0.03, yk, f"{r['机型解释']:.2f}", fontsize=7.5, va="center", ha="right", color=INK2)
    ax.text(gap + r["档位解释"] + 0.03, yk, f"{r['档位解释']:.2f}", fontsize=7.5, va="center", ha="left", color=INK2)
ax.text(-gap, n - 0.2, "机型解释的方差比例", fontsize=8, va="bottom", ha="right", color=C_T, **EMPH)
ax.text(gap, n - 0.2, "档位解释的方差比例", fontsize=8, va="bottom", ha="left", color="#7d7d7d", **EMPH)
for ya, yb, lab in [(n - 0.55, n - 6.45, "机型\n主导"), (n - 6.55, n - 8.45, "两者\n分担"), (n - 8.55, -0.45, "档位\n主导")]:
    ax.plot([-1.62, -1.62], [ya, yb], color=INK3, lw=0.7)
    ax.text(-1.69, (ya + yb) / 2, lab, fontsize=7.5, va="center", ha="right", color=INK3, linespacing=1.15)
ax.set_xlim(-1.95, 1.62); ax.set_ylim(-0.6, n + 0.5)
ax.axis("off")
panel(ax, "(a)", x=0.02, y=1.0)

# ---------- (b) 价格阶梯 ----------
types = ["履带特种", "双足人形", "轮式双臂", "四足", "轮式单臂"]
X = np.c_[np.stack([(cl["机型"] == t).astype(float) for t in types], axis=1), cl["能力指数"].values]
y = np.log(cl["单价"].values)
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
r2 = 1 - ((y - X @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()
beta = coef[-1]
xx = np.array([-2, 102])
for k, t in enumerate(types):
    bx.plot(xx, np.exp(coef[k] + beta * xx), color=TYPE_COLOR[t], lw=1.0, alpha=0.75, zorder=2)
    d = cl[cl["机型"] == t]
    bx.scatter(d["能力指数"], d["单价"], s=17, marker=TYPE_MARK[t], color=TYPE_COLOR[t], ec="white", lw=0.4, zorder=3)
    bx.text(104.5, np.exp(coef[k] + beta * 102) * {"四足": 1.06, "轮式单臂": 0.93}.get(t, 1.0), t, fontsize=8, va="center", ha="left", color=TYPE_COLOR[t])
bx.set_yscale("log")
bx.set_yticks([20, 30, 50, 80, 120]); bx.set_yticklabels(["20", "30", "50", "80", "120"]); bx.minorticks_off()
bx.set_xlim(-4, 104); bx.set_ylim(15, 200)
bx.set_xticks([0, 25, 50, 75, 100])
bx.set_xlabel("能力指数"); bx.set_ylabel("单价 / 万元（对数刻度）")
bx.text(-1, 181, "能力指数每升 10 分", fontsize=8, va="center", ha="left", color=INK2)
bx.text(-1, 155, f"单价升 {np.exp(10 * beta) - 1:.1%}", fontsize=8, va="center", ha="left", color=INK2)
bx.text(31, 155, f"($R^2$ = {r2:.3f})", fontsize=8, va="center", ha="left", color=INK2)
panel(bx, "(b)", x=-0.18, y=1.0)
save(fig, "fig_q1_products")
print("beta per 10 =", np.exp(10 * beta) - 1, "R2 =", r2)
