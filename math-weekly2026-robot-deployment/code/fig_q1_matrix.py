# -*- coding: utf-8 -*-
"""图：13 款准入产品 × 36 个站点的准入矩阵及其边际分布。"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from common import SCENES
from figstyle import ACCENT, HAZ_COLOR, INK, INK2, SCENE_SHORT, TYPE_COLOR, W_FULL, save
from model_base import F, P, S, admit_matrix

A = admit_matrix().values.astype(bool)
fit = F.values
prod = [j for j in range(A.shape[1]) if A[:, j].any()]
prod.sort(key=lambda j: (P["机型"].iloc[j] != "轮式双臂", -A[:, j].sum()))
order = sorted(range(len(S)), key=lambda i: (SCENES.index(S["场景"].iloc[i]), i))
A2, F2 = A[np.ix_(order, prod)].T, fit[np.ix_(order, prod)].T        # 行=产品，列=站点
nr, nc = A2.shape

Wmm, Hmm = 160.0, 80.0
fig = plt.figure(figsize=(W_FULL, W_FULL * Hmm / Wmm))
cw, ch = 3.28, 3.5
x0, y0 = 15.0, 15.5
ax = fig.add_axes([x0 / Wmm, y0 / Hmm, nc * cw / Wmm, nr * ch / Hmm])
cmap = LinearSegmentedColormap.from_list("fit", ["#dbe6f3", "#8fb0d6", "#3f74b3", "#1c3f73"])
norm = Normalize(80, 95)
for r in range(nr):
    for c in range(nc):
        if A2[r, c]:
            ax.add_patch(Rectangle((c + 0.06, nr - 1 - r + 0.06), 0.88, 0.88, fc=cmap(norm(F2[r, c])), ec="none"))
        elif F2[r, c] >= 0:
            ax.scatter([c + 0.5], [nr - 1 - r + 0.5], s=2.2, color="#b5b5b5", lw=0)
ax.set_xlim(0, nc); ax.set_ylim(0, nr)
ax.set_xticks(np.arange(nc) + 0.5); ax.set_xticklabels([S.index[i][2:] for i in order], fontsize=6.3)
ax.set_yticks(np.arange(nr) + 0.5); ax.set_yticklabels([P["型号"].iloc[j] for j in prod][::-1], fontsize=7.5)
ax.tick_params(length=0, pad=1.5)
for sp in ax.spines.values():
    sp.set_visible(False)
for lab, j in zip(ax.get_yticklabels(), prod[::-1]):
    lab.set_color(TYPE_COLOR[P["机型"].iloc[j]])
# 场景分隔线与标注
scn = [S["场景"].iloc[i] for i in order]
edges = [0] + [c for c in range(1, nc) if scn[c] != scn[c - 1]] + [nc]
for e in edges[1:-1]:
    ax.plot([e, e], [0, nr], color="white", lw=1.6, zorder=5)
nwa = sum(P["机型"].iloc[j] == "轮式双臂" for j in prod)
ax.plot([0, nc], [nr - nwa, nr - nwa], color="white", lw=1.6, zorder=5)
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, Wmm); bg.set_ylim(0, Hmm); bg.axis("off"); bg.patch.set_alpha(0)
for a, b in zip(edges[:-1], edges[1:]):
    xa, xb = x0 + a * cw + 0.5, x0 + b * cw - 0.5
    bg.plot([xa, xb], [6.3, 6.3], color=INK2, lw=0.7)
    bg.text((xa + xb) / 2, 3.6, SCENE_SHORT[scn[a]], fontsize=8, va="center", ha="center", color=INK)
# 危险等级色带
for c, i in enumerate(order):
    bg.add_patch(Rectangle((x0 + c * cw + 0.2, 8.0), cw - 0.4, 1.9, fc=HAZ_COLOR[S["危险等级"].iloc[i]], ec="none"))
bg.text(x0 - 1.2, 8.95, "危险等级", fontsize=7, va="center", ha="right", color=INK2)
bg.text(x0 - 1.2, 13.5, "站点", fontsize=7, va="center", ha="right", color=INK2)

# 上边际：每站准入产品数
tx = fig.add_axes([x0 / Wmm, (y0 + nr * ch + 1.5) / Hmm, nc * cw / Wmm, 11.0 / Hmm])
cnt = A2.sum(0)
tx.bar(np.arange(nc) + 0.5, cnt, width=0.72, color="#8a8f96", lw=0)
for c in np.where(cnt == 0)[0]:
    tx.scatter([c + 0.5], [1.0], marker="x", s=16, color=ACCENT, lw=1.3, zorder=4)
    tx.text(c + 0.5, 2.6, "0", fontsize=8, va="bottom", ha="center", color=ACCENT, fontweight="bold")
tx.set_xlim(0, nc); tx.set_ylim(0, 11)
tx.set_yticks([0, 5, 10]); tx.set_xticks([])
tx.tick_params(axis="y", labelsize=7, length=2)
tx.spines["bottom"].set_visible(False)
tx.set_ylabel("准入\n产品数", fontsize=7.5, rotation=0, ha="right", va="center", labelpad=4)

# 右边际：每款产品的准入站点数
rx = fig.add_axes([(x0 + nc * cw + 1.5) / Wmm, y0 / Hmm, 16.0 / Wmm, nr * ch / Hmm])
cs = A2.sum(1)[::-1]
rx.barh(np.arange(nr) + 0.5, cs, height=0.66, color=[TYPE_COLOR[P["机型"].iloc[j]] for j in prod[::-1]], lw=0)
for k, v in enumerate(cs):
    rx.text(v + 1.0, k + 0.5, f"{v}", fontsize=7.5, va="center", ha="left", color=INK)
rx.set_xlim(0, 37); rx.set_ylim(0, nr); rx.axis("off")
bg.text(x0 + nc * cw + 1.5, y0 + nr * ch + 2.6, "准入站点数", fontsize=7.5, va="center", ha="left", color=INK2)

# 图例
cax = fig.add_axes([(x0 + nc * cw + 2.5) / Wmm, (y0 + nr * ch + 8.6) / Hmm, 15.0 / Wmm, 1.6 / Hmm])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=[80, 85, 90, 95])
cb.ax.tick_params(labelsize=7, length=2, width=0.4, pad=1); cb.outline.set_linewidth(0.4)
bg.text(x0 + nc * cw + 10.0, y0 + nr * ch + 12.3, "适配分", fontsize=7.5, va="center", ha="center", color=INK2)
bg.add_patch(Rectangle((x0 + 0.2, Hmm - 3.1), 2.6, 2.6, fc=cmap(0.7), ec="none"))
bg.text(x0 + 3.8, Hmm - 1.8, "准入（颜色为适配分）", fontsize=7.5, va="center", ha="left", color=INK2)
bg.scatter([x0 + 38.5], [Hmm - 1.8], s=3.2, color="#9a9a9a", lw=0)
bg.text(x0 + 40.3, Hmm - 1.8, "适配矩阵可行、未过性能门槛", fontsize=7.5, va="center", ha="left", color=INK2)
bg.text(x0 + 84.0, Hmm - 1.8, "空白：矩阵判定不可行", fontsize=7.5, va="center", ha="left", color=INK2)
save(fig, "fig_q1_matrix")
print("fit range of admissible", F2[A2].min(), F2[A2].max(), "rows", nr, "cols", nc, "pairs", A2.sum())
