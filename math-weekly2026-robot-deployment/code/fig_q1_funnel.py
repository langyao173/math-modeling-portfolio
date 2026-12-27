# -*- coding: utf-8 -*-
"""图：准入漏斗——1728 个“站点×产品”组合逐关淘汰（按机型分解）。"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from common import RES
from figstyle import ACCENT, EMPH, INK, INK2, INK3, TYPE_COLOR, W_FULL, save

F = pd.read_csv(f"{RES}/q1_funnel.csv")
ORDER = ["轮式双臂", "履带特种", "四足", "轮式单臂", "双足人形"]        # 自下而上
V = F[ORDER].values.astype(float)
TOT = F["合计"].values
names = ["全部\n组合", "机型\n可接受", "防护\n等级", "防爆\n认证", "TRL\n成熟度",
         "适配分\n≥阈值", "额定\n负载", "自由度", "续航", "定位\n精度", "智能\n泛化"]

fig = plt.figure(figsize=(W_FULL, 3.25))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

BW = 1.15                                   # 柱宽
y0, Hh = 22.0, 58.0                         # 绘图区下沿与高度


def blocks(vals, scale, gap):
    """返回各机型色块的 (底, 高)。"""
    out, y = [], y0
    for v in vals:
        out.append((y, v * scale)); y += v * scale + (gap if v > 0 else 0)
    return out


def ribbon(x1, x2, a, b, color, alpha):
    """相邻两关之间的流带：左端区间 a=(底,顶)，右端区间 b。"""
    xm = (x1 + x2) / 2
    verts = [(x1, a[0]), (xm, a[0]), (xm, b[0]), (x2, b[0]), (x2, b[1]), (xm, b[1]), (xm, a[1]), (x1, a[1]), (x1, a[0])]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), fc=color, ec="none", alpha=alpha, zorder=2))


def draw(stages, xs, scale, gap, alpha=0.30):
    prev = None
    for k, x in zip(stages, xs):
        bl = blocks(V[k], scale, gap)
        for t, (yb, h) in zip(ORDER, bl):
            if h > 0:
                ax.add_patch(Rectangle((x - BW / 2, yb), BW, h, fc=TYPE_COLOR[t], ec="none", zorder=3))
        if prev is not None:
            kp, xp, blp = prev
            for t, (yb, h), (ybp, hp) in zip(ORDER, bl, blp):
                if h > 0:
                    ribbon(xp + BW / 2, x - BW / 2, (ybp, ybp + h), (yb, yb + h), TYPE_COLOR[t], alpha)
        prev = (k, x, bl)
    return


# 左段：四类硬约束（1728 -> 607），右段放大：阈值与性能门槛（607 -> 186）
xl = np.linspace(11.5, 34.0, 5)
xr = np.linspace(45.5, 93.5, 7)
s1 = Hh / (TOT[0] + 4 * 9); g1 = 9 * s1
s2 = Hh / (TOT[4] + 3 * 14); g2 = 14 * s2
draw([0, 1, 2, 3, 4], xl, s1, g1)
draw([4, 5, 6, 7, 8, 9, 10], xr, s2, g2)

# 放大指示：左段末柱 -> 右段首柱
top_l = y0 + TOT[4] * s1 + 3 * g1
top_r = y0 + TOT[4] * s2 + 3 * g2
for ya, yb in [(y0, y0), (top_l, top_r)]:
    ax.plot([xl[-1] + BW / 2 + 0.4, xr[0] - BW / 2 - 0.4], [ya, yb], color=INK3, lw=0.6, ls=(0, (3, 2)), zorder=1)
ax.text((xl[-1] + xr[0]) / 2 + 0.6, y0 + 7.5, "纵向放大\n%.1f 倍" % (s2 / s1), ha="center", va="center", fontsize=7.5, color=INK2, linespacing=1.3)

# 关卡名称、存活数与本关淘汰数
seq = list(zip([0, 1, 2, 3, 4], xl)) + list(zip([5, 6, 7, 8, 9, 10], xr[1:]))
for k, x in seq:
    ax.text(x, y0 - 2.0, names[k], ha="center", va="top", fontsize=8, color=INK, linespacing=1.15)
    ax.text(x, y0 - 12.3, f"{TOT[k]}", ha="center", va="top", fontsize=9, color=INK, fontweight="bold")
    if k > 0:
        d = TOT[k - 1] - TOT[k]
        ax.text(x, y0 - 17.6, f"−{d}" if d else "0", ha="center", va="top", fontsize=8, color=ACCENT if d else INK3)
ax.text(xr[0], y0 - 2.0, "矩阵\n可行", ha="center", va="top", fontsize=8, color=INK, linespacing=1.15)
ax.text(xr[0], y0 - 12.3, f"{TOT[4]}", ha="center", va="top", fontsize=9, color=INK, fontweight="bold")
ax.text(xl[0] - 5.2, y0 - 12.3, "存活组合", ha="right", va="top", fontsize=8, color=INK2)
ax.text(xl[0] - 5.2, y0 - 17.6, "本关淘汰", ha="right", va="top", fontsize=8, color=ACCENT)

# 两段的标题带
for xa, xb, txt in [(xl[0] - 2.4, xl[-1] + 2.4, "附件 3 的四类硬约束（−1 判定）"), (xr[0] - 2.4, xr[-1] + 2.4, "附件 2 的适配阈值与五项性能门槛")]:
    ax.plot([xa, xb], [93.5, 93.5], color=INK, lw=0.8)
    ax.text((xa + xb) / 2, 95, txt, ha="center", va="bottom", fontsize=8.5, color=INK, **EMPH)

# 机型名称与初始组合数（标在首柱左侧）
bl0 = blocks(V[0], s1, g1)
for t, (yb, h) in zip(ORDER, bl0):
    ax.text(xl[0] - BW / 2 - 0.8, yb + h / 2 + 1.6, t, ha="right", va="center", fontsize=8, color=INK)
    ax.text(xl[0] - BW / 2 - 0.8, yb + h / 2 - 2.6, f"{int(V[0][ORDER.index(t)])}", ha="right", va="center", fontsize=7.6, color=INK2)


def tag(x, y, n):
    ax.text(x, y, str(n), ha="center", va="center", fontsize=7.2, color=INK, zorder=8,
            bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=INK, lw=0.6))


bl4 = blocks(V[4], s2, g2); bl6 = blocks(V[6], s2, g2); bl7 = blocks(V[7], s2, g2); bl9 = blocks(V[9], s2, g2)
blf = blocks(V[10], s2, g2)
hm, ws, qd = bl4[4], bl6[3], bl7[2]
tag(xr[0] + BW / 2 + 1.6, hm[0] + hm[1] / 2, 1)
tag(xr[2] + BW / 2 + 1.6, ws[0] + ws[1] / 2 + 0.3, 2)
tag(xr[3] + BW / 2 + 1.6, qd[0] + qd[1] / 2 + 0.3, 3)
tag(xr[5] + BW / 2 + 1.6, y0 + 222 * s2, 4)
lines = ["双足人形 132 → 0：适配分 42–73，逐站低于阈值至少 2 分",
         "轮式单臂 17 → 0：自由度 9–10，所在站点下限 14–16",
         "四足 32 → 0：续航 3.9–4.8 h，所在站点下限 5–7 h",
         "轮式双臂 270 → 170：中端机型泛化分 68–70，96 组仅 7 组达标"]
for n, txt in enumerate(lines):
    yy = 89.0 - n * 5.4
    tag(55.0, yy, n + 1)
    ax.text(56.8, yy, txt, ha="left", va="center", fontsize=7.8, color=INK)
# 终点
ytop = blf[1][0] + blf[1][1]
ax.plot([xr[-1], xr[-1]], [ytop + 1.0, 56.6], color=ACCENT, lw=0.8)
ax.text(xr[-1] + 1.8, 57.6, "准入 186 组\n13 款产品、34 个站点", ha="right", va="bottom", fontsize=8, color=ACCENT, linespacing=1.3, **EMPH)
ax.text(xr[-1] + BW / 2 + 0.7, blf[0][0] + blf[0][1] / 2, "170", ha="left", va="center", fontsize=8, color=TYPE_COLOR["轮式双臂"], fontweight="bold")
ax.text(xr[-1] + BW / 2 + 0.7, blf[1][0] + blf[1][1] / 2, "16", ha="left", va="center", fontsize=8, color=TYPE_COLOR["履带特种"], fontweight="bold")

save(fig, "fig_q1_funnel")
