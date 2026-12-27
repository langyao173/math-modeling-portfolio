# -*- coding: utf-8 -*-
"""图：推荐方案 N 的空间部署与片区共享的潜力。
(a) 方案 N 的部署。底图按“离哪个站点最近”划分各站的服务范围（泰森多边形），颜色为该站设备的产能利用率；
    两个椭圆分别是任务量和设备台数的标准差椭圆，菱形为各自的重心。
(b) 允许路程 1.5 km 以内的站点共享设备时的最优方案：共享组、设备驻点、派出线路，颜色仍为产能利用率。
(c) 一个共享组的放大：谁的设备去哪个站、每天完成多少任务。
(d) 共享的净现值增益随每条线路年调拨成本的变化及盈亏平衡点。"""
import json
import os

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import ConnectionPatch, Ellipse, Polygon, Rectangle
from scipy.spatial import ConvexHull, Voronoi

import model_base as mb
from common import RES
from figstyle import ACCENT, EMPH, INK, INK2, INK3, SCENE_SHORT, TYPE_COLOR, W_FULL, save
from model_base import P, S

al = pd.read_csv(os.path.join(RES, "q3_recommended_alloc.csv"), encoding="utf-8-sig").set_index("站点")
X = np.load(os.path.join(RES, "q3_recommended_X.npy"))
XS = np.load(os.path.join(RES, "q3_sharing_X.npy"))
pool = pd.read_csv(os.path.join(RES, "q3_sharing_pools.csv"), encoding="utf-8-sig").set_index("站点")
links = pd.read_csv(os.path.join(RES, "q3_sharing_links.csv"), encoding="utf-8-sig")
scan = pd.read_csv(os.path.join(RES, "q3_sharing_cost.csv"), encoding="utf-8-sig")
shr = json.load(open(os.path.join(RES, "q3_sharing.json"), encoding="utf-8"))
ty = P["机型"].values
sid = list(S.index)
NS = len(sid)
px, py, (lon0, lat0, KX, KY) = mb.site_xy()
PTS = np.c_[px, py]
units, us = X.sum(1).astype(int), XS.sum(1).astype(int)
zone = S["区域"].values.astype(object)
need = S["任务量"].values.astype(float)
TEAL = "#1b7f72"
UTIL_COL = ["#f2f0f7", "#dadaeb", "#bcbddc", "#9e9ac8", "#6a51a3"]      # 产能利用率分级：单色相由浅到深
UTIL_LAB = ["25% 以下", "25%—50%", "50%—75%", "75%—100%"]
HALO = [pe.withStroke(linewidth=1.5, foreground="white")]
MM = 25.4 / 72                                                          # 1 pt 的毫米数


# ---------------------------- 几何工具 ----------------------------
def buffered_hull(pts, b, step=10):
    """点集凸包向外扩 b（km）后的圆角凸多边形，逆时针。"""
    hv = pts[ConvexHull(pts).vertices]
    n, out = len(hv), []
    for k in range(n):
        p0, p1, p2 = hv[k - 1], hv[k], hv[(k + 1) % n]
        a1 = np.arctan2(*(p1 - p0)[::-1]) - np.pi / 2            # 前一条边的外法向角
        a2 = np.arctan2(*(p2 - p1)[::-1]) - np.pi / 2
        while a2 < a1:
            a2 += 2 * np.pi
        for a in np.linspace(a1, a2, max(2, int(np.degrees(a2 - a1) / step) + 2)):
            out.append(p1 + b * np.array([np.cos(a), np.sin(a)]))
    return np.array(out)


def clip_poly(sub, clip):
    """用逆时针凸多边形 clip 裁剪多边形 sub（逐边半平面裁剪）。"""
    out = [np.asarray(p, float) for p in sub]
    for k in range(len(clip)):
        a, b = clip[k], clip[(k + 1) % len(clip)]
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        src, out = out, []
        for m in range(len(src)):
            p, q = src[m], src[(m + 1) % len(src)]
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if sp * sq < 0:
                out.append(p + (q - p) * sp / (sp - sq))
        if not out:
            break
    return np.array(out)


HULL = buffered_hull(PTS, 0.8)
FAR = 200.0
vor = Voronoi(np.vstack([PTS, [[-FAR, -FAR], [FAR, -FAR], [FAR, FAR], [-FAR, FAR]]]))
CELL = []                                                        # 各站的服务范围（泰森多边形与外轮廓的交）
for i in range(NS):
    v = vor.vertices[vor.regions[vor.point_region[i]]]
    v = v[np.argsort(np.arctan2(v[:, 1] - py[i], v[:, 0] - px[i]))]
    CELL.append(clip_poly(v, HULL))
EDGE = {}                                                        # 线段 -> 共用它的站点
for i in range(NS):
    for a, b in zip(CELL[i], np.roll(CELL[i], -1, axis=0)):
        if np.hypot(*(a - b)) > 1e-9:
            EDGE.setdefault(tuple(sorted([tuple(np.round(a, 5)), tuple(np.round(b, 5))])), []).append(i)


def boundary(label):
    """label[i] 相同的相邻站点视为一片，返回各片之间的分界线段（不含整个区域的外轮廓）。"""
    return [e for e, own in EDGE.items() if len(own) == 2 and label[own[0]] != label[own[1]]]


def outline(members):
    """若干站点的服务范围合并后的外轮廓线段。"""
    ms = set(members)
    return [e for e, own in EDGE.items() if sum(o in ms for o in own) == 1]


def draw_segs(ax, segs, **kw):
    for a, b in segs:
        ax.plot([a[0], b[0]], [a[1], b[1]], solid_capstyle="round", **kw)


def sde(w):
    """加权标准差椭圆：重心、长短半轴（km）和长轴方位角（度，自东向逆时针）。"""
    w = np.asarray(w, float)
    cx, cy = (w * px).sum() / w.sum(), (w * py).sum() / w.sum()
    dx, dy = px - cx, py - cy
    cov = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]]) / w.sum()
    ev, vec = np.linalg.eigh(cov)
    return cx, cy, np.sqrt(ev[1]), np.sqrt(ev[0]), np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))


def base_map(ax, fill, hatch=(), lw_cell=0.35, lw_zone=0.8, lw_out=0.8):
    """泰森多边形底图：逐站填色，站点之间为白色细线，片区之间为深色线。"""
    for i in range(NS):
        ax.add_patch(Polygon(CELL[i], closed=True, fc=fill[i], ec="none", zorder=1))
        if i in hatch:
            ax.add_patch(Polygon(CELL[i], closed=True, fc="none", ec="#a6a6a6", lw=0, hatch="/////", zorder=1.1))
    draw_segs(ax, [e for e, own in EDGE.items() if len(own) == 2 and zone[own[0]] == zone[own[1]]],
              color="white", lw=lw_cell, zorder=1.3)
    draw_segs(ax, boundary(zone), color=INK2, lw=lw_zone, zorder=1.5)
    ax.add_patch(Polygon(HULL, closed=True, fc="none", ec=INK2, lw=lw_out, zorder=1.6))


def frame(ax, ticks=True):
    """地图框：四边刻度，下、左两边标注经纬度。"""
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.8); sp.set_color(INK)
    if not ticks:
        ax.set_xticks([]); ax.set_yticks([])
        return
    lon_t, lat_t = [114.30, 114.35, 114.40], [30.55, 30.60, 30.65]
    ax.set_xticks([(v - lon0) * KX for v in lon_t]); ax.set_xticklabels([f"{v:.2f}°E" for v in lon_t], fontsize=6.3)
    ax.set_yticks([(v - lat0) * KY for v in lat_t])
    ax.set_yticklabels([f"{v:.2f}°N" for v in lat_t], fontsize=6.3, rotation=90, va="center")
    ax.tick_params(axis="both", which="both", top=True, right=True, direction="out", length=2.6, width=0.6, pad=1.5)


def squares(ax, cx, cy, cols, size, gap, edge=None, z=4):
    """一台设备一个方块，横向排开。"""
    n = len(cols)
    for k, c in enumerate(cols):
        xx = cx + (k - (n - 1) / 2) * (size + gap)
        ax.add_patch(Rectangle((xx - size / 2, cy - size / 2), size, size, fc=c, ec=edge or "white",
                               lw=0.85 if edge else 0.4, zorder=z))


def unit_cols(Xrow):
    return [TYPE_COLOR[ty[j]] for j in np.where(Xrow > 0)[0] for _ in range(int(Xrow[j]))]


Wmm, Hmm = 160.0, 113.0
fig = plt.figure(figsize=(W_FULL, W_FULL * Hmm / Wmm))
mm = lambda x0, y0, w, h: [x0 / Wmm, y0 / Hmm, w / Wmm, h / Hmm]
XC, YC = (HULL[:, 0].min() + HULL[:, 0].max()) / 2, (HULL[:, 1].min() + HULL[:, 1].max()) / 2
SPAN_X, SPAN_Y = 13.3, 18.0                                      # 地图框的东西、南北跨度（km）
X0, X1, Y0, Y1 = XC - SPAN_X / 2, XC + SPAN_X / 2, YC - SPAN_Y / 2, YC + SPAN_Y / 2
gc = lambda w: np.array([(w * px).sum() / w.sum(), (w * py).sum() / w.sum()])
C_NEED, C_N, C_SH = gc(need), gc(units.astype(float)), gc(us.astype(float))
dist = lambda a, b: float(np.hypot(*(a - b)))


def inside(p, poly):
    """点是否在逆时针凸多边形内。"""
    a, b = poly, np.roll(poly, -1, axis=0)
    return bool(np.all((b[:, 0] - a[:, 0]) * (p[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[0] - a[:, 0]) >= -1e-9))


def overlap(b, c):
    return max(0.0, min(b[2], c[2]) - max(b[0], c[0])) * max(0.0, min(b[3], c[3]) - max(b[1], c[1]))


def free_spot(cells, w, h, boxes, anchor, step=0.1):
    """在若干多边形（一个片区或一个共享组的服务范围）内给 w×h 的文字找位置，要求不压住 boxes 中的任何矩形，
    并尽量靠近 anchor。依次尝试：整块文字落在范围内；文字中心落在范围内；离 anchor 最近的空白处。
    返回 (x, y, 中心是否在范围内)。"""
    xs = np.concatenate([c[:, 0] for c in cells]); ys = np.concatenate([c[:, 1] for c in cells])
    grids = [(np.arange(xs.min() + w / 2, xs.max() - w / 2 + 1e-9, step), np.arange(ys.min() + h / 2, ys.max() - h / 2 + 1e-9, step)),
             (np.arange(xs.min(), xs.max() + 1e-9, step), np.arange(ys.min(), ys.max() + 1e-9, step)),
             (np.arange(X0 + w / 2 + 0.1, X1 - w / 2 - 0.1, step), np.arange(Y0 + h / 2 + 0.1, Y1 - h / 2 - 0.1, step))]
    for tier, (gx, gy) in enumerate(grids):
        best = None
        for cx in gx:
            for cy in gy:
                b = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                if any(overlap(b, c) > 0 for c in boxes):
                    continue
                pts = [(cx + u * w / 2, cy + v * h / 2) for u in (-1, -0.5, 0, 0.5, 1) for v in (-1, 0, 1)]
                if tier == 0 and not all(any(inside(p, c) for c in cells) for p in pts):
                    continue
                if tier == 1 and not any(inside((cx, cy), c) for c in cells):
                    continue
                if tier == 2:
                    ins = [inside(p, HULL) for p in pts]
                    if any(ins) and not all(ins):                # 不跨在外轮廓线上
                        continue
                d = np.hypot(cx - anchor[0], cy - anchor[1])
                if best is None or d < best[0]:
                    best = (d, cx, cy)
        if best is not None:
            return best[1], best[2], tier < 2
    raise ValueError("没有可用的位置")


# ============================== (a) 方案 N 的部署与产能利用率 ==============================
AX0, AY0, AH = 9.5, 8.5, 102.0
SC = AH / SPAN_Y                                                 # 每公里的毫米数
AW = SPAN_X * SC
ax = fig.add_axes(mm(AX0, AY0, AW, AH))
ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect("equal")
cover, cap = al["覆盖率"].values, al["有效产能"].values
util = np.where(cap > 0, np.minimum(1.0, need / np.maximum(cap, 1e-9)), 0.0)
cls = np.where(units == 0, -1, np.where(cover < 1 - 1e-9, 4, np.minimum(3, np.floor(util / 0.25).astype(int))))
base_map(ax, ["white" if c < 0 else UTIL_COL[c] for c in cls], hatch=set(np.where(cls < 0)[0]))

# 标准差椭圆与重心：任务量（虚线）与设备台数（实线）
DASH = (0, (4, 2.2))
for w_, ls, col in [(need, DASH, INK), (units, "-", ACCENT)]:
    cx_, cy_, a_, b_, ang = sde(w_)
    ax.add_patch(Ellipse((cx_, cy_), 2 * a_, 2 * b_, angle=ang, fc="none", ec=col, lw=0.75, ls=ls, zorder=3))
ax.annotate("", xy=C_N, xytext=C_NEED, zorder=7,
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=5, shrinkA=2.4, shrinkB=2.4))
ax.plot(*C_NEED, marker="D", ms=3.4, mfc="white", mec=INK, mew=0.8, zorder=8)
ax.plot(*C_N, marker="D", ms=3.4, mfc=ACCENT, mec=ACCENT, mew=0.8, zorder=8)

# 站点标记：一台设备一个方块；紧挨着的站点互相错开一点（不超过 0.15 km）
SQ, GAP = 0.33, 0.05
qx, qy = px.copy(), py.copy()
hw = np.where(units >= 2, SQ + GAP / 2, SQ / 2)                  # 标记的半宽
for _ in range(60):
    for i in range(NS):
        for j in range(i + 1, NS):
            dx, dy = qx[j] - qx[i], qy[j] - qy[i]
            if abs(dx) < hw[i] + hw[j] + 0.06 and abs(dy) < SQ + 0.06:
                d = max(np.hypot(dx, dy), 1e-6)
                for k, sg in ((i, -1), (j, 1)):
                    nx_, ny_ = qx[k] + sg * 0.008 * dx / d, qy[k] + sg * 0.008 * dy / d
                    if np.hypot(nx_ - px[k], ny_ - py[k]) <= 0.15:
                        qx[k], qy[k] = nx_, ny_
for i in range(NS):
    if units[i] == 0:
        ax.add_patch(Rectangle((qx[i] - SQ / 2, qy[i] - SQ / 2), SQ, SQ, fc="white", ec=INK2, lw=0.7, zorder=4))
        for sg in (1, -1):
            ax.plot([qx[i] - 0.1, qx[i] + 0.1], [qy[i] - 0.1 * sg, qy[i] + 0.1 * sg], color=INK2, lw=0.7, zorder=5)
    else:
        squares(ax, qx[i], qy[i], unit_cols(X[i]), SQ, GAP)

# 片区名称与站点编号：自动避让
boxes = [(qx[i] - hw[i] - 0.04, qy[i] - SQ / 2 - 0.04, qx[i] + hw[i] + 0.04, qy[i] + SQ / 2 + 0.04) for i in range(NS)]
boxes += [(c[0] - 0.22, c[1] - 0.22, c[0] + 0.22, c[1] + 0.22) for c in (C_NEED, C_N)]
LEG1 = (X0 + 0.4, Y1 - 0.55)                                     # 图例一的左上角、图例二的左下角
LEG2 = (X0 + 0.3, Y0 + 0.45)
boxes += [(LEG1[0] - 0.1, LEG1[1] - 4.75, LEG1[0] + 5.5, LEG1[1] + 0.3), (LEG2[0] - 0.1, LEG2[1] - 0.3, LEG2[0] + 4.5, LEG2[1] + 1.3),
          (X1 - 4.1, Y0, X1, Y0 + 1.0), (X1 - 1.3, Y0, X1, Y0 + 3.1)]
pad = 0.12                                                       # 文字四周留出的空隙（km）
ZFS = 7.0
for g in sorted(set(zone), key=lambda g: (zone == g).sum()):
    ids = np.where(zone == g)[0]
    w, h = len(g) * ZFS * MM / SC + 2 * pad, ZFS * MM / SC + 2 * pad
    zx_, zy_, _ = free_spot([CELL[i] for i in ids], w, h, boxes, (px[ids].mean(), py[ids].mean()))
    ax.text(zx_, zy_, g, fontsize=ZFS, color=INK, ha="center", va="center", zorder=6, path_effects=HALO, **EMPH)
    boxes.append((zx_ - w / 2, zy_ - h / 2, zx_ + w / 2, zy_ + h / 2))
NW, NH = 2 * 5.9 * 0.5 * MM / SC + 0.04, 5.9 * 0.72 * MM / SC + 0.04   # 两位编号的宽、高（km）
order = np.argsort([np.sort(np.hypot(qx - qx[i], qy - qy[i]))[1] for i in range(NS)])
for i in order:
    dxs, dys = hw[i] + NW / 2 + 0.05, SQ / 2 + NH / 2 + 0.05
    cands = [(0, -dys), (dxs, 0), (-dxs, 0), (0, dys), (dxs, -dys * 0.85), (-dxs, -dys * 0.85), (dxs, dys * 0.85), (-dxs, dys * 0.85)]
    best = None
    for rank, (dx, dy) in enumerate(cands):
        b = (qx[i] + dx - NW / 2, qy[i] + dy - NH / 2, qx[i] + dx + NW / 2, qy[i] + dy + NH / 2)
        sc = sum(overlap(b, c) for n, c in enumerate(boxes) if n != i) + 1e-4 * rank
        if best is None or sc < best[0]:
            best = (sc, b, dx, dy)
    boxes.append(best[1])
    if cls[i] == 4:
        ax.text(qx[i] + best[2], qy[i] + best[3], sid[i][2:], fontsize=5.9, color="white", ha="center", va="center", zorder=5)
    else:
        ax.text(qx[i] + best[2], qy[i] + best[3], sid[i][2:], fontsize=5.9, color=INK, ha="center", va="center", zorder=5,
                path_effects=[pe.withStroke(linewidth=0.9, foreground=UTIL_COL[max(cls[i], 0)] if cls[i] >= 0 else "white")])
frame(ax)
# 比例尺与指北针（右下角）
bx0, by0 = X1 - 3.75, Y0 + 0.5
for k in range(3):
    ax.add_patch(Rectangle((bx0 + k, by0), 1.0, 0.15, fc=INK if k % 2 == 0 else "white", ec=INK, lw=0.5, zorder=9))
for k in range(4):
    ax.text(bx0 + k, by0 + 0.42, f"{k}", fontsize=6.0, color=INK, ha="center", va="center")
ax.text(bx0 + 3.42, by0 + 0.42, "km", fontsize=6.0, color=INK, ha="center", va="center")
ax.annotate("", xy=(X1 - 0.75, Y0 + 2.45), xytext=(X1 - 0.75, Y0 + 1.25),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=8), zorder=9)
ax.text(X1 - 0.75, Y0 + 2.8, "N", fontsize=7.4, color=INK, ha="center", va="center", fontweight="bold")
# 图例一（左上角空白处）：产能利用率分级与机型
(lx, ly), dyl = LEG1, 0.5
ax.text(lx, ly, "设备产能利用率", fontsize=6.5, color=INK, ha="left", va="center", **EMPH)
rows_ = [(UTIL_COL[k], None, f"{UTIL_LAB[k]}（{int((cls == k).sum())} 站）") for k in range(4)]
part = cover[cls == 4]
rows_.append((UTIL_COL[4], None, f"满载，覆盖 {part.min() * 100:.0f}%—{part.max() * 100:.0f}%（{len(part)} 站）"))
rows_.append(("white", "/////", f"没有准入机型（{int((cls < 0).sum())} 站）"))
for k, (fc, ht, lab) in enumerate(rows_):
    yy = ly - dyl * (k + 1)
    ax.add_patch(Rectangle((lx, yy - 0.16), 0.5, 0.32, fc=fc, ec="#9a9a9a" if ht else INK3, lw=0.3, hatch=ht, zorder=9))
    ax.text(lx + 0.66, yy, lab, fontsize=5.9, color=INK, ha="left", va="center")
for k, t in enumerate(["轮式双臂", "履带特种"]):
    yy = ly - dyl * (7.6 + k)
    squares(ax, lx + 0.25, yy, [TYPE_COLOR[t]], SQ, 0, z=9)
    ax.text(lx + 0.66, yy, f"{t}（{int(X[:, ty == t].sum())} 台）", fontsize=5.9, color=INK, ha="left", va="center")
# 图例二（左下角空白处）：标准差椭圆与重心
sx, sy = LEG2
ax.plot(sx + 0.06, sy, marker="D", ms=2.9, mfc="white", mec=INK, mew=0.7, zorder=9)
ax.plot(sx + 0.44, sy, marker="D", ms=2.9, mfc=ACCENT, mec=ACCENT, mew=0.7, zorder=9)
ax.text(sx + 0.66, sy, f"两个重心相距 {dist(C_N, C_NEED):.2f} km", fontsize=5.9, color=INK, ha="left", va="center")
for k, (c, ls, lab) in enumerate([(ACCENT, "-", "设备台数的标准差椭圆"), (INK, DASH, "任务量的标准差椭圆")]):
    ax.plot([sx, sx + 0.5], [sy + dyl * (k + 1)] * 2, color=c, lw=0.8, ls=ls, zorder=9)
    ax.text(sx + 0.66, sy + dyl * (k + 1), lab, fontsize=5.9, color=INK, ha="left", va="center")
TOP = (AY0 + AH + 1.6) / Hmm
fig.text(1.5 / Wmm, TOP, "(a)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)

# ============================== (b) 路程 1.5 km 以内共享设备时的最优方案 ==============================
BX0, BH = AX0 + AW + 7.0, 60.5
SB = BH / SPAN_Y
BW = SPAN_X * SB
BY0 = AY0 + AH - BH
bx = fig.add_axes(mm(BX0, BY0, BW, BH))
bx.set_xlim(X0, X1); bx.set_ylim(Y0, Y1); bx.set_aspect("equal")
TEAL_L, GREY_L = "#cfe6e1", "#f3f3f3"
gid = pool["共享组"].reindex(sid).values
gsize = pool.groupby("共享组")["任务量"].transform("size").reindex(sid).values
multi = gsize > 1
cov_s = pool["共享方案覆盖率"].reindex(sid).values
base_map(bx, [TEAL_L if multi[i] else ("white" if units[i] == 0 else GREY_L) for i in range(NS)],
         hatch=set(np.where(units == 0)[0]), lw_cell=0.3, lw_zone=0.45, lw_out=0.6)
for g in np.unique(gid[multi]):
    draw_segs(bx, outline(np.where(gid == g)[0]), color=TEAL, lw=1.0, zorder=2.5)
for _, r in links.drop_duplicates(["驻点", "服务站点"]).iterrows():
    a, b = sid.index(r["驻点"]), sid.index(r["服务站点"])
    bx.plot([px[a], px[b]], [py[a], py[b]], color=TEAL, lw=0.8, zorder=3, solid_capstyle="round")
SQB = 0.5
for i in range(NS):
    if us[i] > 0:
        squares(bx, px[i], py[i], unit_cols(XS[i]), SQB, 0.04, z=5)
    elif cov_s[i] > 1e-6:
        bx.plot(px[i], py[i], marker="o", ms=2.5, mfc="white", mec=TEAL, mew=0.7, zorder=4)
zi = [sid.index(s) for s in shr["减少台数最多的共享组"]["站点"]]          # 在 (c) 中放大的共享组：减少台数最多的一组
zx, zy = (px[zi].min() + px[zi].max()) / 2, (py[zi].min() + py[zi].max()) / 2
half = max(px[zi].max() - px[zi].min(), py[zi].max() - py[zi].min()) / 2 + 0.6
# 各共享组的台数变化（独立配置→共享），写在组内的空位上
bb = [(px[i] - 0.45 * max(us[i], 1), py[i] - 0.42, px[i] + 0.45 * max(us[i], 1), py[i] + 0.42) for i in range(NS)]
for _, r in links.iterrows():                                    # 派出线路沿线也要避开
    a, b = sid.index(r["驻点"]), sid.index(r["服务站点"])
    for f in np.linspace(0, 1, 7):
        bb.append((px[a] + f * (px[b] - px[a]) - 0.14, py[a] + f * (py[b] - py[a]) - 0.14,
                   px[a] + f * (px[b] - px[a]) + 0.14, py[a] + f * (py[b] - py[a]) + 0.14))
bb += [(c[0] - 0.4, c[1] - 0.4, c[0] + 0.4, c[1] + 0.4) for c in (C_NEED, C_SH)]
bb += [(zx - half - 0.1, zy + sg * half - 0.1, zx + half + 0.1, zy + sg * half + 0.1) for sg in (-1, 1)]     # 放大框的四条边
bb += [(zx + sg * half - 0.1, zy - half - 0.1, zx + sg * half + 0.1, zy + half + 0.1) for sg in (-1, 1)]
GFS = 6.6
for g in np.unique(gid[multi]):
    idx = np.where(gid == g)[0]
    lab = f"{int(units[idx].sum())}→{int(us[idx].sum())}"
    w, h = 2.45 * GFS * MM / SB + 0.3, GFS * MM / SB + 0.3
    gx, gy, within = free_spot([CELL[i] for i in idx], w, h, bb, (px[idx].mean(), py[idx].mean()), step=0.15)
    if not within:                                               # 组内放不下的，用细线引回本组
        bx.plot([gx, px[idx].mean()], [gy, py[idx].mean()], color=INK2, lw=0.4, zorder=6.5)
    bx.text(gx, gy, lab, fontsize=GFS, color=INK, ha="center", va="center", zorder=7, path_effects=HALO, **EMPH)
    bb.append((gx - w / 2, gy - h / 2, gx + w / 2, gy + h / 2))
bx.plot(*C_NEED, marker="D", ms=3.0, mfc="white", mec=INK, mew=0.7, zorder=8)
bx.plot(*C_SH, marker="D", ms=3.0, mfc=TEAL, mec=TEAL, mew=0.7, zorder=8)
frame(bx, ticks=False)
fig.text((BX0 - 5.8) / Wmm, TOP, "(b)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)
# (b) 的图例与要点，放在地图右侧
LX0 = BX0 + BW + 1.6
lb = fig.add_axes(mm(LX0, BY0, Wmm - LX0 - 0.3, BH)); lb.axis("off"); lb.set_xlim(0, Wmm - LX0 - 0.3); lb.set_ylim(0, BH)
head_ = [f"共享半径 {shr['基准情形']['半径_km']:.1f} km", f"{int(units.sum())} 台 → {shr['基准情形_台数']} 台",
         f"净现值 +{shr['基准情形_增益占比'] * 100:.1f}%", f"利用率 {shr['推荐方案_产能利用率'] * 100:.0f}%→{shr['基准情形_产能利用率'] * 100:.0f}%"]
for k, t in enumerate(head_):
    lb.text(0.2, BH - 2.2 - 3.9 * k, t, fontsize=6.3, color=INK, ha="left", va="center", **EMPH)
yy = BH - 21.5
lb.add_patch(Rectangle((0.3, yy - 1.2), 2.6, 2.4, fc=TEAL_L, ec=TEAL, lw=0.8)); lb.text(4.0, yy, "共享组", fontsize=5.9, va="center")
yy -= 4.3
lb.plot([0.3, 2.9], [yy, yy], color=TEAL, lw=0.9); lb.text(4.0, yy, "派出线路", fontsize=5.9, va="center")
yy -= 4.3
lb.add_patch(Rectangle((0.7, yy - 0.9), 1.8, 1.8, fc=TYPE_COLOR["轮式双臂"], ec="white", lw=0.3)); lb.text(4.0, yy, "设备驻点", fontsize=5.9, va="center")
yy -= 4.3
lb.plot(1.6, yy, marker="o", ms=2.6, mfc="white", mec=TEAL, mew=0.7); lb.text(4.0, yy, "由邻站设备", fontsize=5.9, va="center")
lb.text(4.0, yy - 3.0, "服务的站点", fontsize=5.9, va="center")
yy -= 7.6
lb.text(0.2, yy, "5→2：独立配置", fontsize=5.9, va="center"); lb.text(0.2, yy - 3.0, "5 台，共享 2 台", fontsize=5.9, va="center")
yy -= 7.6
lb.plot(0.9, yy, marker="D", ms=2.8, mfc="white", mec=INK, mew=0.7); lb.plot(3.1, yy, marker="D", ms=2.8, mfc=TEAL, mec=TEAL, mew=0.7)
lb.text(4.6, yy, "任务量、设备", fontsize=5.9, va="center")
lb.text(0.2, yy - 3.0, f"重心相距 {dist(C_SH, C_NEED):.2f} km", fontsize=5.9, va="center")

# ============================== (c) 一个共享组的放大 ==============================
CW = 33.0
cx_ = fig.add_axes(mm(BX0, AY0, CW, CW))
cx_.set_xlim(zx - half, zx + half); cx_.set_ylim(zy - half, zy + half); cx_.set_aspect("equal")
for i in range(NS):
    cx_.add_patch(Polygon(CELL[i], closed=True, fc=TEAL_L if gid[i] == gid[zi[0]] else GREY_L, ec="none", zorder=1))
draw_segs(cx_, [e for e, own in EDGE.items() if len(own) == 2], color="white", lw=0.6, zorder=1.3)
draw_segs(cx_, outline(zi), color=TEAL, lw=1.1, zorder=1.6)
KC = CW / (2 * half)                                             # 放大图每公里的毫米数
for _, r in links.iterrows():
    a, b = sid.index(r["驻点"]), sid.index(r["服务站点"])
    if a in zi and b in zi:
        cx_.annotate("", xy=(px[b], py[b]), xytext=(px[a], py[a]), zorder=3,
                     arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.0, mutation_scale=6.5, shrinkA=4.2,
                                     shrinkB=5.6 if us[b] > 0 else 3.4))
        f = 0.56
        lx_, ly_ = px[a] * (1 - f) + px[b] * f, py[a] * (1 - f) + py[b] * f
        seg = np.hypot(px[b] - px[a], py[b] - py[a])
        if seg * KC < 11:                                        # 箭头太短：数字移到箭头旁边，放在离其他站点较远的一侧
            ux, uy = -(py[b] - py[a]) / seg, (px[b] - px[a]) / seg
            side = max((1, -1), key=lambda sg: min(np.hypot(lx_ + sg * ux * 2.6 / KC - px[k], ly_ + sg * uy * 2.6 / KC - py[k])
                                                   for k in zi))
            lx_, ly_ = lx_ + side * ux * 2.6 / KC, ly_ + side * uy * 2.6 / KC
        cx_.text(lx_, ly_, f"{r['跨站任务量']:.0f}", fontsize=5.8, color=TEAL, ha="center", va="center", zorder=4,
                 fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))
SQC = 2.6 / KC
CLAB = {"S002": "left", "S005": "right", "S012": "right", "S018": "left", "S024": "left"}     # 文字在标记的哪一侧
for i in zi:
    s = sid[i]
    if us[i] > 0:
        squares(cx_, px[i], py[i], unit_cols(XS[i]), SQC, 0.02, z=5)
    else:
        cx_.plot(px[i], py[i], marker="o", ms=4.0, mfc="white", mec=TEAL, mew=0.9, zorder=5)
    ha = CLAB.get(s, "left")
    off = (SQC / 2 if us[i] > 0 else 0.7 / KC) + 0.75 / KC
    cx_.text(px[i] + (off if ha == "left" else -off), py[i], f"{s[2:]} {SCENE_SHORT[S.at[s, '场景']]}\n{need[i]:.0f} 单/日", fontsize=5.6,
             color=INK, ha=ha, va="center", zorder=6, linespacing=1.12)
frame(cx_, ticks=False)
zu0, zu1 = int(units[zi].sum()), int(us[zi].sum())
cx_.text(0.035, 0.045, f"{zone[zi[0]]}共享组\n{zu0} 台 → {zu1} 台", transform=cx_.transAxes, fontsize=6.3, color=INK, ha="left",
         va="bottom", linespacing=1.25, **EMPH)
bx.add_patch(Rectangle((zx - half, zy - half), 2 * half, 2 * half, fc="none", ec=INK, lw=0.6, zorder=8))
for (xa, ya), cb in [((zx - half, zy - half), (0, 1)), ((zx + half, zy - half), (1, 1))]:
    fig.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=bx.transData, xyB=cb, coordsB=cx_.transAxes, color=INK2, lw=0.4,
                                   zorder=10))
BOT = (AY0 + CW + 1.6) / Hmm
fig.text((BX0 - 5.8) / Wmm, BOT, "(c)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)

# ============================== (d) 调拨成本的盈亏平衡 ==============================
DX0 = BX0 + CW + 12.5
dx_ = fig.add_axes(mm(DX0, AY0 + 6.3, Wmm - DX0 - 1.2, CW - 8.3))
dx_.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0); dx_.set_axisbelow(True)
ref_r = shr["基准情形"]["半径_km"]
for rad, d in scan.groupby("半径"):
    main = abs(rad - ref_r) < 1e-9
    dx_.plot(d["线路年成本"], d["净现值增益"], color=TEAL if main else INK3, lw=1.2 if main else 0.9,
             ls="-" if main else (0, (3, 1.6)), marker="o", ms=2.5 if main else 0, mfc="white", mew=0.8, zorder=3 if main else 2,
             clip_on=False)
    if main:
        dx_.text(4.3, float(np.interp(3.0, d["线路年成本"], d["净现值增益"])) + 55, f"半径 {rad:.1f} km", fontsize=5.7, color=TEAL,
                 ha="left", va="center")
    else:
        dx_.text(0.5, 105, f"半径 {rad:.1f} km", fontsize=5.7, color=INK2, ha="left", va="center")
d = scan[np.isclose(scan["半径"], ref_r)]
r0 = d[d["线路年成本"] == 0].iloc[0]
dx_.text(0.9, r0["净现值增益"] + 25, f"{int(r0['台数'])} 台", fontsize=5.7, color=INK, ha="left", va="center")
c_off = float(d.loc[d["共享线路数"] == 0, "线路年成本"].min())
dx_.plot(c_off, 0, marker="o", ms=3.6, mfc=ACCENT, mec=ACCENT, zorder=5, clip_on=False)
dx_.annotate(f"{c_off:.0f} 万元/年起\n不再共享，\n方案 N 最优", xy=(c_off, 0), xytext=(18.9, 505), fontsize=5.7, color=ACCENT,
             ha="right", va="center", linespacing=1.15, arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.5, shrinkA=1, shrinkB=2.5))
dx_.set_xlim(-0.8, 18.8); dx_.set_ylim(0, 960)
dx_.set_xticks([0, 6, 12, 18]); dx_.set_yticks([0, 300, 600, 900])
dx_.tick_params(labelsize=6.2, length=2.2, pad=1.5)
dx_.set_xlabel("每条线路的年调拨成本/万元", fontsize=6.2, labelpad=1.5)
dx_.set_ylabel("净现值增益/万元", fontsize=6.2, labelpad=1.5)
fig.text((DX0 - 11.3) / Wmm, BOT, "(d)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)

save(fig, "fig_q3_deploy")
