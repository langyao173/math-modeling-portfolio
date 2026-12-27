# -*- coding: utf-8 -*-
"""图：滚动采购方案。
(a) 情景树：带宽与节点的到达概率成正比；一个方格代表一台设备，画在购置它的节点上，颜色为所在站点的危险等级；
    圆内数字为该节点购置后的累计台数。
(b)—(d) 与九个情景逐行对齐的三栏：四种策略的期末台数、期末任务覆盖率、与完全信息最优解的净现值差距；
    末行为按情景概率加权的期望值，其中随机规划的期望差距就是完全信息价值（EVPI）。"""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Polygon, Rectangle

from common import RES, SCENES
from figstyle import ACCENT, EMPH, HAZ_COLOR, INK, INK2, INK3, SCENE_SHORT, save

nd = pd.read_csv(os.path.join(RES, "q4_sp_nodes.csv"), encoding="utf-8-sig").set_index("节点")
pl = pd.read_csv(os.path.join(RES, "q4_sp_plan.csv"), encoding="utf-8-sig")
sc = pd.read_csv(os.path.join(RES, "q4_sp_scenarios.csv"), encoding="utf-8-sig")
with open(os.path.join(RES, "q4_sp_summary.json"), encoding="utf-8") as f:
    summ = json.load(f)                                           # 只用来核对图中的期望值

# ---------- 版面（单位 mm，按版心宽 160 mm 原大出图） ----------
W, H = 160.0, 80.8
PT = 72 / 25.4                                   # 1 mm 对应的磅数
LEG_Y, HEAD_Y = H - 2.6, H - 7.6                 # 图例行、表头行
TOP, PITCH = H - 10.4, 5.9                       # 情景行的上沿与行距
BOT = TOP - 9 * PITCH                            # 九个情景行的下沿
SUM_Y, AX_BOT = BOT - 3.0, BOT - 6.0             # 期望值行的中线与下沿
XS, SQ, DX = 7.0, 1.7, 2.0                       # 根节点方格的起点、方格边长、方格间距
RB = 1.8                                         # 节点圆的半径
XB = XS + 8 * DX + 0.2 + RB                      # 根节点圆的圆心
XM0, XM1, XL = 35.0, 49.2, 59.5                  # 2028 年节点的起点与节点圆的圆心、2029 年节点的位置
XC1, XC2 = 82.3, 85.0                            # “任务量”“概率”两列
TRK = {"b": (96.0, 13.0), "c": (113.0, 16.0), "d": (136.8, 21.8)}     # 三栏的左边界与宽度
BAND = 4.4                                       # 概率为 1 时的带宽
RIB, ROWBG, GRID = "#aab3bf", "#f5f3ef", "#e3e3e3"
SQ_EDGE, RING, NOTE = "#6f4f3d", "#7c8693", "#707070"

fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
rend = fig.canvas.get_renderer()

xi, par = nd["任务量系数"], nd["父节点"].astype(int)
kids = lambda n: sorted(nd.index[par == n], key=lambda m: -xi[m])                 # 子节点按任务量由高到低
mids = kids(0)                                                    # 2028 年的三个节点
leaves = [m for n in mids for m in kids(n)]                       # 2029 年的九个情景，自上而下任务量由高到低
row_y = {m: TOP - PITCH * (k + 0.5) for k, m in enumerate(leaves)}
node_y = {n: row_y[kids(n)[1]] for n in mids}                     # 2028 年节点与其居中的子节点平齐
YC = node_y[mids[1]]                                              # 根节点的纵坐标
path = {m: "→".join(f"{xi[k]:.1f}" for k in (0, par[m], m)) for m in leaves}      # 与结果文件中“任务量路径”的写法一致


def txt(x, y, s, size=6.6, color=INK2, ha="left", va="center_baseline", **kw):
    """写一段文字，返回其右端的横坐标（mm）。"""
    t = ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)
    bb = t.get_window_extent(rend)
    return ax.transData.inverted().transform((bb.x1, bb.y0))[0]


def width(s, size=6.6, **kw):
    """一段文字的宽度（mm）。"""
    t = ax.text(0, 0, s, fontsize=size, **kw)
    w = t.get_window_extent(rend).width / fig.dpi * 25.4
    t.remove()
    return w


def square(x, y, haz, hollow=False):
    """以 (x, y) 为左边中点画一个设备方格。"""
    if hollow:
        ax.add_patch(Rectangle((x, y - SQ / 2), SQ, SQ, fc="white", ec="#b4a297", lw=0.55, ls=(0, (1.6, 1.2)), zorder=5))
    else:
        ax.add_patch(Rectangle((x, y - SQ / 2), SQ, SQ, fc=HAZ_COLOR[haz], ec=SQ_EDGE, lw=0.35, zorder=5))


def badge(x, y, n):
    """节点圆：圆内为该节点购置后的累计台数。"""
    ax.add_patch(Circle((x, y), RB, fc="white", ec=INK2, lw=0.75, zorder=7))
    ax.text(x, y - 0.03, n, fontsize=6.4, color=INK, ha="center", va="center_baseline", fontweight="bold", zorder=8)


def ribbon(x0, y0, x1, y1, p, x2=None):
    """从 (x0, y0) 到 (x1, y1) 的概率带（三次贝塞尔曲线，两端水平），可再水平延伸到 x2。"""
    t = np.linspace(0, 1, 60)
    xm = (x0 + x1) / 2
    bx = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * xm + 3 * (1 - t) * t ** 2 * xm + t ** 3 * x1
    by = (1 - t) ** 3 * y0 + 3 * (1 - t) ** 2 * t * y0 + 3 * (1 - t) * t ** 2 * y1 + t ** 3 * y1
    if x2 is not None:
        bx, by = np.r_[bx, x2], np.r_[by, y1]
    ax.plot(bx, by, color=RIB, lw=p * BAND * PT, solid_capstyle="butt", solid_joinstyle="round", zorder=2)


def stack(yc, total, parts):
    """把总宽为 total 的带自上而下按 parts 的比例切开，返回各子带的中线位置。"""
    out, top = [], yc + total * BAND / 2
    for p in parts:
        out.append(top - p * BAND / 2); top -= p * BAND
    return out


def groups(n):
    """节点 n 的购置清单：[(场景简称, [危险等级, ...]), ...]，科普教育排在最前，其余按场景次序。"""
    d = pl[pl["节点"] == n]
    out = []
    for s in ["科普教育"] + [s for s in SCENES if s != "科普教育"]:
        g = d[d["场景"] == s]
        if len(g):
            out.append((SCENE_SHORT[s], sorted(sum([[h] * int(k) for h, k in zip(g["危险等级"], g["台数"])], []), reverse=True)))
    return out


# ---------- 行底色与表线：同一个 2028 年节点下的三个情景为一组 ----------
XT = XL - 1.0
for n in (mids[0], mids[2]):
    ax.add_patch(Rectangle((XT, row_y[kids(n)[2]] - PITCH / 2), W - XT, 3 * PITCH, fc=ROWBG, ec="none", zorder=0))
ax.plot([0.4, W], [TOP, TOP], color=INK, lw=0.7, zorder=1)
ax.plot([0.4, W], [BOT, BOT], color=INK, lw=0.5, zorder=1)
ax.plot([0.4, TRK["b"][0] - 3.2], [AX_BOT, AX_BOT], color=INK, lw=0.7, zorder=1)

# ---------- (a) 情景树 ----------
# 根节点：首批购置的设备按场景分行排列
root = pl[pl["节点"] == 0]
for r, s in enumerate(SCENES):
    y = YC + (3 - r) * 2.5
    txt(XS - 0.9, y, SCENE_SHORT[s], 6.3, ha="right")
    g = root[root["场景"] == s]
    hz = sorted(sum([[h] * int(k) for h, k in zip(g["危险等级"], g["台数"])], []), reverse=True)
    for k, h in enumerate(hz):
        square(XS + k * DX, y, h)
    if not hz:                                                     # 首批未购的场景：虚线方格为 2028 年各节点都要补购的台数
        later = [int(pl[(pl["节点"] == m) & (pl["场景"] == s)]["台数"].sum()) for m in mids]
        assert len(set(later)) == 1
        for k in range(later[0]):
            square(XS + k * DX, y, None, hollow=True)
        txt(XS + later[0] * DX + 0.3, y, "2028 年购置", 6.0, NOTE)
r0 = nd.loc[0]
x = txt(XS - 5.4, YC + 12.9, f"{int(r0['当年增购'])}", 13, ACCENT, fontweight="bold")
x = txt(x + 0.5, YC + 12.7, "台", 8.5, ACCENT, **EMPH)
txt(x + 1.6, YC + 14.3, f"{root['站点'].nunique()} 个站点", 6.5)
txt(x + 1.6, YC + 11.4, f"支出 {r0['当年支出']:.0f} 万元", 6.5)
assert set(pl.loc[pl["危险等级"].isin(["R4", "R5"]), "节点"]) == {0}      # 高危站点只在首批购置
txt(XS - 5.4, YC - 11.2, "R4、R5 站点全部到位", 6.0, NOTE)
# 三条概率带与 2028 年节点
for n, y0 in zip(mids, stack(YC, 1.0, [nd.loc[n, "到达概率"] for n in mids])):
    r, y = nd.loc[n], node_y[n]
    ribbon(XB, y0, XM0, y, r["到达概率"], x2=XM1)
    x = XM0 + 0.7
    for tag, hz in groups(n):
        for k, h in enumerate(hz):
            square(x + k * DX, y, h)
        txt(x + (len(hz) * DX - (DX - SQ)) / 2, y - 1.75, tag, 6.2, ha="center", va="top")
        x += len(hz) * DX + 0.7
    txt(XM0 + 0.6, y + 1.7, f"×{r['任务量系数']:.1f}", 7.4, INK, va="bottom", fontweight="bold")
    txt(XM1 + RB, y + 1.8, f"概率 {r['到达概率']:g}", 6.2, ha="right", va="bottom")
    for m, yk in zip(kids(n), stack(y, r["到达概率"], [nd.loc[m, "到达概率"] for m in kids(n)])):
        ribbon(XM1, yk, XL, row_y[m], nd.loc[m, "到达概率"])
    badge(XM1, y, f"{int(r['累计台数'])}")
badge(XB, YC, f"{int(r0['累计台数'])}")
# 2029 年的九个情景
for m in leaves:
    r, y = nd.loc[m], row_y[m]
    g = groups(m)
    x = XL + 0.3
    if not g:
        ax.plot([XL + 0.95], [y], marker="o", ms=3.4, mfc="white", mec=RING, mew=0.7, zorder=5)
    for tag, hz in g:
        for k, h in enumerate(hz):
            square(x + k * DX, y, h)
        x += len(hz) * DX
    if g:
        txt(x + 0.3, y, "·".join(t for t, _ in g), 6.2)
    txt(XC1, y, f"×{r['任务量系数']:.1f}", 7.0, INK, ha="right")
    txt(XC2, y, f"{r['到达概率']:g}", 6.8)
e_buy = [float(nd.loc[nd["年份"] == yr, "到达概率"] @ nd.loc[nd["年份"] == yr, "当年增购"]) for yr in (2027, 2028, 2029)]
e_pay = [float(nd.loc[nd["年份"] == yr, "到达概率"] @ nd.loc[nd["年份"] == yr, "当年支出"]) for yr in (2027, 2028, 2029)]
assert abs(sum(e_buy) - summ["策略比较"]["随机规划"]["期望2029台数"]) < 1e-3
assert abs(sum(e_pay) - summ["策略比较"]["随机规划"]["期望三年支出"]) < 1e-2
txt(0.4, SUM_Y, "期望值", 7.2, INK, **EMPH)
for x, b, c, k in zip((XS + 5.2, XM0 + 0.6, XL + 0.3), e_buy, e_pay, range(3)):
    txt(x, SUM_Y, f"{b:.{k}f} 台，{c:.0f} 万元", 6.8, INK)
txt(XC2, SUM_Y, "1", 6.8)
# 表头
for x, t, ha in [(XS - 0.2, "2027 年首批", "left"), (XM0 + 0.6, "2028 年补购", "left"), (XL + 0.3, "2029 年补购", "left"),
                 (XC1 + 0.2, "任务量", "right"), (XC2 - 0.2, "概率", "left")]:
    txt(x, HEAD_Y, t, 7.4, INK, ha=ha, **EMPH)
ax.text(0.2, HEAD_Y, "(a)", fontsize=10, fontweight="bold", va="center_baseline", ha="left", color=INK)

# ---------- (b)—(d) 四种策略逐情景的结果 ----------
STY = [("确定性滚动", "D", "white", "#2b2b2b", 26, 0.7, 3), ("预留裕度", "^", "white", INK3, 18, 0.75, 4),
       ("一次到位", "o", "white", INK2, 17, 0.75, 5), ("随机规划", "o", ACCENT, ACCENT, 9.5, 0.4, 6)]
LEGEND = ["随机规划", "确定性滚动", "一次到位", "预留裕度"]
val = {}
for s, *_ in STY:
    d = sc[sc["策略"] == s].set_index("任务量路径")
    val[s] = {"b": [d.loc[path[n], "2029台数"] for n in leaves], "c": [100 * d.loc[path[n], "2029覆盖率"] for n in leaves],
              "d": [d.loc[path[n], "与完全信息最优解的差距"] for n in leaves]}
prob = np.array([nd.loc[n, "到达概率"] for n in leaves])
mean = {s: {k: float(prob @ np.array(v)) for k, v in val[s].items()} for s in val}
assert abs(mean["随机规划"]["d"] - summ["完全信息价值_EVPI"]) < 1e-3
assert all(abs(mean[s]["d"] - summ["策略比较"][s]["期望值与完全信息解的差距"]) < 1e-2 for s in val)
step = xi[mids[0]] - xi[0]
p_up, p_flat, p_down = (nd.loc[n, "到达概率"] for n in mids)
txt(0.4, AX_BOT - 3.6, f"任务量系数每年上行 {step:.1f}、持平、下行 {step:.1f} 的概率分别为 {p_up:.2f}、{p_flat:.2f}、{p_down:.2f}；", 6.0, NOTE)
txt(0.4, AX_BOT - 6.6, f"期望值按到达概率加权：左侧为各年购置台数与支出，(d) 中红色的 {mean['随机规划']['d']:.1f} 万元即完全信息价值。", 6.0, NOTE)
SPEC = {"b": ((35.2, 41.8), [36, 38, 40], "期末台数 / 台"), "c": ((89.6, 98.9), [90, 94, 98], "期末覆盖率 / %"),
        "d": ((-9, 252), [0, 100, 200], "与完全信息最优解的\n净现值差距 / 万元")}
ys = [row_y[n] for n in leaves] + [SUM_Y]
for key, (x0, wd) in TRK.items():
    lim, ticks, lab = SPEC[key]
    a = fig.add_axes([x0 / W, AX_BOT / H, wd / W, (TOP - AX_BOT) / H])
    a.set_facecolor("none"); a.set_xlim(*lim); a.set_ylim(AX_BOT, TOP)
    for sp in ("left", "top", "right"):
        a.spines[sp].set_visible(False)
    a.set_yticks([]); a.set_xticks(ticks); a.tick_params(axis="x", labelsize=6.8, length=2.4, pad=1.5)
    for t in ticks:
        a.plot([t, t], [AX_BOT, TOP], color=GRID, lw=0.6, zorder=0)
    a.set_xlabel(lab, fontsize=7.0, labelpad=1.6, linespacing=1.25)
    for s, mk, fc, ec, sz, lw, zo in STY:
        v = val[s][key] + [mean[s][key]]
        if key == "b" and len(set(val[s]["b"])) == 1:            # 台数固定的策略画成竖线，线端为其符号
            a.plot([v[0], v[0]], [AX_BOT, TOP + 1.9], color=ec, lw=0.8, ls="-" if s == "一次到位" else (0, (2.2, 1.6)), zorder=1, clip_on=False)
            a.scatter([v[0]], [TOP + 1.9], marker=mk, s=sz, fc=fc, ec=ec, lw=lw, zorder=zo, clip_on=False)
            continue
        a.scatter(v, ys, marker=mk, s=sz, fc=fc, ec=ec, lw=lw, zorder=zo, clip_on=False)
    if key != "b":
        for k, y in enumerate(ys):
            v = [(val[s][key] + [mean[s][key]])[k] for s in val]
            a.plot([min(v), max(v)], [y, y], color="#c4c4c4", lw=0.7, zorder=2)
    fig.text((x0 - (3.4 if key != "d" else 8.6)) / W, HEAD_Y / H, f"({key})", fontsize=10, fontweight="bold", va="center_baseline", ha="left", color=INK)
# (d) 左侧的数字：随机规划的差距；其期望值即完全信息价值
xnum = TRK["d"][0] - 1.0
for k, y in enumerate(ys):
    v = (val["随机规划"]["d"] + [mean["随机规划"]["d"]])[k]
    txt(xnum, y, "0" if abs(v) < 0.05 else f"{v:.1f}", 6.6, ACCENT, ha="right", fontweight="bold" if y == SUM_Y else "normal")

# ---------- 图例 ----------
YL = LEG_Y + 0.05
x = txt(0.4, LEG_Y, "危险等级 R1") + 0.7
for h in HAZ_COLOR:
    square(x, YL, h); x += DX
x = txt(x + 0.3, LEG_Y, "R5（一格一台）") + 2.2
ax.add_patch(Circle((x + 1.3, YL), 1.3, fc="white", ec=INK2, lw=0.7, zorder=7))
ax.text(x + 1.3, YL - 0.03, "n", fontsize=6.0, color=INK, ha="center", va="center_baseline", style="italic", zorder=8)
x = txt(x + 3.2, LEG_Y, "累计台数") + 2.2
ax.plot([x + 0.9], [YL], marker="o", ms=3.4, mfc="white", mec=RING, mew=0.7)
x = txt(x + 2.4, LEG_Y, "不增购") + 2.2
ax.add_patch(Polygon([(x, YL - 1.0), (x, YL + 1.0), (x + 5.0, YL + 0.18), (x + 5.0, YL - 0.18)], closed=True, fc=RIB, ec="none"))
txt(x + 5.8, LEG_Y, "带宽 ∝ 到达概率")
x = W - 0.6 - sum(3.1 + width(s) for s in LEGEND) - 2.6 * (len(LEGEND) - 1)
for s in LEGEND:
    _, mk, fc, ec, sz, lw, zo = [z for z in STY if z[0] == s][0]
    ax.scatter([x + 1.2], [YL], marker=mk, s=sz, fc=fc, ec=ec, lw=lw, zorder=6)
    x = txt(x + 3.1, LEG_Y, s) + 2.6

with mpl.rc_context({"savefig.bbox": "standard"}):               # 按画布原大输出，使图在论文中的版面尺寸固定
    save(fig, "fig_q4_tree")
print(pd.DataFrame(mean).round(2).to_string())
