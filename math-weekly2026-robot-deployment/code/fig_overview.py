# -*- coding: utf-8 -*-
"""图：全文技术路线。数据审计层 + 四个问题各自的“输入—模型方法—产出”流程 + 问题之间的数据流。
图中的数字全部取自 results/ 下的结果文件。"""
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

from common import RES
from figstyle import ACCENT, EMPH, INK, INK2, W_FULL, save

J = lambda f: json.load(open(os.path.join(RES, f), encoding="utf-8"))
q1s, q1c, q2, q3, q3x = J("q1_supply_summary.json"), J("q1_cluster_summary.json"), J("q2_summary.json"), J("q3_summary.json"), J("q3_extra.json")
q4, sp = J("q4_sens_summary.json"), J("q4_sp_summary.json")

W, H = 160.0, 169.0                        # 画布按毫米布置
fig = plt.figure(figsize=(W_FULL, W_FULL * H / W))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

# 各面板的主色、浅底色与中间色
HUE = {"D": ("#56657a", "#eef1f5", "#cdd5e0"), "1": ("#2f6db5", "#edf3fa", "#bcd3ee"), "2": ("#7a57a8", "#f3eff8", "#d5c8e8"),
       "3": ("#2f8a5f", "#ecf5f0", "#bcdfcc"), "4": ("#c4622d", "#fbf0e9", "#f1cbb2")}
MM = 0.3528                                # 1 pt 对应的毫米数


def rbox(x, y, w, h, fc, ec="none", lw=0.6, ls="-", r=0.9, z=2):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                                zorder=z, joinstyle="round"))


def text(x, y, s, fs=6.6, c=INK, bold=False, ha="center", va="center", z=5, **kw):
    """普通文本。含公式的中文串须分段：公式段由 mathtext 排，中文段由宋体/黑体排，各段沿同一基线依次摆放。"""
    fam = EMPH if bold else {}
    if "$" not in s or "rotation" in kw or not re.search(r"[\u2e80-\uffff]", re.sub(r"\$[^$]*\$", "", s)):
        return ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, zorder=z, **fam, **kw)
    rd = fig.canvas.get_renderer()
    gap = 0.26 * fs * MM
    segs = []
    for p in (q for q in re.split(r"(\$[^$]*\$)", s) if q):
        math = p.startswith("$")
        lead, trail = len(p) - len(p.lstrip(" ")), len(p) - len(p.rstrip(" "))
        t = ax.text(0, 0, p.strip(" "), fontsize=fs, color=c, ha="left", va="baseline", zorder=z, **({} if math else fam))
        segs.append((t, lead * gap, t.get_window_extent(rd).width / fig.dpi * 25.4, trail * gap))
    total = sum(a + w_ + b for _, a, w_, b in segs)
    xx = x - total / 2 if ha == "center" else x
    yb = y - 0.345 * fs * MM
    for t, a, w_, b in segs:
        t.set_position((xx + a, yb)); xx += a + w_ + b
    return segs[0][0]


def node(x, y, w, h, title, lines=(), kind="mid", hue="1", fs=6.6, tfs=None, align="center", pad=1.4):
    """一个方框：title 为方法或数据名（黑体），lines 为补充说明（宋体）。kind: in 输入 / mid 模型方法 / out 产出 / key 关键产出 / chk 检验。"""
    main, tint, mid = HUE[hue]
    if kind == "in":
        rbox(x, y, w, h, "white", main, 0.55)
        tc, dc = INK, INK2
    elif kind == "mid":
        rbox(x, y, w, h, mid)
        tc, dc = INK, "#333333"
    elif kind == "out":
        rbox(x, y, w, h, main)
        tc, dc = "white", "white"
    elif kind == "key":
        rbox(x, y, w, h, ACCENT)
        tc, dc = "white", "white"
    else:
        rbox(x, y, w, h, "white", main, 0.6, (0, (1.2, 1.4)))
        tc, dc = main, INK2
    tfs = tfs or fs + 0.5
    rows = ([(title, tfs, tc, True)] if title else []) + [(l, fs, dc, False) for l in lines]
    hs = [f * MM * (1.82 if re.search(r"\\(sum|prod|sqrt)", t_) else 1.34) for t_, f, _, _ in rows]   # 含求和号、根号的行加高
    yy = y + h / 2 + sum(hs) / 2
    xx, ha = (x + w / 2, "center") if align == "center" else (x + pad, "left")
    for (s, f, c, b), hh in zip(rows, hs):
        text(xx, yy - hh / 2, s, fs=f, c=c, bold=b, ha=ha)
        yy -= hh
    return (x, y, w, h)


def head(x, y, d, c, s=1.25):
    """箭头：d 为方向（'u','d','l','r'）。"""
    dx, dy = {"u": (0, 1), "d": (0, -1), "l": (-1, 0), "r": (1, 0)}[d]
    px, py = -dy, dx
    ax.add_patch(Polygon([[x, y], [x - dx * s * 1.5 + px * s * 0.62, y - dy * s * 1.5 + py * s * 0.62],
                          [x - dx * s * 1.5 - px * s * 0.62, y - dy * s * 1.5 - py * s * 0.62]], closed=True, fc=c, ec="none", zorder=6))


def flow(pts, c="#4a4a4a", lw=0.75, dash=False, hd=True, s=1.15):
    """沿折线画一条带箭头的流向线。"""
    pts = [tuple(p) for p in pts]
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    d = "r" if x1 > x0 else "l" if x1 < x0 else "u" if y1 > y0 else "d"
    if hd:                                    # 线段在箭头根部收住，避免线头戳出箭尖
        cut = {"r": (-s * 1.2, 0), "l": (s * 1.2, 0), "u": (0, -s * 1.2), "d": (0, s * 1.2)}[d]
        draw = pts[:-1] + [(x1 + cut[0], y1 + cut[1])]
    else:
        draw = pts
    ax.plot([p[0] for p in draw], [p[1] for p in draw], color=c, lw=lw, ls=(0, (3.2, 2.0)) if dash else "-", zorder=4,
            solid_capstyle="butt", dash_capstyle="butt", solid_joinstyle="miter")
    if hd:
        head(x1, y1, d, c, s)


def down(a, b, c="#4a4a4a"):
    """上框底边中点 -> 下框顶边中点。"""
    xa = a[0] + a[2] / 2
    flow([(xa, a[1]), (xa, b[1] + b[3])], c)


def panel(x, y, w, h, hue, tag, title, emph):
    main, tint, _ = HUE[hue]
    rbox(x, y, w, h, tint, main, 0.8, (0, (4.2, 2.2)), r=1.6, z=1)
    rbox(x + 2.2, y + h - 6.3, 12.6, 4.5, main, r=0.8, z=3)
    text(x + 8.5, y + h - 4.05, tag, fs=7.6, c="white", bold=True)
    t = text(x + 16.6, y + h - 4.05, title, fs=7.9, c=INK, bold=True, ha="left")
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(ax.transData.inverted())
    text(bb.x1 + 0.3, y + h - 4.05, emph, fs=7.9, c=main, bold=True, ha="left")


# ============================ 版面 ============================
GX0, GX1 = 77.6, 82.4                       # 中缝
PW = GX0
Y2, H2 = 7.0, 70.0                           # 下排面板
Y1, H1 = 85.0, 61.5                          # 上排面板
YD, HD = 150.5, 16.5                         # 数据层
DK = "#1c1c1c"                               # 问题之间数据流的线色

# ---------------------------- 数据层 ----------------------------
main, tint, mid = HUE["D"]
rbox(0, YD, W, HD, tint, main, 0.8, (0, (4.2, 2.2)), r=1.6, z=1)
rbox(1.8, YD + 2.0, 6.2, HD - 4.0, main, r=0.8, z=3)
text(4.9, YD + HD / 2, "数\n据\n层", fs=7.4, c="white", bold=True, linespacing=1.12)
chips = [("附件 1　产品库", "48 款 × 18 个字段"), ("附件 2　站点需求", "36 站 × 20 个字段"),
         ("附件 3　适配矩阵", "36 × 48 ＋ 合规规则"), ("附件 4　政策参数", "预算 · 补贴 · 降价")]
cw = 23.6
for k, (a, b) in enumerate(chips):
    node(10.2 + k * (cw + 1.9), YD + 3.3, cw, HD - 6.6, a, [b], "in", "D", fs=6.3, tfs=6.7)
xe = 10.2 + 4 * (cw + 1.9) - 1.9
flow([(xe, YD + HD / 2), (xe + 4.6, YD + HD / 2)])
node(xe + 4.6, YD + 2.2, W - 2.4 - (xe + 4.6), HD - 4.4, "数据审计",
     ["附件 2 八个数值列表头含义的核对与校正", f"“$-1$”标注规则逐格复现 {q1s['组合总数']}/{q1s['组合总数']}",
      "三组键咬合 · 四项自洽性核对"], "mid", "D", fs=6.3, tfs=6.9)
for xc in (PW / 2, GX1 + PW / 2):
    flow([(xc, YD), (xc, Y1 + H1)], main, lw=0.9, s=1.3)

# ---------------------------- 问题一 ----------------------------
panel(0, Y1, PW, H1, "1", "问题一", "供需画像：", "谁能进哪个站点")
xl, wl, xr, wr = 2.6, 33.0, 39.6, 35.4
top = Y1 + H1 - 8.4
cl = q1c["簇规模"]
a1 = node(xl, top - 5.4, wl, 5.4, "", ["48 款产品 × 12 项指标"], "in", "1")
a2 = node(xl, top - 14.9, wl, 7.2, "两因子方差分解", ["机型 × 档位，$\\eta^2$"], "mid", "1")
a3 = node(xl, top - 24.4, wl, 7.2, "K-means ＋ Ward 聚类", ["$k=3$，两法划分完全一致"], "mid", "1")
a4 = node(xl, top - 33.9, wl, 7.2, "特征价格回归", ["$\\ln p_j=\\alpha_{m(j)}+\\beta A_j$"], "mid", "1")
a5 = node(xl, top - 44.6, wl, 8.4, f"旗舰 {cl['旗舰型']} · 主力 {cl['性价比主力']} · 特种 {cl['特种专用']}",
          [f"能力指数每 +10 分，单价 +{q1c['能力弹性回归']['每10分能力指数的价格涨幅'] * 100:.1f}%"], "out", "1", fs=6.2, tfs=6.7)
for p, q in ((a1, a2), (a2, a3), (a3, a4), (a4, a5)):
    down(p, q)
b1 = node(xr, top - 5.4, wr, 5.4, "", [f"36 站 × 48 款 = {q1s['组合总数']} 个组合"], "in", "1")
b2 = node(xr, top - 17.6, wr, 9.9, "", [], "mid", "1")
text(xr + 1.6, top - 10.4, "十道准入关卡", fs=7.1, bold=True, ha="left")
text(xr + 1.6, top - 13.3, "4 类硬约束", fs=6.3, ha="left", c="#333333")
text(xr + 1.6, top - 15.8, "＋ 6 项站点门槛", fs=6.3, ha="left", c="#333333")
# 漏斗示意：三层梯形，宽度与组合数的平方根成正比
fx, fw = xr + 27.2, 14.2
vals = [q1s["组合总数"], q1s["矩阵可行组合"], q1s["最终准入组合"]]
wd = [fw * np.sqrt(v / vals[0]) for v in vals] + [fw * np.sqrt(vals[-1] / vals[0]) * 0.86]
for k in range(3):
    yt, yb = top - 8.5 - 2.75 * k, top - 8.5 - 2.75 * (k + 1) + 0.35
    ax.add_patch(Polygon([[fx - wd[k] / 2, yt], [fx + wd[k] / 2, yt], [fx + wd[k + 1] / 2, yb], [fx - wd[k + 1] / 2, yb]],
                         closed=True, fc=["#8fb4df", "#5a8fcb", HUE["1"][0]][k], ec="white", lw=0.4, zorder=3))
    text(fx, (yt + yb) / 2 - 0.05, str(vals[k]), fs=5.6, c="white" if k else INK, bold=True)
b3 = node(xr, top - 27.0, wr, 7.0, "准入矩阵 $a_{ij}$",
          [f"{q1s['最终准入组合']} 个组合 · {q1s['准入产品数']} 款产品 · {36 - len(q1s['零准入站点'])} 个站点"], "out", "1", fs=6.2, tfs=6.9)
b4 = node(xr, top - 36.1, wr, 6.8, "有效缺口强度", ["$G_g$ = 场景任务量 / 准入机型数"], "mid", "1", fs=6.3)
b5 = node(xr, top - 44.6, wr, 6.2, "量化缺口清单", [f"{'、'.join(q1s['零准入站点'])} 硬缺口 {q1s['硬缺口任务']:.0f} 单/日"], "out", "1", fs=6.2, tfs=6.7)
for p, q in ((b1, b2), (b2, b3), (b3, b4), (b4, b5)):
    down(p, q)
rbox(xl, Y1 + 2.2, PW - 2 * xl, 5.6, "white", HUE["1"][0], 0.5, r=0.8)
text(PW / 2, Y1 + 5.0, r"$a_{ij}=\mathbf{1}\{s_{ij}\geq\theta_i\}\cdot\mathbf{1}\{\delta_j\leq\bar{\delta}_i\}\cdot\prod_{k}\mathbf{1}\{v_{jk}\geq b_{ik}\}$",
     fs=7.0)

# ---------------------------- 问题二 ----------------------------
X2 = GX1
panel(X2, Y1, PW, H1, "2", "问题二", "综合评价：", "哪些产品值得买")
x0, wf = X2 + 2.6, PW - 5.2
c1 = node(x0, top - 7.6, wf, 7.6, "", [], "in", "2")
text(x0 + 1.6, top - 3.8, "5 个准则\n17 项指标", fs=6.5, bold=True, ha="left", linespacing=1.2)
names = [("性能", 7, 4), ("经济", 3, 4), ("适配性", 3, 5), ("安全合规", 3, 6), ("成熟度", 1, 5)]
cx, unit = x0 + 16.6, (wf - 16.6 - 1.3 - 4 * 0.9) / 24
for nm, n, u in names:
    w_ = unit * u
    hl = nm == "适配性"                                   # 适配性准则由问题一的准入矩阵构造，用问题一的颜色标出
    rbox(cx, top - 6.3, w_, 5.0, HUE["1"][2] if hl else HUE["2"][2], HUE["1"][0] if hl else "none", 0.7, r=0.7, z=3)
    text(cx + w_ / 2, top - 3.8, f"{nm} {n}", fs=6.2)
    cx += w_ + 0.9
wl2 = 31.0
wr2 = wf - wl2 - 2.4
d1 = node(x0, top - 24.9, wl2, 13.9, "指标层：CRITIC 赋权", ["$C_k=\\sigma_k\\sum_{l}(1-\\rho_{kl})$", "在准则内按信息量归一"], "mid", "2", fs=6.3, tfs=6.8)
xr2 = x0 + wl2 + 2.4
hw = (wr2 - 1.6) / 2
e1 = node(xr2, top - 15.4, hw, 4.6, "", ["AHP 主观权重 $a$"], "mid", "2", fs=5.9)
e2 = node(xr2 + hw + 1.6, top - 15.4, hw, 4.6, "", ["CRITIC 客观权重 $b$"], "mid", "2", fs=5.9)
e3 = node(xr2, top - 24.9, wr2, 7.6, "准则层：最小相对熵组合", ["$w_k=\\sqrt{a_kb_k}\\,/\\sum_{l}\\sqrt{a_lb_l}$"], "mid", "2", fs=6.3, tfs=6.8)
flow([(x0 + wl2 / 2, top - 7.6), (x0 + wl2 / 2, top - 11.0)])
for e in (e1, e2):
    flow([(e[0] + e[2] / 2, top - 7.6), (e[0] + e[2] / 2, top - 10.8)])
    flow([(e[0] + e[2] / 2, e[1]), (e[0] + e[2] / 2, e3[1] + e3[3])])
text(xr2 + wr2 / 2, top - 16.35, f"CR = {q2['CR']:.3f}", fs=5.6, c=HUE["2"][0])
t1 = node(x0, top - 35.9, wf, 7.6, "TOPSIS 综合排序", ["全局权重 = 准则权重 × 准则内权重；贴近度 $S_j=d_j^-/(d_j^++d_j^-)$"], "mid", "2", fs=6.2)
flow([(d1[0] + d1[2] / 2, d1[1]), (d1[0] + d1[2] / 2, t1[1] + t1[3])])
flow([(e3[0] + e3[2] / 2, e3[1]), (e3[0] + e3[2] / 2, t1[1] + t1[3])])
comp = q2["前15机型构成"]
wo = 37.0
o2 = node(x0, Y1 + 2.4, wo, 11.4, "前 15 名选型短名单",
          [f"轮式双臂 {comp.get('轮式双臂', 0)} · 履带特种 {comp.get('履带特种', 0)}", f"四足 {comp.get('四足', 0)} · 轮式单臂 {comp.get('轮式单臂', 0)}"],
          "out", "2", fs=6.2, tfs=7.0)
k2 = node(x0 + wo + 2.6, Y1 + 2.4, wf - wo - 2.6, 11.4, "稳健性检验",
          ["单准则 ±50% · 随机扰动 2 万次", "单纯形均匀权重 · 三法对照", "逐一剔除产品的逆序检验"], "chk", "2", fs=5.9, tfs=6.5)
flow([(o2[0] + o2[2] / 2, t1[1]), (o2[0] + o2[2] / 2, o2[1] + o2[3])])
flow([(o2[0] + o2[2], o2[1] + o2[3] / 2), (k2[0], k2[1] + k2[3] / 2)], HUE["2"][0])

# ---------------------------- 问题三 ----------------------------
panel(0, Y2, PW, H2, "3", "问题三", "采购—分配：", "买多少、放在哪")
x0, wf = 2.6, PW - 5.2
t3 = Y2 + H2 - 8.4
m1 = node(x0, t3 - 11.4, wf, 11.4, "四目标整数规划（准入 · 台数上限 · 覆盖率下限 · 资金约束）",
          ["max $f_1$ 有效替代人力　　min $f_2$ 全周期成本", "min $f_3$ 场景覆盖率基尼系数　　max $f_4$ 危险度加权覆盖率"], "mid", "3", fs=6.1, tfs=6.7)
t3 -= 2.4
m2 = node(x0, t3 - 19.4, wf, 7.9, "", [], "mid", "3")
cfg, sp10 = q3["配置总数"], q3["搜索空间_log10"]
text(x0 + 1.6, t3 - 13.8, "站点配置枚举与等覆盖支配剪枝", fs=7.0, bold=True, ha="left")
text(x0 + 1.6, t3 - 16.9, f"{cfg['未剪枝']} → {cfg['剪枝后']} 个配置，搜索空间 $10^{{{sp10['未剪枝']:.1f}}}$ → $10^{{{sp10['剪枝后']:.1f}}}$", fs=6.1, ha="left",
     c="#333333")
gx = x0 + 49.2                               # 染色体示意：每个站点一个基因
for k, v in enumerate([1, 0, 3, 2, 1, 5, 2, 1]):
    ax.add_patch(Rectangle((gx + 2.75 * k, t3 - 16.2), 2.45, 2.9, fc="white", ec=HUE["3"][0], lw=0.5, zorder=3))
    text(gx + 2.75 * k + 1.22, t3 - 14.75, str(v), fs=5.4, c=HUE["3"][0])
text(gx + 11.0, t3 - 17.9, "每站一个基因 = 配置序号", fs=5.2, c=INK2)
down(m1, m2)
wc = (wf - 2 * 2.0) / 3
ex, hit = q3["精确层"], q3["合并与认证"]
L = [("精确层", "场景分块动态规划", ["$(f_1,f_2,f_4)$ 精确前沿", f"{ex['三目标精确前沿点数']} 个点，不足 1 s"]),
     ("进化层", "配置编码 NSGA-III", ["步长变异 · 下限修复", "外部档案 · 5 种机制对比"]),
     ("认证层", "Benson 效率检验", ["逐解给出四目标", "Pareto 最优性证书"])]
cols = []
for k, (tag, tt, ls) in enumerate(L):
    xx = x0 + k * (wc + 2.0)
    cols.append(node(xx, t3 - 36.6, wc, 14.6, "", [], "mid", "3"))
    rbox(xx + 1.0, t3 - 26.1, 9.8, 3.4, HUE["3"][0], r=0.6, z=3)
    text(xx + 5.9, t3 - 24.4, tag, fs=6.0, c="white", bold=True)
    text(xx + wc / 2, t3 - 28.6, tt, fs=6.6, bold=True)
    for i, l in enumerate(ls):
        text(xx + wc / 2, t3 - 31.5 - 2.55 * i, l, fs=5.9, c="#333333")
    flow([(xx + wc / 2, m2[1]), (xx + wc / 2, t3 - 22.0)])
for k in (0, 1):                             # 相邻两层之间互相校验
    xm_ = cols[k][0] + wc
    flow([(xm_ + 0.1, t3 - 29.4), (xm_ + 1.9, t3 - 29.4)], HUE["3"][0], lw=0.7, s=0.8)
    flow([(xm_ + 1.9, t3 - 30.9), (xm_ + 0.1, t3 - 30.9)], HUE["3"][0], lw=0.7, s=0.8)
o3 = node(x0, t3 - 47.2, wf, 8.0, "", [], "out", "3")
text(x0 + 1.8, t3 - 41.7, f"Pareto 前沿：{hit['最终规模']} 个带最优性证书的解", fs=6.8, c="white", bold=True, ha="left")
text(x0 + 1.8, t3 - 44.8, "代表方案 A · K · N · B ＋ 偏好情景与偏好相图", fs=6.1, c="white", ha="left")
for c in cols:
    flow([(c[0] + c[2] / 2, c[1]), (c[0] + c[2] / 2, o3[1] + o3[3])])
# 前沿示意（白底小图）：成本—效益平面上的一条前沿与推荐方案
px0, py0, pw_, ph_ = x0 + 51.6, t3 - 46.5, 19.4, 6.6
rbox(px0, py0, pw_, ph_, "white", r=0.6, z=3)
tt_ = np.linspace(0.04, 1, 13)
ax.scatter(px0 + 1.6 + (pw_ - 3.4) * tt_, py0 + 1.0 + (ph_ - 2.2) * tt_ ** 0.42, s=2.8, color=HUE["3"][0], lw=0, zorder=4)
ax.scatter([px0 + 1.6 + (pw_ - 3.4) * tt_[7]], [py0 + 1.0 + (ph_ - 2.2) * tt_[7] ** 0.42], s=24, marker="*", color=ACCENT, lw=0, zorder=5)
text(px0 + 1.6 + (pw_ - 3.4) * tt_[7] + 0.4, py0 + 1.0 + (ph_ - 2.2) * tt_[7] ** 0.42 - 1.75, "N", fs=5.6, c=ACCENT, bold=True)
text(px0 + pw_ - 1.2, py0 + 1.25, "成本 →", fs=4.8, c=INK2, ha="right")
rec = q3["推荐方案"]
n3_ = node(x0, Y2 + 2.4, wf, 7.6, f"推荐方案 N：{rec['站点数']} 站 {rec['台数']} 台 · 任务覆盖率 {rec['任务覆盖率'] * 100:.1f}% · 净现值 {rec['净现值']:.0f} 万元",
           ["净现值准则：$\\mathrm{NPV}=\\Phi\\,\\cdot$ 年节约人工成本 $-\\,f_2$ 取最大"], "key", "3", fs=6.1, tfs=6.8)
down(o3, n3_)

# ---------------------------- 问题四 ----------------------------
panel(X2, Y2, PW, H2, "4", "问题四", "时序与稳健：", "何时买、怎么调")
x0, wf = X2 + 2.6, PW - 5.2
t3 += 2.4
i4 = node(x0, t3 - 5.6, wf, 5.6, "", ["方案 N ＋ 2027—2029 年的单价、补贴与任务量路径"], "in", "4", fs=6.3)
wl4 = (wf - 2.4) / 2
xr4 = x0 + wl4 + 2.4
st_p, st_d, mc = q4["单价稳定区间"], q4["任务量稳定区间"], q4["随机情景"]
s1 = node(x0, t3 - 19.0, wl4, 10.8, "四类扰动 × 重优化", ["单价 ±15% · 技术降价", "补贴退坡 · 任务量 ±20%"], "mid", "4", fs=6.1, tfs=6.7)
s2 = node(x0, t3 - 28.8, wl4, 7.2, "稳定域扫描与后悔值", ["沿用方案 N 的代价"], "mid", "4", fs=6.1, tfs=6.7)
s3 = node(x0, t3 - 38.6, wl4, 7.2, "Sobol 全局灵敏度", [f"6 个参数 · {mc['情景数']} 个联合情景"], "mid", "4", fs=6.1, tfs=6.7)
s4 = node(x0, t3 - 49.9, wl4, 8.7, f"稳定域：单价 {st_p[0]:.2f}—{st_p[1]:.2f}", [f"任务量 {st_d[0]:.2f}—{st_d[1]:.2f}；后悔值 ≤ {mc['后悔值占比_最大'] * 100:.1f}%"],
          "out", "4", fs=6.0, tfs=6.4)
r1 = node(xr4, t3 - 15.4, wl4, 7.2, "购置时点分析", ["净价路径 $n_j(\\tau)$ · 等待的得失"], "mid", "4", fs=6.1, tfs=6.7)
r2 = node(xr4, t3 - 28.8, wl4, 10.8, "", [], "mid", "4")
text(xr4 + 1.5, t3 - 21.2, "多阶段随机规划", fs=6.7, bold=True, ha="left")
text(xr4 + 1.5, t3 - 24.1, "情景树 1—3—9", fs=6.1, ha="left", c="#333333")
text(xr4 + 1.5, t3 - 26.6, "节点 0-1 模型", fs=6.1, ha="left", c="#333333")
tx, ty = xr4 + 22.4, t3 - 23.4                 # 情景树示意
for a in (-1, 0, 1):
    ax.plot([tx, tx + 4.6], [ty, ty + 2.9 * a], color=HUE["4"][0], lw=0.55, zorder=3)
    for b in (-1, 0, 1):
        ax.plot([tx + 4.6, tx + 9.2], [ty + 2.9 * a, ty + 2.9 * a + 0.95 * b], color=HUE["4"][0], lw=0.4, zorder=3)
        ax.scatter([tx + 9.2], [ty + 2.9 * a + 0.95 * b], s=2.6, color=HUE["4"][0], lw=0, zorder=4)
    ax.scatter([tx + 4.6], [ty + 2.9 * a], s=7, color=HUE["4"][0], lw=0, zorder=4)
ax.scatter([tx], [ty], s=13, color=ACCENT, lw=0, zorder=4)
r3 = node(xr4, t3 - 38.6, wl4, 7.2, "RP · EEV · WS", [f"VSS = {sp['随机解价值_VSS']:.0f}，EVPI = {sp['完全信息价值_EVPI']:.1f} 万元"], "mid", "4", fs=6.1, tfs=6.7)
r4 = node(xr4, t3 - 49.9, wl4, 8.7, f"滚动采购：2027 年购 {sp['2027购置台数']} 台", ["2028 年补 3—5 台 · 2029 年按需触发"], "out", "4", fs=6.0, tfs=6.4)
for xx in (x0 + wl4 / 2, xr4 + wl4 / 2):
    flow([(xx, i4[1]), (xx, t3 - 8.2)])
for p, q in ((s1, s2), (s2, s3), (s3, s4), (r1, r2), (r2, r3), (r3, r4)):
    down(p, q)
p4 = node(x0, Y2 + 2.4, wf, 6.2, "七条政策建议（逐条附测算依据）", [], "key", "4", tfs=6.9)
for q in (s4, r4):
    flow([(q[0] + q[2] / 2, q[1]), (q[0] + q[2] / 2, p4[1] + p4[3])])

# ---------------------------- 问题之间的数据流 ----------------------------
la, lb = GX0 + 1.3, GX1 - 1.3                 # 上排中缝内的两条走线
ya, yin = b3[1] + b3[3] / 2, c1[1] + c1[3] / 2
flow([(b3[0] + b3[2], ya), (la, ya), (la, yin), (c1[0], yin)], DK, lw=0.95, dash=True, s=1.35)                  # 问题一 -> 问题二
text(la + 1.8, (ya + yin) / 2 + 1.0, "准入任务份额进入适配性准则", fs=5.4, c=DK, rotation=90)
yg1, yg2 = Y2 + H2 + 5.3, Y2 + H2 + 2.4       # 上下排之间的两条走线
xin = 60.0
flow([(la, ya), (la, yg1), (xin, yg1), (xin, m1[1] + m1[3])], DK, lw=0.95, dash=True, s=1.35)                  # 问题一 -> 问题三
ax.scatter([la], [ya], s=7, color=DK, zorder=7, lw=0)
text(xin + 1.2, yg1 + 1.35, "准入矩阵 = 可行域", fs=5.7, c=DK, ha="left")
yo, xk = o2[1] + 3.0, 70.0
flow([(o2[0], yo), (lb, yo), (lb, yg2), (xk, yg2), (xk, Y2 + H2)], DK, lw=0.95, dash=True, s=1.35)             # 问题二 -> 问题三
chk = q3x["短名单检验"]
text(GX1 + 0.4, yg2 + 0.1, f"事后核对：方案 N 的 {chk['推荐方案总台数']} 台中有 {chk['推荐方案中短名单产品台数']} 台在短名单内", fs=5.7, c=DK, ha="left")
yn, y4, xm = n3_[1] + n3_[3] / 2, i4[1] + i4[3] / 2, GX0 + 1.5
flow([(n3_[0] + n3_[2], yn), (xm, yn), (xm, y4), (i4[0], y4)], DK, lw=0.95, dash=True, s=1.35)                 # 问题三 -> 问题四
text(xm + 1.8, (yn + y4) / 2, "推荐方案 N 与站点配置空间", fs=5.4, c=DK, rotation=90)

# ---------------------------- 图例 ----------------------------
ly, lx = 1.2, 3.0
for kind, nm in [("in", "输入数据"), ("mid", "模型与方法"), ("out", "阶段产出"), ("key", "最终产出"), ("chk", "检验")]:
    node(lx, ly, 6.6, 3.4, "", [], kind, "D" if kind != "key" else "3")
    text(lx + 7.6, ly + 1.7, nm, fs=6.2, ha="left", c=INK2)
    lx += 7.6 + 2.25 * len(nm) + 3.6
flow([(lx, ly + 1.7), (lx + 8.5, ly + 1.7)])
text(lx + 9.5, ly + 1.7, "模型内流程", fs=6.2, ha="left", c=INK2)
lx += 9.5 + 2.25 * 5 + 3.6
flow([(lx, ly + 1.7), (lx + 8.5, ly + 1.7)], DK, lw=0.95, dash=True, s=1.35)
text(lx + 9.5, ly + 1.7, "问题之间的数据流", fs=6.2, ha="left", c=INK2)

save(fig, "fig_overview")
