"""问题二的“结构类”图与全文技术路线图（纯 matplotlib；只读取 q2/ 与 q1/ 下的结果文件），借鉴组学论文的谱系—连线图、
山脊图与曼哈顿图版式。"""

import json
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from scipy.cluster.hierarchy import dendrogram, leaves_list
import figkit as fk
from figkit import INK, GREY, MID, LIGHT, PANEL, TEAL, SLATE, MAUVE, CORAL, AMBER, TEAL_L, SLATE_L, MAUVE_L, CORAL_L, FS, FS_S, FS_T, W_FULL


def _taper(ax, x0, y_from, y_to, amp, w_pt, color, alpha=0.8, z=3, tail=0.15, npts=64):
    """从 (x0, y_from) 到 (x0, y_to)、向右鼓出 amp 的半椭圆带，宽度由起点的 w_pt（磅）线性收窄到终点的 tail×w_pt。坐标单位为英寸。"""
    t = np.linspace(0, np.pi, npts)
    x = x0 + amp * np.sin(t)
    y = y_from + (y_to - y_from) * (1 - np.cos(t)) / 2
    tx, ty = amp * np.cos(t), (y_to - y_from) * np.sin(t) / 2
    nrm = np.hypot(tx, ty)
    nrm[nrm == 0] = 1.0
    nx, ny = -ty / nrm, tx / nrm
    w = (w_pt / 72) * (1 - (1 - tail) * t / np.pi) / 2
    pts = np.r_[np.c_[x + nx * w, y + ny * w], np.c_[x - nx * w, y - ny * w][::-1]]
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none", alpha=alpha, zorder=z))


def fig_style_tree(res="q2", out="paper/figs/fig_q2_style.png"):
    """风格错判的去向。a: 左为 22 种风格的化学谱系（附件 1 化学质心的相关距离、平均联结、最优叶序），底带为谱系第一级的三个分支；
    右侧每条弧是一类错判，从真实风格（粗端）指向判定风格（细端），粗端宽度为平均错判次数（3 次重复平均），
    青绿 = 判定风格属于真实风格化学上最近的 3 个风格，紫灰 = 其他；圆点面积为样本量。
    b: 错判落在真实风格最近 k 个风格之内的累计比例与随机错判的期望；下方为留在同一分支之内的错判比例。"""
    S = np.load(f"{res}/style_map.npz")
    info = json.load(open(f"{res}/style_map.json"))
    styles, n_s = info["styles"], np.asarray(info["n"])
    M, Dm, Z = S["M0"].copy(), S["Dm"], S["Z"]
    np.fill_diagonal(M, 0)
    n = len(styles)
    order = leaves_list(Z)
    assert [styles[i] for i in order] == info["leaf_order"]
    clade = np.asarray(info["clade"])
    near3 = np.argsort(Dm, 1)[:, 1:4]

    H = 3.61
    fig = plt.figure(figsize=(W_FULL, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_FULL)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    # ---- 行位置：分支之间留出间隔
    dy, gap, y_top = 0.129, 0.085, H - 0.47
    yk, y = np.empty(n), y_top
    for k, i in enumerate(order):
        if k and clade[i] != clade[order[k - 1]]:
            y -= gap
        yk[k] = y
        y -= dy
    ypos = np.empty(n)
    ypos[order] = yk
    x_tree0, x_leaf, x_lab, x_n, x0 = 0.34, 1.24, 1.31, 2.37, 2.52
    # ---- 分支底带
    blocks, roman = [], ["Ⅰ", "Ⅱ", "Ⅲ"]
    for k, i in enumerate(order):
        if not blocks or clade[i] != blocks[-1][0]:
            blocks.append([clade[i], yk[k], yk[k]])
        blocks[-1][2] = yk[k]
    for b, (_, ya, yb) in enumerate(blocks):
        ax.add_patch(plt.Rectangle((0.06, yb - dy / 2 - 0.012), 4.46, ya - yb + dy + 0.024, fc=PANEL, ec="none", zorder=0))
        ax.text(0.13, (ya + yb) / 2, roman[b], fontsize=FS, color=GREY, ha="center", va="center", fontweight="bold")
    # ---- 谱系树（根在左）
    dd = dendrogram(Z, no_plot=True)
    assert list(dd["leaves"]) == list(order)
    hmax = max(max(d) for d in dd["dcoord"])
    leaf_ic = 5 + 10 * np.arange(n)
    for ic, dc in zip(dd["icoord"], dd["dcoord"]):
        yy = np.interp(ic, leaf_ic, yk)
        xx = x_leaf - (x_leaf - x_tree0) * np.asarray(dc) / hmax
        ax.plot(xx, yy, color=INK, lw=0.7, solid_capstyle="projecting", solid_joinstyle="miter", zorder=2)
    # ---- 叶：名称、样本量、节点
    for i in range(n):
        ax.text(x_lab, ypos[i], styles[i], fontsize=FS_T, ha="left", va="center")
        ax.text(x_n, ypos[i], f"{n_s[i]}", fontsize=FS_T - 0.5, color=GREY, ha="right", va="center")
    ax.scatter(np.full(n, x0), ypos, s=2.1 * n_s, color=INK, linewidths=0, zorder=5)
    ax.text(x_n, y_top + 0.15, "款数", fontsize=FS_T - 0.5, color=GREY, ha="right", va="center")
    # ---- 错判弧：先画远的、细的
    edges = [(M[i, j], i, j, j in near3[i]) for i in range(n) for j in range(n) if M[i, j] > 0]
    for c, i, j, nr in sorted(edges, key=lambda e: (e[3], e[0])):
        d = abs(ypos[i] - ypos[j])
        _taper(ax, x0 + 0.03, ypos[i], ypos[j], min(0.17 + 0.60 * d, 1.86), max(0.35, 0.95 * c), TEAL if nr else MAUVE, alpha=0.82 if nr else 0.6, z=4 if nr else 3)
    fk.panel(None, "a", "化学谱系与错判的去向", fig=fig, xy=(0.012, 1 - 0.27 / H))

    # ---- b: 第几近邻
    cum = 100 * np.r_[0, np.cumsum(info["share_by_rank"])]
    kk = np.arange(n)
    b = fig.add_axes([4.98 / W_FULL, 2.03 / H, 1.20 / W_FULL, 1.01 / H])
    b.fill_between(kk, 100 * kk / (n - 1), cum, color=TEAL_L, lw=0, zorder=1)
    b.plot(kk, 100 * kk / (n - 1), color=GREY, lw=0.8, ls=(0, (3, 1.6)), zorder=2)
    b.plot(kk, cum, color=TEAL, lw=1.4, zorder=3)
    b.scatter(kk[1:4], cum[1:4], s=13, color=TEAL, edgecolors="white", linewidths=0.5, zorder=4)
    for q, k_ in enumerate((1, 2, 3)):  # 三个读数列在对角线下方的空白处
        b.text(8.2, 31 - 11.5 * q, f"最近 {k_} 个", fontsize=FS_T, color=INK, ha="left", va="center")
        b.text(20.6, 31 - 11.5 * q, f"{cum[k_]:.0f}%", fontsize=FS_T, color=TEAL, ha="right", va="center", fontweight="bold")
    b.text(12.3, 49.5, "随机错判", fontsize=FS_T, color=GREY, ha="left", va="center", rotation=43.5, rotation_mode="anchor")
    b.set_xlim(0, n - 1)
    b.set_ylim(0, 102)
    b.set_xticks([1, 5, 10, 15, 21])
    b.set_yticks([0, 50, 100])
    b.set_xlabel("化学上最近的 k 个风格", labelpad=2)
    b.set_ylabel("错判的累计比例（%）", labelpad=2)
    fk.panel(None, "b", "错判落在第几近邻", fig=fig, xy=(4.60 / W_FULL, 1 - 0.27 / H))
    # ---- 分支内比例
    ic = info["in_clade"]
    ax.text(4.62, 1.44, f"{100 * ic['observed']:.0f}%", fontsize=17, fontweight=300, color=TEAL, ha="left", va="center")
    ax.text(5.32, 1.50, "的错判没有离开真实", fontsize=FS_T, ha="left", va="center")
    ax.text(5.32, 1.37, "风格所在的分支", fontsize=FS_T, ha="left", va="center")
    ax.text(4.62, 1.17, f"随机错判时为 {100 * ic['random']:.0f}%", fontsize=FS_T, color=GREY, ha="left", va="center")
    # ---- 图例
    for yl, col, lab in ((0.80, TEAL, "判成化学上最近的 3 个之一"), (0.63, MAUVE, "其他错判")):
        w = np.linspace(4.2, 0.7, 30) / 72 / 2
        xs = np.linspace(4.62, 4.98, 30)
        ax.add_patch(Polygon(np.r_[np.c_[xs, yl + w], np.c_[xs, yl - w][::-1]], closed=True, fc=col, ec="none", alpha=0.85))
        ax.text(5.06, yl, lab, fontsize=FS_T, ha="left", va="center")
    ax.text(4.62, 0.44, "粗端为真实风格，细端为判定风格；", fontsize=FS_T, color=GREY, ha="left", va="center")
    ax.text(4.62, 0.31, "粗端宽度为平均错判次数", fontsize=FS_T, color=GREY, ha="left", va="center")
    return fk.save(fig, out)


def _macros(path="paper/numbers.tex"):
    """读取论文数值宏（与正文同一来源），转成图中可直接显示的文本。"""
    import re

    out = {}
    for m in re.finditer(r"^\\setv\{([^}]*)\}\{(.*)\}\s*$", open(path, encoding="utf-8").read(), re.M):
        out[m.group(1)] = m.group(2).replace("\\ensuremath{-}", "−").replace("\\%", "%")
    return out



def fig_metro(out="paper/figs/fig_route.png", macros="paper/numbers.tex"):
    """全文技术路线（仿 nf-core 流程的地铁图）：左侧附件经数据总线进入预处理主干，在换乘枢纽分出问题一的三条线
    与问题二的两条线，枢纽下方另引出一条检验线；每个站点上方为方法、下方为要点，终点站给出该线的核心结果。
    数字读自论文数值宏 paper/numbers.tex，与正文同源（run_all 的 assets 阶段先于 figs 阶段）。"""
    from matplotlib.patches import FancyBboxPatch, Polygon

    V = _macros(macros)
    H = 4.85
    fig = plt.figure(figsize=(W_FULL, H))
    ax = fig.add_axes([0, 0, 1, 1])
    YM = 100 * H / W_FULL
    ax.set_xlim(0, 100)
    ax.set_ylim(0, YM)
    ax.axis("off")
    LW = 3.4
    XH, XE = 38.6, 80.6                     # 枢纽与各线终点
    y1, y2, y3, yT, y4, y5, yV = 66.5, 56.5, 46.5, 37.0, 27.0, 17.0, 5.6
    fs_n, fs_s = FS_T, FS_T - 1.15

    def line(pts, col, z=2, ls="-", lw=LW):
        xs_, ys_ = zip(*pts)
        if ls == "-":
            ax.plot(xs_, ys_, color="white", lw=lw + 2.4, solid_capstyle="round", solid_joinstyle="round", zorder=z - 0.5)
        ax.plot(xs_, ys_, color=col, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", dash_capstyle="round", zorder=z)

    def stn(x, y, col, name, sub="", where="tb", r=0.95):
        ax.add_patch(Circle((x, y), r, fc="white", ec=col, lw=1.3, zorder=6))
        _lab(x, y, name, sub, where)

    def _lab(x, y, name, sub, where, d=2.0):
        if where == "tb":                   # 方法在上、要点在下
            ax.text(x, y + d, name, fontsize=fs_n, ha="center", va="bottom", color=INK, zorder=7)
            if sub:
                ax.text(x, y - d, sub, fontsize=fs_s, ha="center", va="top", color=GREY, zorder=7)
        elif where == "t":                  # 都在上方
            ax.text(x, y + d + 1.75, name, fontsize=fs_n, ha="center", va="bottom", color=INK, zorder=7)
            if sub:
                ax.text(x, y + d, sub, fontsize=fs_s, ha="center", va="bottom", color=GREY, zorder=7)
        else:                               # 都在下方
            ax.text(x, y - d, name, fontsize=fs_n, ha="center", va="top", color=INK, zorder=7)
            if sub:
                ax.text(x, y - d - 2.05, sub, fontsize=fs_s, ha="center", va="top", color=GREY, zorder=7)

    def hub(x, ya, yb, w=2.6, col=INK):
        ax.add_patch(FancyBboxPatch((x - w / 2, ya - w / 2), w, yb - ya + w, boxstyle=f"round,pad=0,rounding_size={w / 2}",
                                    fc="white", ec=col, lw=1.5, zorder=6))

    def card(y, name, big, cap, sec, col):
        x, w, h = XE + 1.2, 99.6 - XE - 1.2, 8.6
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=col, lw=1.3, zorder=6))
        ax.text(x + 0.9, y + h / 2 - 1.25, name, fontsize=FS_T - 0.4, color=col, fontweight="bold", ha="left", va="center", zorder=7)
        ax.text(x + 0.9, y - 0.35, big, fontsize=FS + 3, color=col, fontweight=300, ha="left", va="center", zorder=7)
        ax.text(x + w - 0.8, y - 0.35, cap, fontsize=fs_s, color=INK, ha="right", va="center", linespacing=1.05, zorder=7)
        ax.text(x + 0.9, y - h / 2 + 1.25, sec, fontsize=fs_s, color=GREY, ha="left", va="center", zorder=7)

    # ---- 数据：附件 → 总线 → 预处理主干 → 换乘枢纽
    docs = [("附件 1", "化合物 250×231"), ("附件 2", "相关矩阵 231×231"), ("附件 3", "评分卡 50 项"),
            ("附件 4", "感官评分 250×50"), ("附件 7", "消费者描述词"), ("附件 8", "定标表与阈值")]
    yd = np.linspace(55.5, 20.5, len(docs))
    xbus = 16.6
    for (a_, b_), y_ in zip(docs, yd):
        ax.add_patch(Polygon([(13.1, y_ - 2.0), (15.6, y_ - 2.0), (15.6, y_ + 1.2), (14.8, y_ + 2.0), (13.1, y_ + 2.0)], closed=True,
                             fc=PANEL, ec=GREY, lw=0.7, zorder=5))
        ax.plot([14.8, 14.8, 15.6], [y_ + 2.0, y_ + 1.2, y_ + 1.2], color=GREY, lw=0.6, zorder=5)
        ax.text(12.5, y_ + 0.95, a_, fontsize=fs_s + 0.4, color=INK, ha="right", va="center", fontweight="bold")
        ax.text(12.5, y_ - 0.95, b_, fontsize=fs_s, color=GREY, ha="right", va="center")
        ax.plot([15.6, xbus], [y_, y_], color=MID, lw=1.0, zorder=1)
    ax.plot([xbus, xbus], [yd[-1], yd[0]], color=MID, lw=1.0, zorder=1)
    line([(xbus, yT), (XH, yT)], MID, z=1.5)
    stn(22.8, yT, INK, "尺度核对", f"{V['d.nraw']} 个字段补取对数", "t")
    stn(28.3, yT, INK, "泄漏审计", "附件 2 折内重估", "b")
    stn(33.8, yT, INK, "功能分组", "化合物三块", "t")
    # 问题一
    line([(XH, y1), (XE, y1)], SLATE)
    line([(XH, y2), (XE, y2)], MAUVE)
    xb3 = 52.3
    line([(xb3, y2), (xb3, y3 + 2.2), (xb3 + 2.2, y3), (XE, y3)], CORAL)
    # 问题二
    line([(XH, y4), (XE, y4)], TEAL)
    line([(XH, y5), (XE, y5)], AMBER)
    # 检验线：自枢纽底部引出
    line([(XH, y5), (XH, yV), (XE, yV)], GREY, z=1.2, ls=(0, (2.2, 1.6)), lw=1.6)
    hub(XH, y5, y1)
    ax.text(XH, y1 + 3.0, "换乘枢纽", fontsize=fs_s, color=INK, ha="center", va="bottom")

    stn(44.5, y1, SLATE, "合成孪生", "惩罚合成控制")
    stn(53.3, y1, SLATE, "几何检验", "整体置换检验")
    stn(62.3, y1, SLATE, "安慰剂置换", f"留风格 {V['geo.B']} 次")
    stn(71.3, y1, SLATE, "五项判据", "BH 校正 q<0.05")
    stn(44.5, y2, MAUVE, "全醇定价", "242 款岭回归")
    hub(xb3, y2, y2, w=2.9)
    _lab(xb3, y2, "三块分解", "", "tb", d=2.3)
    ax.text(xb3 + 1.3, y2 - 2.3, "E+F+R+U", fontsize=fs_s, ha="left", va="top", color=GREY, zorder=7)
    stn(62.3, y2, MAUVE, "识别区间", "乙醇份额")
    stn(71.3, y2, MAUVE, "置换检验", "未解释项")
    stn(58.0, y3, CORAL, "抓手枚举", f"{V['lv.ncomb']} 个组合", "t")
    stn(64.5, y3, CORAL, "缺陷约束", "上升≤0.10", "b")
    stn(71.0, y3, CORAL, "剂量旁证", "8! 精确置换", "t")
    stn(77.3, y3, CORAL, "通路定位", "酵母代谢网络", "b")
    stn(44.9, y4, TEAL, "Copula 补全", "收缩潜相关")
    stn(52.75, y4, TEAL, "缺失增强", "遮挡副本")
    stn(60.6, y4, TEAL, "三组学习器", "树·核岭·图岭")
    hub(68.9, y5, y4)
    _lab(68.9, y4, "留出凸组合", "交叉装袋", "t", d=2.3)
    _lab(68.9, y5, "按模式校准", "CV+·保形·VA", "b", d=2.3)
    stn(77.2, y4, TEAL, "风格谱系", "近邻错判")
    stn(49.5, y5, AMBER, "评审团信度", "Spearman–Brown")
    stn(59.0, y5, AMBER, "缺陷事件", "卡面均分≥1.5")
    stn(77.2, y5, AMBER, "决策曲线", "净收益 NB(t)")
    checks = [("Blond+Pils", "直接对比"), ("物理量尺度", "匹配孪生"), (f"{V['rb.nvar']} 个变体", f"{V['rb.ncore']} 个偏移成立"), ("苦味检验", "不经孪生"),
              ("对照填补", "五种"), ("结构消融", "四条支路"), ("泄漏对照", "附件 2"), ("压力测试", "取值相关缺失")]
    xv = np.linspace(43.0, 77.5, len(checks))
    for k, ((a_, b_), x_) in enumerate(zip(checks, xv)):
        ax.add_patch(Circle((x_, yV), 0.75, fc="white", ec=GREY, lw=1.1, zorder=6))
        _lab(x_, yV, a_, b_, "t" if k % 2 == 0 else "b", d=1.7)
    ax.text(XH - 1.6, yV, "检验线", fontsize=FS_T - 0.4, color=GREY, ha="right", va="center", fontweight="bold")

    card(y1, "① 差在哪里", f"{V['q1.nsys']}/230", "化合物\n系统性偏移", f"感官稳健缺陷 {V['q1.nsens.robust']}/50", SLATE)
    card(y2, "② 为什么差", f"{V['six.exp']}%", "差距可由\n化合物解释", f"乙醇以外的化合物占 {V['six.FR']}%", MAUVE)
    card(y3, "③ 怎么补", f"{V['pl.core3.gain']}%", "三个抓手\n平均收回", f"占乙醇以外可调部分的 {V['lv.core3.addr']}%", CORAL)
    card(y4, "④ 缺数据怎么判", f"{V['q2.m70.d.r2']}%", "缺失 70% 时\nR² 退化", f"对照填补 {V['q2imp.m70.knnz.d.r2']}%–{V['q2imp.m70.median.d.r2']}%", TEAL)
    card(y5, "⑤ 结论多可信", f"{V['q2.m70.coverp']}%", "缺失 70% 时\n区间覆盖", f"AUC {V['q2.m00.auc']}（上限 {V['q2.ceil.auc']}）", AMBER)

    ax.text(41.0, YM - 1.6, "问题一  低/无醇啤酒的风味瓶颈诊断", fontsize=FS, color=INK, fontweight="bold", ha="left", va="top")
    ax.text(41.0, yT + 0.6, "问题二  三模态融合的批次预警", fontsize=FS, color=INK, fontweight="bold", ha="left", va="center")
    # 图例
    ax.add_patch(Circle((1.6, 11.0), 0.95, fc="white", ec=INK, lw=1.3, zorder=6))
    ax.text(3.4, 11.0, "方法站：上为方法，下为要点", fontsize=fs_s, va="center")
    ax.add_patch(FancyBboxPatch((0.4, 5.6), 2.5, 3.0, boxstyle="round,pad=0,rounding_size=1.25", fc="white", ec=INK, lw=1.5, zorder=6))
    ax.text(3.4, 7.1, "换乘站：两条线共用的步骤", fontsize=fs_s, va="center")
    ax.plot([0.4, 2.9], [3.0, 3.0], color=GREY, lw=1.6, ls=(0, (2.2, 1.6)))
    ax.text(3.4, 3.0, "检验线：不依赖主模型的对照", fontsize=fs_s, va="center")
    fk.save(fig, out)
    return dict(height=H)


Q2_METHODS = [  # (结果后缀, 名称, 颜色, 线型)
    ("", "相关结构补全（本文）", TEAL, "-"),
    ("@knn_z", "K 近邻·正态分数", SLATE, "-"),
    ("@iter_z", "迭代回归·正态分数", MAUVE, "-"),
    ("@knn", "K 近邻·原值", SLATE, (0, (3, 1.6))),
    ("@iter", "迭代回归·原值", MAUVE, (0, (3, 1.6))),
    ("@median", "中位数填补", "#5F6B77", (0, (1, 1.4))),
]


def fig_degradation_fan(res="q2", out="paper/figs/fig_q2_stability.png"):
    """a 退化扇：以无缺失为原点，各补全方法在“感官评分 R² 保留率 × 风格准确率保留率”平面上随缺失率 30/50/70% 走出的轨迹；
    同心弧为到原点的距离（百分点），小点为三次重复。b 逐属性山脊：40 项属性的 R² 相对无缺失的变化在三档缺失下的分布。
    数据：q2/imp_metrics_by_rep.csv（同一批模型、同一批缺失掩码）与 q2/imp_attr_r2.csv（由 q2_attr_degr.py 生成）。"""
    from scipy.stats import gaussian_kde

    M = pd.read_csv(f"{res}/imp_metrics_by_rep.csv")
    A = pd.read_csv(f"{res}/imp_attr_r2.csv")
    J = json.load(open(f"{res}/imp_attr_r2.json"))
    base = M[M.scenario == "mcar00"].set_index("rep")

    def ret(sc, col):
        d = M[M.scenario == sc].set_index("rep")
        return 100 * d[col] / base[col]

    fig = plt.figure(figsize=(W_FULL, 2.95))
    a = fig.add_axes([0.075, 0.135, 0.355, 0.74])
    x0, x1, y0, y1 = 33, 103, 38, 103
    a.set_xlim(x0, x1)
    a.set_ylim(y0, y1)
    a.set_aspect("equal", adjustable="box")
    th = np.linspace(np.pi, 1.5 * np.pi, 120)
    for r in range(10, 70, 10):
        a.plot(100 + r * np.cos(th), 100 + r * np.sin(th), color=LIGHT, lw=0.7, zorder=0)
        if r >= 20:
            ang = np.deg2rad(190)
            a.text(100 + r * np.cos(ang), 100 + r * np.sin(ang), f"{r}", fontsize=FS_T - 1, color=GREY, ha="center", va="center",
                   zorder=1, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
    a.text(100 + 60 * np.cos(np.deg2rad(190)) - 1.5, 100 + 60 * np.sin(np.deg2rad(190)) + 5.2, "距原点（百分点）", fontsize=FS_T - 1, color=GREY, ha="left", va="bottom")
    from matplotlib.lines import Line2D
    handles = []
    for suf, name, col, ls in Q2_METHODS[::-1]:
        own = suf == ""
        px, py = [100.0], [100.0]
        for lv in (30, 50, 70):
            sc = f"mcar{lv}_d0{suf}"
            rx, ry = ret(sc, "r2_t40"), ret(sc, "acc")
            px.append(float(rx.mean()))
            py.append(float(ry.mean()))
            if lv == 70:
                a.scatter(rx, ry, s=5, color=col, alpha=0.55, lw=0, zorder=4)
        a.plot(px, py, color=col, ls=ls, lw=2.0 if own else 1.05, zorder=6 if own else 3, solid_capstyle="round")
        for k, ms in zip((1, 2, 3), (2.4, 3.3, 4.3)):
            a.plot(px[k], py[k], marker="o", ms=ms + (0.6 if own else 0), mfc=col if ls == "-" else "white", mec=col, mew=0.8, zorder=7 if own else 5)
        handles.append(Line2D([], [], color=col, ls=ls, lw=2.0 if own else 1.05, marker="o", ms=3.3, mfc=col if ls == "-" else "white", mec=col, mew=0.8))
        if own:
            ours_end = (px[-1], py[-1])
    a.plot(100, 100, marker="o", ms=6.5, mfc="white", mec=INK, mew=1.2, zorder=8)
    a.text(98.6, 101.6, "无缺失", fontsize=FS_T, ha="right", va="bottom")
    lg = a.legend(handles[::-1], [m[1] for m in Q2_METHODS], loc="lower right", bbox_to_anchor=(1.02, -0.01), frameon=True, facecolor="white",
                  edgecolor="none", framealpha=1, fontsize=FS_T - 0.5, handlelength=2.0, borderpad=0.3, labelspacing=0.28, handletextpad=0.4)
    for t, (suf, name, col, ls) in zip(lg.get_texts(), Q2_METHODS):
        t.set_color(col)
        if suf == "":
            t.set_fontweight("bold")
    lg.set_zorder(9)
    S = pd.read_csv(f"{res}/imp_summary.csv").set_index("group")
    a.annotate(f"R² −{100 * S.loc['mcar70@d0', 'degr_r2_t40']:.1f}%\n准确率 −{100 * S.loc['mcar70@d0', 'degr_acc']:.1f}%",
               xy=ours_end, xytext=(ours_end[0] + 2.0, ours_end[1] - 3.2), fontsize=FS_T - 0.5, color=TEAL, ha="left", va="top",
               linespacing=1.15, annotation_clip=False, zorder=9)
    a.set_xlabel("感官评分 R² 保留率（%）", labelpad=2)
    a.set_ylabel("风格准确率保留率（%）", labelpad=2)
    a.set_xticks([40, 60, 80, 100])
    a.set_yticks([40, 60, 80, 100])
    fk.panel(None, "a", "退化扇：缺失 30/50/70%（点由小到大）", fig=fig, xy=(0.012, 0.95))

    # b 逐属性山脊
    b = fig.add_axes([0.655, 0.135, 0.255, 0.74])
    bA = A[A.scenario == "mcar00"].set_index(["rep", "attribute"]).r2
    grid = np.linspace(-0.55, 0.08, 400)
    nrow = len(Q2_METHODS)
    for i, (suf, name, col, ls) in enumerate(Q2_METHODS):
        yb = nrow - 1 - i
        for lv, alpha, lw_, fill in ((30, 0.55, 0.6, False), (50, 0.8, 0.7, False), (70, 1.0, 0.9, True)):
            d = (A[A.scenario == f"mcar{lv}_d0{suf}"].set_index(["rep", "attribute"]).r2 - bA).values
            k = gaussian_kde(d, bw_method=0.45)(grid)
            h = yb + 0.82 * k / k.max()
            if fill:
                b.fill_between(grid, yb, h, color=col, alpha=0.28, lw=0, zorder=3 + 0.1 * i)
            b.plot(grid, h, color=col, lw=lw_, alpha=alpha, zorder=4 + 0.1 * i, ls="-" if lv == 70 else (0, (2, 1.2)) if lv == 50 else (0, (1, 1.2)))
        b.plot([-0.55, 0.08], [yb, yb], color=LIGHT, lw=0.6, zorder=1)
        b.text(-0.47, yb + 0.28, name, fontsize=FS_T, color=col, ha="right", va="center", fontweight="bold" if suf == "" else "normal")
        key = suf.lstrip("@") or "copula"
        fr = 100 * J["methods"][key]["70"]["frac_drop"]
        b.text(0.075, yb + 0.28, f"{fr:.0f}%", fontsize=FS_T, color=col, ha="left", va="center", fontweight="bold" if suf == "" else "normal")
    b.axvline(0, color=INK, lw=0.6, zorder=2)
    b.axvline(-J["drop"], color=CORAL, lw=0.7, ls=(0, (2, 1.5)), zorder=2)
    b.set_xlim(-0.45, 0.06)
    b.set_ylim(-0.15, nrow - 0.05)
    b.set_yticks([])
    b.spines["left"].set_visible(False)
    b.set_xticks([-0.4, -0.3, -0.2, -0.1, 0])
    b.set_xticklabels(["−0.4", "−0.3", "−0.2", "−0.1", "0"])
    b.set_xlabel("逐属性 R² 相对无缺失的变化", labelpad=2)
    b.text(0.075, nrow - 0.02, "跌幅＞0.1\n的属性", fontsize=FS_T - 0.8, color=GREY, ha="left", va="bottom", linespacing=1.1)
    fk.panel(None, "b", "40 项属性：缺失 30/50/70%（点线→虚线→实心）", fig=fig, xy=(0.475, 0.95))
    return fk.save(fig, out)


def fig_coverage_manhattan(res="q2", out="paper/figs/fig_q2_coverage.png"):
    """a 覆盖率的“曼哈顿图”：缺失 70% 时 40 项属性各自的 90% 区间覆盖率，按评分卡分区排列（合并三次重复，每项 750 个批次），
    阴影为名义 90% 的二项 95% 容许带；比较四种“补全 + 校准”方案。b 本文方案按批次保留的信息量分层后，区间与风格预测集的覆盖率。
    数据：q2/imp_attr_cover.csv、q2/cover_by_info.csv、q2/cover_strata.json（由 q2_cover_attr.py 生成）。"""
    A = pd.read_csv(f"{res}/imp_attr_cover.csv")
    B = pd.read_csv(f"{res}/cover_by_info.csv")
    J = json.load(open(f"{res}/cover_strata.json"))
    lo_b, hi_b = J["band"]
    attrs = A[A.scheme == "mcar70_d0"].attribute.tolist()
    order = sorted(range(len(attrs)), key=lambda i: (fk.sector_of(attrs[i]), i))
    attrs = [attrs[i] for i in order]
    xs, x, prev, spans = [], 0.0, None, []
    for a_ in attrs:
        s_ = fk.sector_of(a_)
        if prev is not None and s_ != prev:
            x += 0.9
        if prev is None or s_ != prev:
            spans.append([s_, x, x])
        spans[-1][2] = x
        xs.append(x)
        x += 1.0
        prev = s_
    xs = np.array(xs)
    cov = {sc: A[A.scheme == sc].set_index("attribute").cover.reindex(attrs).values for sc in A.scheme.unique()}

    fig = plt.figure(figsize=(W_FULL, 2.6))
    a = fig.add_axes([0.075, 0.17, 0.585, 0.59])
    a.axhspan(lo_b, hi_b, color=TEAL_L, alpha=0.55, lw=0, zorder=0)
    a.axhline(J["nominal"], color=CORAL, lw=0.8, zorder=1)
    med = cov["mcar70_d0@median"]
    a.vlines(xs, np.minimum(med, J["nominal"]), np.maximum(med, J["nominal"]), color=MID, lw=0.8, zorder=2)
    h_med = a.scatter(xs, med, s=9, color=GREY, zorder=3, lw=0)
    h_knn = a.scatter(xs - 0.22, cov["mcar70_d0@knn_z"], s=10, marker="D", color=MAUVE, zorder=4, lw=0)
    h_unm = a.scatter(xs + 0.22, cov["mcar70_d0@unmatched"], s=13, facecolor="white", edgecolor=SLATE, lw=0.8, zorder=5)
    h_own = a.scatter(xs, cov["mcar70_d0"], s=16, color=TEAL, zorder=6, lw=0)
    for i in np.argsort(med)[:3]:
        a.text(xs[i] + 0.45, med[i], fk.attr_cn(attrs[i]), fontsize=FS_T - 0.8, color=GREY, ha="left", va="center")
    a.set_xlim(-0.8, xs[-1] + 0.8)
    a.set_ylim(0.735, 0.935)
    a.set_yticks([0.75, 0.80, 0.85, 0.90])
    a.set_yticklabels(["75%", "80%", "85%", "90%"])
    a.set_xticks([])
    a.spines["bottom"].set_visible(False)
    a.set_ylabel("90% 区间的实测覆盖率", labelpad=2)
    short = {"香气·麦芽": "麦芽香", "香气·酒花": "酒花香", "香气·酯": "酯香", "口味·麦芽": "麦芽味", "口味·酒花": "酒花味", "口味·酯": "酯味",
             "口感与基本味": "口感", "香料与酸类": "香料与酸", "缺陷风味": "缺陷", "综合": "综合"}
    for s_, x0_, x1_ in spans:
        name, col, _ = fk.SECTORS[s_]
        a.plot([x0_ - 0.35, x1_ + 0.35], [0.729, 0.729], color=col, lw=2.4, solid_capstyle="butt", clip_on=False, zorder=2)
        a.text((x0_ + x1_) / 2, 0.724, short[name], fontsize=FS_T - 0.5, color=col, ha="center", va="top")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [h_own, h_unm, h_knn, h_med, Line2D([], [], color=CORAL, lw=0.8), Patch(color=TEAL_L, alpha=0.55, lw=0)]
    ls_ = ["本文：相关结构补全 + 按缺失模式校准", "相关结构补全 + 常规校准", "K 近邻·正态分数 + 常规校准", "中位数填补 + 常规校准",
           "名义 90%", f"名义值的二项 95% 容许带（{100 * lo_b:.1f}%–{100 * hi_b:.1f}%）"]
    lg = a.legend(hs, ls_, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=FS_T, handletextpad=0.3, columnspacing=1.2,
                  borderaxespad=0.15, handlelength=1.4, labelspacing=0.25)
    for t in lg.get_texts():
        if t.get_text().startswith("本文"):
            t.set_color(TEAL)
            t.set_fontweight("bold")
    fk.panel(None, "a", "缺失 70% 时 40 项属性各自的覆盖率（每项 750 个批次）", fig=fig, xy=(0.012, 0.955))

    b = fig.add_axes([0.815, 0.17, 0.165, 0.59])
    yy = np.arange(len(B))                           # 文件按信息量自低到高排列：最上一行为无缺失
    b.axvline(J["nominal"], color=CORAL, lw=0.8, zorder=1)
    for y_, r_ in zip(yy, B.itertuples()):
        b.errorbar(r_.cover_iv, y_ + 0.14, xerr=1.96 * r_.cover_iv_se, fmt="o", ms=3.6, color=TEAL, ecolor=TEAL, elinewidth=0.8, capsize=0, zorder=4)
        b.errorbar(r_.cover_set, y_ - 0.14, xerr=1.96 * r_.cover_set_se, fmt="D", ms=3.0, color=AMBER, ecolor=AMBER, elinewidth=0.8, capsize=0, zorder=4)
    labs = {"≥0.95": "≥0.95 无缺失", "＜0.4": "＜0.4 常规 23 项"}
    b.set_yticks(yy)
    b.set_yticklabels([labs.get(s_, s_) for s_ in B.stratum])
    b.tick_params(axis="y", length=0)
    b.set_ylim(-0.6, len(B) - 0.4)
    b.set_xlim(0.875, 0.945)
    b.set_xticks([0.88, 0.90, 0.92, 0.94])
    b.set_xticklabels(["88", "90", "92", "94"])
    b.set_xlabel("覆盖率（%）", labelpad=2)
    b.spines["left"].set_visible(False)
    b.text(0.947, yy.max() + 0.62, "● 40 项区间\n◆ 风格预测集", fontsize=FS_T - 0.8, ha="right", va="bottom", color=GREY, linespacing=1.15)
    fk.panel(None, "b", "按保留信息量分层", fig=fig, xy=(0.695, 0.955))
    return fk.save(fig, out)
