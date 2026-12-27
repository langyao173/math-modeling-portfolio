"""问题一的“全景类”图（纯 matplotlib；只读取 q1/ 下的结果文件，不重新计算），借鉴组学论文的 Circos、OncoPrint 与 UpSet 版式。

fig_circos：化学—感官 Circos 全景。外圈为 230 个化合物（按功能组分区）与 50 项感官属性（按评分卡分区）；由外向内依次为
  分区色带、8 款低/无醇啤酒逐酒的偏移热图环、平均偏移条（浅灰为置换零分布 |平均偏移| 的 95% 分位）、显著性（−log10 q）；
  圆心的弦线把化合物功能组连到 9 项稳健感官缺陷，线宽为“全醇定价”分解中该组对该缺陷的解释量（标准化评分单位）。"""

import json
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Wedge, PathPatch
from matplotlib.path import Path
import figkit as fk
from figkit import INK, GREY, MID, LIGHT, PANEL, TEAL, SLATE, MAUVE, CORAL, AMBER, TEAL_L, SLATE_L, MAUVE_L, CORAL_L, FS, FS_S, FS_T, W_FULL
from figs_q1 import GROUP_SHORT, F_GROUPS, _block, BLOCK_COLOR


def _ccw(theta):
    """布局角（度，自正上方顺时针）→ matplotlib 角（度，自 +x 逆时针）。"""
    return 90.0 - theta


def _xy(r, theta):
    t = np.radians(_ccw(theta))
    return r * np.cos(t), r * np.sin(t)


def _wedge(ax, r_in, r_out, t0, t1, **kw):
    ax.add_patch(Wedge((0, 0), r_out, _ccw(t1), _ccw(t0), width=r_out - r_in, **kw))


def _radial_text(ax, r, theta, s, **kw):
    a = _ccw(theta) % 360
    flip = 90 < a < 270
    x, y = _xy(r, theta)
    ax.text(x, y, s, rotation=a + (180 if flip else 0), rotation_mode="anchor", ha="right" if flip else "left", va="center", **kw)


def _tangent_text(ax, r, theta, s, **kw):
    a = _ccw(theta) % 360
    rot = a - 90
    if 180 < a < 360:  # 下半圈正着读
        rot += 180
    x, y = _xy(r, theta)
    ax.text(x, y, s, rotation=rot, rotation_mode="anchor", ha="center", va="center", **kw)


def fig_circos(res="q1", out="paper/figs/fig_q1_circos.png", clip=6.0, chord_min=0.04):
    import fs_common as fc

    T = pd.read_csv(f"{res}/shift_table.csv", index_col=0)
    SG = pd.read_csv(f"{res}/sensory_gap.csv", index_col=0)
    DG = pd.read_csv(f"{res}/decomp_groups_twin.csv")
    PF = pd.read_csv(f"{res}/process_fingerprint.csv").set_index("beer")
    Gm = np.load(f"{res}/geometry.npz")
    tw = np.load(f"{res}/twins.npz")
    D = fc.load_q1("log")
    lna = D["style"] == "Low/No alcohol"
    bid = D["X"].beer.values[lna].astype(int)
    Gc = pd.DataFrame(tw["G"][lna], index=bid, columns=T.index)
    Gs = pd.DataFrame(tw["Gy"][lna], index=bid, columns=SG.index)
    env_c = pd.Series(Gm["env95"], index=T.index)
    env_s = pd.Series(Gm["env95_sens"], index=SG.index)
    # 环的次序：内 4 环为限制发酵（甘油保留率 < 0.4，按甘油升序），外 4 环为充分发酵
    lo = PF[PF.glycerol_ratio < 0.4].sort_values("glycerol_ratio").index.tolist()
    hi = PF[PF.glycerol_ratio >= 0.4].sort_values("glycerol_ratio").index.tolist()
    rings = lo + hi

    C = T[T.group != "内标"].copy()
    C["sys"] = C.systematic.astype(bool)
    med = C.groupby("group").gap_z.median()
    gorder = [g for b in "EFR" for g in med[[_block(g) == b for g in med.index]].sort_values().index]
    S = SG.copy()
    S["sector"] = [fk.sector_of(a) for a in S.index]
    S["robust"] = S.robust.astype(bool)
    sorder = sorted(S.sector.unique())

    # ---- 角度分配：感官分区居左（以 270° 为中心），化合物分区占其余圆周
    sep, g_c, g_s, min_c, ws = 7.0, 1.3, 1.2, 3.4, 2.6
    nC = C.group.value_counts()
    nS = S.sector.value_counts()
    a = 1.0
    for _ in range(30):
        small = [g for g in gorder if nC[g] * a < min_c]
        a = (360 - 2 * sep - g_c * (len(gorder) - 1) - g_s * (len(sorder) - 1) - min_c * len(small)) / (sum(nC[g] for g in gorder if g not in small) + ws * len(S))
    s_span = len(S) * a * ws + g_s * (len(sorder) - 1)
    pos, spans = {}, {}
    cur = 270 + s_span / 2 + sep
    for g in gorder:
        t = C[C.group == g].sort_values("gap_z")
        w = max(nC[g] * a, min_c)
        step = w / len(t)
        for i, k in enumerate(t.index):
            pos[k] = (cur + step * (i + 0.5), step)
        spans[g] = (cur, cur + w)
        cur += w + g_c
    cur = 270 - s_span / 2
    for sec in sorder:
        t = S[S.sector == sec].sort_values("gap_std")
        w = len(t) * a * ws
        for i, k in enumerate(t.index):
            pos["S:" + k] = (cur + a * ws * (i + 0.5), a * ws)
        spans["S:" + str(sec)] = (cur, cur + w)
        cur += w + g_s

    # ---- 半径
    R_id0, R_id1 = 0.905, 0.935
    R_hm0, R_hm1, hm_gap = 0.69, 0.893, 0.008
    rh = (R_hm1 - R_hm0 - hm_gap) / 8
    ring_r = [R_hm0 + i * rh + (hm_gap if i >= 4 else 0) for i in range(8)]
    R_b0, R_bh = 0.585, 0.088  # 平均偏移条的基线与满刻度（= clip 个标准差）
    R_q0, R_q1, qmax = 0.405, 0.495, 4.0
    R_ch = 0.39

    H = 4.85
    fig = plt.figure(figsize=(W_FULL, H))
    ax = fig.add_axes([0.0, 0.0, H / W_FULL, 1.0])
    ax.set_xlim(-1.21, 1.21)
    ax.set_ylim(-1.21, 1.21)
    ax.set_aspect("equal")
    ax.axis("off")
    cm, nrm = fk.cmap_div(), mpl.colors.Normalize(-3, 3)

    def track_bg(t0, t1):
        _wedge(ax, R_b0 - R_bh - 0.004, R_b0 + R_bh + 0.004, t0, t1, fc=PANEL, ec="none", zorder=0)
        _wedge(ax, R_q0, R_q1, t0, t1, fc=PANEL, ec="none", zorder=0)

    # ---- 化合物分区
    rad_lab = []
    for g in gorder:
        t0, t1 = spans[g]
        _wedge(ax, R_id0, R_id1, t0, t1, fc=BLOCK_COLOR[_block(g)], ec="none", zorder=2)
        track_bg(t0, t1)
        n_sys = int(C.sys[C.group == g].sum())
        lab = f"{GROUP_SHORT[g]} {n_sys}/{int(nC[g])}"
        mid = (t0 + t1) / 2
        if t1 - t0 >= 26:
            _tangent_text(ax, 0.975, mid, lab, fontsize=FS_T, color=INK)
        else:
            rad_lab.append((mid, lab))
    if rad_lab:
        th0 = np.array([m for m, _ in rad_lab])
        th1 = fk.repel(th0, 3.3)
        for (m, lab), tl in zip(rad_lab, th1):
            if abs(tl - m) > 0.3:
                ax.plot(*zip(_xy(R_id1 + 0.004, m), _xy(0.952, tl)), color=MID, lw=0.4, zorder=2)
            _radial_text(ax, 0.958, tl, lab, fontsize=FS_T, color=INK)
    for k, row in C.iterrows():
        th, st = pos[k]
        t0, t1 = th - st * 0.46, th + st * 0.46
        for i, b in enumerate(rings):
            _wedge(ax, ring_r[i], ring_r[i] + rh * 0.92, th - st / 2, th + st / 2, fc=cm(nrm(Gc.at[b, k])), ec="none", zorder=1)
        e = min(env_c[k], clip) / clip * R_bh
        _wedge(ax, R_b0 - e, R_b0 + e, t0, t1, fc=LIGHT, ec="none", zorder=1)
        v = float(np.clip(row.gap_z, -clip, clip)) / clip * R_bh
        col = SLATE if (row.sys and row.gap_z < 0) else CORAL if row.sys else MID
        _wedge(ax, min(R_b0, R_b0 + v), max(R_b0, R_b0 + v), t0, t1, fc=col, ec="none", zorder=2)
        q = row.q_placebo if np.isfinite(row.q_placebo) else 1.0
        rq = R_q0 + (R_q1 - R_q0) * min(-np.log10(max(q, 1e-12)), qmax) / qmax
        x, y = _xy(rq, th)
        ax.scatter(x, y, s=4.5 if row.sys else 2.0, color=col if row.sys else GREY, linewidths=0, zorder=3)

    # ---- 感官分区
    rob_lab = []
    for sec in sorder:
        name, colr, _ = fk.SECTORS[sec]
        t0, t1 = spans["S:" + str(sec)]
        _wedge(ax, R_id0, R_id1, t0, t1, fc=colr, ec="none", zorder=2)
        track_bg(t0, t1)
    for k, row in S.iterrows():
        th, st = pos["S:" + k]
        t0, t1 = th - st * 0.42, th + st * 0.42
        for i, b in enumerate(rings):
            _wedge(ax, ring_r[i], ring_r[i] + rh * 0.92, th - st / 2, th + st / 2, fc=cm(nrm(Gs.at[b, k])), ec="none", zorder=1)
        e = min(env_s[k], clip) / clip * R_bh
        _wedge(ax, R_b0 - e, R_b0 + e, t0, t1, fc=LIGHT, ec="none", zorder=1)
        v = float(np.clip(row.gap_std, -clip, clip)) / clip * R_bh
        sig = row.q_placebo < 0.05
        col = (SLATE if row.gap_std < 0 else CORAL) if row.robust else (fk.blend(SLATE, 0.45) if row.gap_std < 0 else fk.blend(CORAL, 0.45)) if sig else MID
        _wedge(ax, min(R_b0, R_b0 + v), max(R_b0, R_b0 + v), t0, t1, fc=col, ec="none", zorder=2)
        rq = R_q0 + (R_q1 - R_q0) * min(-np.log10(max(row.q_placebo, 1e-12)), qmax) / qmax
        x, y = _xy(rq, th)
        ax.scatter(x, y, s=6 if row.robust else 2.2, color=col if sig else GREY, linewidths=0, zorder=3)
        if row.robust:
            rob_lab.append((th, fk.attr_cn(k)))

    has_rob = set(S.sector[S.robust])
    short = {"香气·麦芽": "麦芽香", "香气·酒花": "酒花香", "香气·酯": "酯香", "口味·麦芽": "麦芽味", "口味·酒花": "酒花味", "口味·酯": "酯味", "口感与基本味": "口感", "香料与酸类": "香料与酸", "缺陷风味": "缺陷风味", "综合": "综合"}
    for sec in sorder:
        if sec in has_rob:
            continue
        name, colr, _ = fk.SECTORS[sec]
        t0, t1 = spans["S:" + str(sec)]
        _radial_text(ax, 0.958, (t0 + t1) / 2, short[name], fontsize=FS_T, color=colr)
    th0 = np.array([m for m, _ in rob_lab])
    th1 = fk.repel(th0, 3.0)
    for (m, lab), tl in zip(rob_lab, th1):
        ax.plot(*zip(_xy(R_id1 + 0.004, m), _xy(0.948, tl)), color=fk.blend(SLATE, 0.3), lw=0.45, zorder=2)
        _radial_text(ax, 0.955, tl, lab, fontsize=FS_T, color=SLATE, fontweight="bold")

    # ---- 刻度环：平均偏移的基线与 ±clip，显著性 q = 0.05
    tt = np.linspace(0, 360, 721)
    for r_, ls, c_ in ((R_b0, "-", INK), (R_q0 + (R_q1 - R_q0) * (-np.log10(0.05)) / qmax, (0, (2, 1.5)), CORAL)):
        x, y = _xy(r_, tt)
        ax.plot(x, y, color=c_, lw=0.45, ls=ls, zorder=2.5)

    # ---- 弦线：化合物功能组 → 稳健感官缺陷（全醇定价的解释量）
    rob = S.index[S.robust].tolist()
    P = DG[DG.attribute.isin(rob)].pivot(index="group", columns="attribute", values="joint_log")
    edges = [(g, at, P.at[g, at]) for g in P.index for at in rob if g in spans and P.at[g, at] >= chord_min]
    by_g = {}
    for g, at, v in sorted(edges, key=lambda e: -e[2]):
        by_g.setdefault(g, []).append((at, v))
    for g, lst in by_g.items():
        t0, t1 = spans[g]
        n = len(lst)
        for j, (at, v) in enumerate(lst):
            ts = t0 + (t1 - t0) * (j + 0.5) / n if t1 - t0 > 6 else (t0 + t1) / 2 + (j - (n - 1) / 2) * 0.6
            tt_ = pos["S:" + at][0]
            p1, p2 = np.array(_xy(R_ch, ts)), np.array(_xy(R_ch, tt_))
            path = Path([p1, p1 * 0.32, p2 * 0.32, p2], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
            ax.add_patch(PathPatch(path, fc="none", ec=BLOCK_COLOR[_block(g)], lw=0.35 + 5.0 * v, alpha=0.55, capstyle="round", zorder=4))

    # ---- 右侧说明栏：轨道示意、统计、色标与图例
    x0 = H / W_FULL + 0.008
    fig.text(x0, 0.975, "读图：由外向内", fontsize=FS, fontweight="bold", va="top")
    kx = fig.add_axes([x0, 0.655, 0.07, 0.28])
    kx.set_xlim(0, 1)
    kx.set_ylim(0, 1)
    kx.axis("off")
    # 轨道示意：自上而下对应由外向内
    rows_k = [(0.95, 0.04, "id"), (0.60, 0.33, "hm"), (0.36, 0.20, "bar"), (0.14, 0.15, "q"), (0.0, 0.08, "ch")]
    for y0, hgt, kind in rows_k:
        if kind == "id":
            kx.add_patch(plt.Rectangle((0, y0), 1, hgt, fc=TEAL, ec="none"))
        elif kind == "hm":
            vals = [-2.5, -1.2, -0.3, 0.6, -2.0, -0.8, 0.2, 1.1]
            for i, v in enumerate(vals):
                kx.add_patch(plt.Rectangle((0, y0 + i * hgt / 8 + (0.01 if i >= 4 else 0)), 1, hgt / 8 * 0.86, fc=cm(nrm(v)), ec="none"))
        elif kind == "bar":
            kx.add_patch(plt.Rectangle((0, y0), 1, hgt, fc=PANEL, ec="none"))
            for j, (h_, e_) in enumerate([(-0.8, 0.3), (-0.5, 0.25), (0.15, 0.3), (-0.9, 0.35), (-0.2, 0.3)]):
                xx = 0.1 + j * 0.18
                kx.add_patch(plt.Rectangle((xx, y0 + hgt / 2 - e_ * hgt / 2), 0.12, e_ * hgt, fc=LIGHT, ec="none"))
                kx.add_patch(plt.Rectangle((xx, y0 + hgt / 2), 0.12, h_ * hgt / 2, fc=SLATE if h_ < -0.4 else MID, ec="none"))
            kx.plot([0, 1], [y0 + hgt / 2] * 2, color=INK, lw=0.5)
        elif kind == "q":
            kx.add_patch(plt.Rectangle((0, y0), 1, hgt, fc=PANEL, ec="none"))
            kx.scatter([0.15, 0.35, 0.55, 0.75, 0.9], [y0 + hgt * f for f in (0.8, 0.2, 0.6, 0.15, 0.9)], s=3, color=[SLATE, GREY, SLATE, GREY, SLATE], linewidths=0)
            kx.plot([0, 1], [y0 + hgt * 0.33] * 2, color=CORAL, lw=0.4, ls=(0, (2, 1.5)))
        else:
            kx.plot(np.linspace(0, 1, 30), y0 + hgt * (1 - np.linspace(0, 1, 30) ** 2), color=TEAL, lw=1.2, alpha=0.6)
    labs = [(0.97, "① 功能组 / 评分卡分区"), (0.765, "② 8 款酒逐酒偏移"), (0.46, "③ 平均偏移与零分布"), (0.215, "④ 显著性 −log$_{10}$ q"), (0.04, "⑤ 弦线：定价贡献")]
    for y_, t_ in labs:
        kx.text(1.12, y_, t_, fontsize=FS_T - 0.3, va="center", ha="left", color=INK, transform=kx.transData, clip_on=False)
    n_sys, n_dn, n_up, n_rob = int(C.sys.sum()), int((C.sys & (C.gap_z < 0)).sum()), int((C.sys & (C.gap_z > 0)).sum()), int(S.robust.sum())
    fig.text(x0, 0.585, f"{n_sys}", fontsize=17, fontweight=300, va="top", color=INK)
    fig.text(x0 + 0.06, 0.572, f"/{len(C)} 化合物系统性偏移\n{n_dn} 降 · {n_up} 升", fontsize=FS_T, va="top", color=GREY, linespacing=1.15)
    fig.text(x0, 0.505, f"{n_rob}", fontsize=17, fontweight=300, va="top", color=SLATE)
    fig.text(x0 + 0.06, 0.492, f"/{len(S)} 感官属性稳健偏低", fontsize=FS_T, va="top", color=GREY)
    cax = fig.add_axes([x0 + 0.005, 0.385, 0.19, 0.016])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cm, norm=nrm, orientation="horizontal", ticks=[-3, -1.5, 0, 1.5, 3])
    cb.outline.set_visible(False)
    cax.set_xticklabels(["≤−3", "−1.5", "0", "1.5", "≥3"])
    cax.tick_params(labelsize=FS_T - 0.5, length=1.5, pad=1)
    cax.set_title("② 逐酒偏移（全醇标准差）", fontsize=FS_T, pad=2, loc="left")
    items = [(SLATE, "系统性 / 稳健偏低"), (CORAL, "系统性偏高"), (MID, "未达判据"), (LIGHT, "置换零分布 95%")]
    fig.text(x0, 0.31, "③ 平均偏移的颜色", fontsize=FS_T, va="center")
    for i, (c_, s_) in enumerate(items):
        y = 0.275 - 0.026 * i
        fig.patches.append(plt.Rectangle((x0 + 0.003, y - 0.0065), 0.014, 0.013, transform=fig.transFigure, fc=c_, ec="none"))
        fig.text(x0 + 0.024, y, s_, fontsize=FS_T, va="center")
    fig.text(x0, 0.150, "⑤ 弦线颜色：化合物块\n    线宽：解释量（标准化评分）", fontsize=FS_T, va="center", linespacing=1.15)
    for i, (c_, s_) in enumerate([(INK, "乙醇与热量"), (TEAL, "发酵副产物"), (MAUVE, "原料与工艺")]):
        y = 0.105 - 0.022 * i
        fig.lines.append(plt.Line2D([x0 + 0.003, x0 + 0.03], [y, y], transform=fig.transFigure, color=c_, lw=2.0, alpha=0.75))
        fig.text(x0 + 0.036, y, s_, fontsize=FS_T, va="center")
    for i, v in enumerate([0.1, 0.3, 0.6]):
        xx = x0 + 0.003 + 0.062 * i
        fig.lines.append(plt.Line2D([xx, xx + 0.035], [0.03, 0.03], transform=fig.transFigure, color=GREY, lw=0.35 + 5.0 * v, alpha=0.7, solid_capstyle="round"))
        fig.text(xx + 0.0175, 0.011, f"{v:g}", fontsize=FS_T - 0.5, ha="center", va="center", color=GREY)
    return fk.save(fig, out)


def fig_oncoprint(res="q1", out="paper/figs/fig_q1_fingerprint.png", lim=2.0):
    """8 款低/无醇啤酒的逐酒偏移图谱（OncoPrint / ComplexHeatmap 版式）。主热图：49 个系统性偏移化合物的逐酒浓度比（÷ 各自孪生，log10，
    截断在 ±lim）；列按功能组分块，顶部为 8 款酒的几何平均浓度比；行按甘油保留率分为“限制发酵”与“充分发酵”两组（与正文同一阈值 0.4）。
    右侧注释：9 项稳健感官缺陷的逐酒差距（卡面等级，相对孪生）、甘油保留率与酒精度。"""
    import fs_common as fc

    T = pd.read_csv(f"{res}/shift_table.csv", index_col=0)
    SG = pd.read_csv(f"{res}/sensory_gap.csv", index_col=0)
    PF = pd.read_csv(f"{res}/process_fingerprint.csv").set_index("beer")
    tw = np.load(f"{res}/twins.npz")
    D = fc.load_q1("log")
    lna = D["style"] == "Low/No alcohol"
    bid = D["X"].beer.values[lna].astype(int)
    L = pd.DataFrame(tw["G"][lna] * tw["sd"], index=bid, columns=T.index)  # 逐酒 log10(酒 ÷ 孪生)
    Gr = pd.DataFrame(tw["Gr"][lna], index=bid, columns=SG.index)  # 逐酒卡面差距（0–6 分制均分之差）
    C = T[T.systematic.astype(bool) & (T.group != "内标")].copy()
    med = T[T.group != "内标"].groupby("group").gap_z.median()
    gorder = [g for b in "EFR" for g in med[[_block(g) == b for g in med.index]].sort_values().index if g in set(C.group)]
    cols = [k for g in gorder for k in C[C.group == g].sort_values("gap_z").index]
    lo = PF[PF.glycerol_ratio < 0.4].sort_values("glycerol_ratio").index.tolist()
    hi = PF[PF.glycerol_ratio >= 0.4].sort_values("glycerol_ratio").index.tolist()
    rows = lo + hi
    rob = [a for a in ["alcohol", "aftertaste", "body", "bitternes", "co2", "overall", "A_hops_all", "A_hops_noble", "F_malt_cara"] if bool(SG.robust.get(a, False))]

    H = 3.55
    fig = plt.figure(figsize=(W_FULL, H))
    x0, x1 = 0.158, 0.668
    gap_c = 0.006
    ncol = len(cols)
    ngap = len(gorder) - 1
    cw = (x1 - x0 - gap_c * ngap) / ncol
    xs, xg = {}, {}
    cur = x0
    for g in gorder:
        ks = [k for k in cols if C.group[k] == g]
        xg[g] = (cur, cur + cw * len(ks))
        for k in ks:
            xs[k] = cur
            cur += cw
        cur += gap_c
    y_top, rh, split = 0.665, 0.052, 0.018
    ys = {b: y_top - rh * (i + 1) - (split if i >= len(lo) else 0) for i, b in enumerate(rows)}
    cm, nrm = fk.cmap_div(), mpl.colors.Normalize(-lim, lim)
    hm = fig.add_axes([0, 0, 1, 1], zorder=1)
    hm.set_xlim(0, 1)
    hm.set_ylim(0, 1)
    hm.axis("off")
    for b in rows:
        for k in cols:
            hm.add_patch(plt.Rectangle((xs[k], ys[b]), cw * 0.94, rh * 0.9, fc=cm(nrm(np.clip(L.at[b, k], -lim, lim))), ec="none"))
        hm.text(x0 - 0.008, ys[b] + rh * 0.45, f"酒 {b}（{PF.abv[b]:.1f}%）", fontsize=FS_T, ha="right", va="center")
    # 行分组条
    for grp, (lab, col) in ((lo, ("限制发酵", fk.blend(SLATE, 0.2))), (hi, ("充分发酵", TEAL))):
        yb, yt = ys[grp[-1]], ys[grp[0]] + rh * 0.9
        hm.add_patch(plt.Rectangle((0.024, yb), 0.006, yt - yb, fc=col, ec="none"))
        hm.text(0.016, (yb + yt) / 2, lab, fontsize=FS_T, rotation=90, ha="center", va="center", color=col)
    # 顶部注释：功能组色带 + 几何平均浓度比（log10）
    y_strip = y_top + 0.012
    for g in gorder:
        a_, b_ = xg[g]
        hm.add_patch(plt.Rectangle((a_, y_strip), b_ - a_ - cw * 0.06, 0.014, fc=BLOCK_COLOR[_block(g)], ec="none"))
        nm_ = {"乙酯及其他酯": "乙酯类", "酒花香气物": "酒花香气"}.get(g, GROUP_SHORT[g])
        hm.text((a_ + b_) / 2 - 0.002, y_strip + 0.02, nm_, fontsize=FS_T - 0.3, ha="left", va="center", rotation=78, rotation_mode="anchor", color=INK)
    bar = fig.add_axes([x0, y_strip + 0.105, x1 - x0, 0.14])
    for k in cols:
        v = np.log10(T.ratio_phys[k])
        bar.bar(xs[k] + cw * 0.47, v, width=cw * 0.8, color=SLATE if v < 0 else CORAL, linewidth=0)
    bar.axhline(0, color=INK, lw=0.5)
    bar.set_xlim(0, 1)
    bar.set_xlim(x0 - 0.0, x1)
    bar.set_ylim(-1.6, 1.1)
    bar.set_yticks([-1, 0, 1])
    bar.set_yticklabels(["0.1", "1", "10"])
    bar.set_xticks([])
    bar.spines["bottom"].set_visible(False)
    bar.tick_params(axis="y", labelsize=FS_T - 0.3, length=2, pad=1)
    bar.set_ylabel("几何平均\n÷ 孪生", fontsize=FS_T - 0.3, labelpad=2, linespacing=1.1)
    # 底部：代表性化合物的列名
    show = {"ethanol..v.v.": "乙醇", "ethyl_acetate": "乙酸乙酯", "ethyl_hexanoate": "己酸乙酯", "ethyl_octanoate": "辛酸乙酯", "isopentyl_acetate": "乙酸异戊酯", "isoamyl_alcohol": "异戊醇", "glycerol": "甘油", "acetaldehyde": "乙醛", "DMS": "二甲基硫", "lactic_acid.mg.L.": "乳酸", "GFS": "残糖", "X.E..2.nonenal": "反-2-壬烯醛", "X3.methylbutanal": "3-甲基丁醛", "CO2.PSI.": "CO$_2$"}
    yb0 = ys[rows[-1]] - 0.008
    placed = []
    for k, nm in show.items():  # 按优先次序标注，相邻过近的列名不重复标
        if k in xs and all(abs(xs[k] - x_) > 0.0175 for x_ in placed):
            placed.append(xs[k])
            hm.text(xs[k] + cw * 0.47, yb0, nm, fontsize=FS_T - 0.5, rotation=90, ha="center", va="top", color=INK)
    # 右侧注释一：稳健感官缺陷的逐酒差距（卡面等级）
    sx0, scw = 0.69, 0.0152
    cms = mpl.colors.LinearSegmentedColormap.from_list("def", [fk.blend(SLATE, 0.35, "#000000"), SLATE, SLATE_L, "#FAFAFA", CORAL_L])
    nrs = mpl.colors.Normalize(-3, 1)
    for j, a_ in enumerate(rob):
        for b in rows:
            hm.add_patch(plt.Rectangle((sx0 + j * scw, ys[b]), scw * 0.92, rh * 0.9, fc=cms(nrs(np.clip(Gr.at[b, a_], -3, 1))), ec="none"))
        hm.text(sx0 + j * scw + scw * 0.46, y_top + 0.012, fk.attr_cn(a_), fontsize=FS_T - 0.5, rotation=70, ha="left", va="bottom", rotation_mode="anchor")
    # 右侧注释二：甘油保留率（log 轴）与酒精度
    gx = fig.add_axes([sx0 + len(rob) * scw + 0.015, ys[rows[-1]], 0.065, y_top - ys[rows[-1]]])
    for b in rows:
        gx.barh(ys[b] + rh * 0.45, np.log10(PF.glycerol_ratio[b]) + 2, height=rh * 0.75, left=-2, color=TEAL if PF.glycerol_ratio[b] >= 0.4 else fk.blend(SLATE, 0.2), linewidth=0)
    gx.axvline(np.log10(0.4), color=INK, lw=0.5, ls=(0, (2, 1.5)))
    gx.set_ylim(ys[rows[-1]], y_top)
    gx.set_xlim(-1.6, 0.05)
    gx.set_xticks([-1, np.log10(0.4), 0])
    gx.set_xticklabels(["0.1", "0.4", "1"], fontsize=FS_T - 0.5)
    gx.set_yticks([])
    gx.spines["left"].set_visible(False)
    gx.tick_params(axis="x", length=1.5, pad=1)
    gx.set_title("甘油保留", fontsize=FS_T - 0.3, pad=2)
    ax2 = fig.add_axes([sx0 + len(rob) * scw + 0.095, ys[rows[-1]], 0.05, y_top - ys[rows[-1]]])
    for b in rows:
        ax2.barh(ys[b] + rh * 0.45, PF.abv[b], height=rh * 0.75, color=MID, linewidth=0)
    ax2.set_ylim(ys[rows[-1]], y_top)
    ax2.set_xlim(0, 4.2)
    ax2.set_xticks([0, 2, 4])
    ax2.set_xticklabels(["0", "2", "4"], fontsize=FS_T - 0.5)
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="x", length=1.5, pad=1)
    ax2.set_title("酒精度 %", fontsize=FS_T - 0.3, pad=2)
    # 图例
    c1 = fig.add_axes([0.13, 0.045, 0.18, 0.018])
    cb = mpl.colorbar.ColorbarBase(c1, cmap=cm, norm=nrm, orientation="horizontal", ticks=[-2, -1, 0, 1, 2])
    cb.outline.set_visible(False)
    c1.set_xticklabels(["≤0.01", "0.1", "1", "10", "≥100"])
    c1.tick_params(labelsize=FS_T - 0.5, length=1.5, pad=1)
    c1.set_title("逐酒浓度比（÷ 孪生）", fontsize=FS_T - 0.3, pad=2, loc="left")
    c2 = fig.add_axes([0.40, 0.045, 0.14, 0.018])
    cb2 = mpl.colorbar.ColorbarBase(c2, cmap=cms, norm=nrs, orientation="horizontal", ticks=[-3, -2, -1, 0, 1])
    cb2.outline.set_visible(False)
    c2.set_xticklabels(["≤−3", "−2", "−1", "0", "1"])
    c2.tick_params(labelsize=FS_T - 0.5, length=1.5, pad=1)
    c2.set_title("感官差距（卡面等级）", fontsize=FS_T - 0.3, pad=2, loc="left")
    fig.text(0.60, 0.07, f"行：甘油保留率以 0.4 为界分组\n列：{len(cols)} 个系统性偏移化合物，按功能组分块", fontsize=FS_T - 0.3, color=GREY, va="center", linespacing=1.2)
    return fk.save(fig, out)


def fig_upset_levers(res="q1", out="paper/figs/fig_q1_levers.png", top=18):
    """调控抓手的组合（UpSet 版式）。列：满足缺陷约束的组合中“六项缺陷平均收回比例”最高的 top 个，另加逐步路径上的两个较小组合，
    按收回比例降序；下方矩阵标出每个组合用了哪些抓手；上方为收回比例（竖线：自助法 95% 区间）；左侧为单个抓手单独使用的收回比例。
    虚线为把乙醇以外的全部化合物恢复到孪生水平时模型给出的收回比例（六项目标缺陷的平均），即不动乙醇时可调部分的总量。
    逐步路径（乙酯 → +酒花香气物 → +高级醇 → +甘油）以青绿色标出。数据：q1/design_plans.csv、q1/design_levers.csv、q1/decomp_summary_twin.csv。"""
    P = pd.read_csv(f"{res}/design_plans.csv")
    Lv = pd.read_csv(f"{res}/design_levers.csv").set_index("lever")
    F = P[P.feasible.astype(bool)].sort_values("gain_joint_log", ascending=False)
    path = ["乙酯及其他酯", "乙酯及其他酯 + 酒花香气物", "乙酯及其他酯 + 高级醇 + 酒花香气物", "乙酯及其他酯 + 高级醇 + 甘油 + 酒花香气物"]
    sel = pd.concat([F.head(top), F[F.levers.isin(path)]]).drop_duplicates("levers").sort_values("gain_joint_log", ascending=False)
    sets = [s.split(" + ") for s in sel.levers]
    used = sorted({x for s in sets for x in s}, key=lambda x: -Lv.gain_joint_log.get(x, -1))
    nC, nR = len(sel), len(used)
    on_path = sel.levers.isin(path).values
    step = {p_: i + 1 for i, p_ in enumerate(path)}
    H = 3.2
    fig = plt.figure(figsize=(W_FULL, H))
    xl, xr = 0.335, 0.985
    top_ax = fig.add_axes([xl, 0.50, xr - xl, 0.45])
    mat = fig.add_axes([xl, 0.115, xr - xl, 0.36], sharex=top_ax)
    xs = np.arange(nC)
    g, lo_, hi_ = (100 * sel[c].values for c in ("gain_joint_log", "gain_lo", "gain_hi"))
    Dd = pd.read_csv(f"{res}/decomp_summary_twin.csv").set_index("attribute").loc[["overall", "body", "aftertaste", "bitternes", "A_hops_all", "co2"]]
    adj = 100 * float(((Dd.F_log + Dd.R_log) / Dd.observed_gap).mean())  # 乙醇以外的化合物合计解释的比例
    cols = [TEAL if o else fk.blend(SLATE, 0.25) for o in on_path]
    top_ax.bar(xs, g, width=0.62, color=cols, linewidth=0, zorder=2)
    top_ax.vlines(xs, lo_, hi_, color=INK, lw=0.7, zorder=3)
    for x_, v, lv in zip(xs, g, sel.levers):
        if lv in step:
            top_ax.text(x_, hi_[x_] + 1.5, "①②③④"[step[lv] - 1], ha="center", va="bottom", fontsize=FS_T + 0.5, color=TEAL)
        top_ax.text(x_, v / 2, f"{v:.0f}", ha="center", va="center", fontsize=FS_T - 0.8, color="white")
    top_ax.axhline(adj, color=CORAL, lw=0.8, ls=(0, (4, 2)), zorder=1)
    top_ax.text(nC - 0.45, adj + 1.0, f"乙醇以外的化合物全部恢复到孪生水平：{adj:.0f}%", ha="right", va="bottom", fontsize=FS_T, color=CORAL)
    top_ax.set_ylim(0, 66)
    top_ax.set_yticks([0, 10, 20, 30, 40, 50, 60])
    top_ax.set_ylabel("六项缺陷平均\n收回比例（%）", labelpad=2, linespacing=1.15)
    top_ax.tick_params(axis="x", length=0, labelbottom=False)
    top_ax.spines["bottom"].set_visible(False)
    n_est = int(np.mean([ "乙酯及其他酯" in s for s in sets[:top]]) * top)
    assert n_est == top  # 图中文字的依据
    top_ax.text(nC - 0.45, 51.5, f"前 {top} 个可行组合全部含“乙酯及其他酯”", ha="right", va="top", fontsize=FS_T, color=INK)
    # 矩阵
    for i, lv in enumerate(used):
        if i % 2 == 0:
            mat.axhspan(i - 0.5, i + 0.5, color=PANEL, lw=0, zorder=0)
    for j, s in enumerate(sets):
        rr = [used.index(x) for x in s]
        c_ = TEAL if on_path[j] else INK
        mat.scatter([j] * nR, range(nR), s=14, color=LIGHT, linewidths=0, zorder=1)
        mat.plot([j, j], [min(rr), max(rr)], color=c_, lw=1.2, zorder=2)
        mat.scatter([j] * len(rr), rr, s=16, color=c_, linewidths=0, zorder=3)
    mat.set_ylim(nR - 0.5, -0.5)
    mat.set_xlim(-0.6, nC - 0.4)
    mat.set_yticks(range(nR))
    mat.set_yticklabels(used)
    mat.tick_params(axis="y", length=0, pad=3)
    mat.tick_params(axis="x", length=0, labelbottom=False)
    for sp in mat.spines.values():
        sp.set_visible(False)
    # 左侧：单个抓手单独使用的收回比例
    left = fig.add_axes([0.075, 0.115, 0.15, 0.36], sharey=mat)
    for i, lv in enumerate(used):
        v, a_, b_ = (100 * Lv.at[lv, c] for c in ("gain_joint_log", "gain_lo", "gain_hi"))
        left.barh(i, v, height=0.56, color=TEAL if lv in path[-1].split(" + ") else fk.blend(SLATE, 0.25), linewidth=0)
        left.hlines(i, a_, b_, color=INK, lw=0.6)
    left.axvline(0, color=INK, lw=0.5)
    left.invert_xaxis()
    left.set_xlim(30, -3)
    left.set_xticks([0, 10, 20, 30])
    left.tick_params(axis="y", left=False, labelleft=False)
    left.tick_params(axis="x", labelsize=FS_T, length=2)
    for sp in ("left", "top"):
        left.spines[sp].set_visible(False)
    left.spines["right"].set_visible(True)
    left.set_xlabel("单独使用（%）", fontsize=FS_T, labelpad=1)
    items = [(TEAL, "逐步路径 ①→④"), (fk.blend(SLATE, 0.25), "其他可行组合")]
    for i, (c_, s_) in enumerate(items):
        y = 0.93 - 0.045 * i
        fig.patches.append(plt.Rectangle((0.03, y - 0.008), 0.016, 0.016, transform=fig.transFigure, fc=c_, ec="none"))
        fig.text(0.052, y, s_, fontsize=FS_T, va="center")
    fig.lines.append(plt.Line2D([0.038, 0.038], [0.823, 0.857], transform=fig.transFigure, color=INK, lw=0.7))
    fig.text(0.052, 0.84, "自助法 95% 区间", fontsize=FS_T, va="center")
    return fk.save(fig, out)


# ---------------------------------------------------------------- 代谢通路图
PATH_NODES = {  # 字段: (显示名, x, y, 名字位置)；坐标为示意布局，通路依据酵母的中心碳代谢、Ehrlich 途径与酯合成（Pires 等 2014）
    "linalool": ("芳樟醇", 26, 58, "r"), "geraniol": ("香叶醇", 26, 51, "b"), "citronellol": ("香茅醇", 43, 51, "b"),
    "ethyl_decanoate": ("癸酸乙酯", 80, 58, "r"), "ethyl_octanoate": ("辛酸乙酯", 80, 51, "r"), "ethyl_hexanoate": ("己酸乙酯", 80, 44, "r"),
    "GFS": ("残糖", 7, 37, "b"), "acetaldehyde": ("乙醛", 41, 37, "b"), "ethanol..v.v.": ("乙醇", 58, 37, "b"), "ethyl_acetate": ("乙酸乙酯", 80, 37, "r"),
    "glycerol": ("甘油", 14, 28.5, "b"), "CO2.PSI.": ("CO$_2$", 32.5, 45, "t"), "lactic_acid.mg.L.": ("乳酸", 24, 28.5, "b"), "acetic_acid.g.L.": ("乙酸", 41, 28.5, "b"),
    "X3.methylbutanal": ("3-甲基丁醛", 24, 21, "b"), "isoamyl_alcohol": ("异戊醇", 41, 21, "b"), "isopentyl_acetate": ("乙酸异戊酯", 80, 21, "r"),
    "isobutanol": ("异丁醇", 41, 14, "b"), "isobutyl_acetate": ("乙酸异丁酯", 80, 14, "r"),
    "phenylacetaldehyde": ("苯乙醛", 24, 7, "b"), "phenethyl_acetate": ("乙酸苯乙酯", 80, 7, "r"),
    "DMS": ("DMS", 5, -4.6, "b"), "H2S": ("H$_2$S", 12.5, -4.6, "b"), "X2.3.butanedione": ("双乙酰", 20, -4.6, "b"), "X.E..2.nonenal": ("反-2-壬烯醛", 28.5, -4.6, "b"),
}
PATH_HIDDEN = {"pyr": ("丙酮酸", 24, 37), "accoa": ("乙酰辅酶 A", 58, 28.5), "aa": ("氨基酸", 7, 14), "fa": ("脂酰辅酶 A", 67.5, 51), "pea": ("苯乙醇", 41, 7)}
PATH_EDGES = [  # (起点, 终点, 标签, 样式)
    ("GFS", "pyr", "糖酵解", "-"), ("pyr", "acetaldehyde", "PDC", "-"), ("acetaldehyde", "ethanol..v.v.", "ADH", "-"), ("ethanol..v.v.", "ethyl_acetate", "", "-"), ("accoa", "ethyl_acetate", "ATF1", "-"),
    ("GFS@glyc", "glycerol", "GPD", "-"), ("pyr@co2", "CO2.PSI.", "", "-"), ("pyr", "lactic_acid.mg.L.", "", "-"), ("acetaldehyde", "acetic_acid.g.L.", "", "-"), ("acetic_acid.g.L.", "accoa", "", "-"),
    ("aa", "X3.methylbutanal", "转氨·脱羧", "-"), ("X3.methylbutanal", "isoamyl_alcohol", "ADH", "-"), ("isoamyl_alcohol", "isopentyl_acetate", "ATF1", "-"),
    ("aa", "isobutanol", "", "-"), ("isobutanol", "isobutyl_acetate", "", "-"), ("aa", "phenylacetaldehyde", "", "-"), ("phenylacetaldehyde", "pea", "", "-"), ("pea", "phenethyl_acetate", "", "-"),
    ("geraniol", "citronellol", "酵母还原", "-"), ("fa", "ethyl_hexanoate", "", "-"), ("fa", "ethyl_octanoate", "", "-"), ("fa", "ethyl_decanoate", "EEB1/EHT1", "-"), ("accoa", "fa", "", "-"),
    ("ethanol..v.v.", "fa@co", "", "--"),
]
PATH_RATIO = {"GFS": (0.6, 1.0), "ethanol..v.v.": (0.4, 1.0), "glycerol": (1.0, 1.0), "ethyl_acetate": (0.0, 1.0), "isoamyl_alcohol": (0.4, 1.0), "ethyl_hexanoate": (0.0, 1.0), "CO2.PSI.": (0.6, 0.0), "acetaldehyde": (0.4, 1.0), "isopentyl_acetate": (0.0, 1.0)}


def fig_pathway(res="q1", out="paper/figs/fig_q1_pathway.png", lim=2.0):
    """把系统性偏移放回酵母的代谢通路（示意布局）。每个已测化合物画成左右两半的圆：左半为 4 款限制发酵酒（甘油保留率 < 0.4）、
    右半为 4 款充分发酵酒相对各自孪生的平均浓度比（log10，截断 ±lim）；粗黑边 = 满足系统性偏移的五项判据；虚线圈 = 未测的中间体。
    编号 1–4 为抓手组合图中逐步路径的四个抓手所在位置。数据：q1/twins.npz、q1/shift_table.csv、q1/process_fingerprint.csv。"""
    import fs_common as fc
    from matplotlib.patches import Wedge, Circle, FancyArrowPatch, FancyBboxPatch

    T = pd.read_csv(f"{res}/shift_table.csv", index_col=0)
    PF = pd.read_csv(f"{res}/process_fingerprint.csv").set_index("beer")
    tw = np.load(f"{res}/twins.npz")
    D = fc.load_q1("log")
    lna = D["style"] == "Low/No alcohol"
    bid = D["X"].beer.values[lna].astype(int)
    L = pd.DataFrame(tw["G"][lna] * tw["sd"], index=bid, columns=T.index)
    lo = PF.index[PF.glycerol_ratio < 0.4]
    hi = PF.index[PF.glycerol_ratio >= 0.4]
    cm, nrm = fk.cmap_div(), mpl.colors.Normalize(-lim, lim)
    H = 4.15
    fig = plt.figure(figsize=(W_FULL, H))
    ax = fig.add_axes([0.0, 0.0, 0.855, 1.0])
    ax.set_xlim(-1.5, 95)
    ax.set_ylim(-11, 65)
    ax.set_aspect("equal")
    ax.axis("off")
    rn = 2.25
    pt = 72 / 25.0  # 数据单位 → 磅的粗略换算（用于箭头收缩）

    def P(k):
        if k == "GFS@glyc":
            return (14, 37)
        if k == "pyr@co2":
            return (32.5, 37)
        if k == "fa@co":
            return (73.5, 51)
        if k in PATH_NODES:
            return PATH_NODES[k][1:3]
        return PATH_HIDDEN[k][1:]

    mods = [((1, 24.5), (63, 24), "中心碳代谢与产气", (2.2, 47.8)), ((1, 2.0), (46, 22), "Ehrlich 途径", (2.2, 23.6)), ((73, 3.0), (20.5, 58.5), "酯合成", (83, 62.6)), ((15.5, 47.6), (35, 14.8), "酒花萜烯", (16.4, 61.8)), ((1, -10.8), (34.5, 11.6), "缺陷相关物质（均未升高）", (2.2, 0.4))]
    for (x0, y0), (w, h), lab, (tx, ty) in mods:
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=PANEL, ec="none", zorder=0))
        ax.text(tx, ty, lab, fontsize=FS_T - 0.2, color=GREY, ha="left" if lab != "酯合成" else "center", va="top" if lab != "酯合成" else "bottom")
    ax.text(83, -0.6, "乙酸酯 = 醇 + 乙酰辅酶 A（ATF1）\n乙酯 = 脂酰辅酶 A + 乙醇（EEB1/EHT1）", fontsize=FS_T - 1.0, color=GREY, ha="center", va="top", linespacing=1.2)

    for a_, b_, lab, sty in PATH_EDGES:
        (x0, y0), (x1, y1) = P(a_), P(b_)
        sh0 = 0 if "@" in a_ else (rn * 0.62 + 0.5 if a_ in PATH_HIDDEN else rn + 0.5)
        sh1 = 0 if "@" in b_ else (rn * 0.62 + 0.6 if b_ in PATH_HIDDEN else rn + 0.6)
        con = "arc3,rad=0.0"
        if a_ == "aa" and y1 != y0:
            con = "angle3,angleA=90,angleB=0" if y1 > y0 else "angle3,angleA=-90,angleB=0"
        if a_ == "accoa" and b_ == "fa":
            con = "arc3,rad=-0.35"
        if a_ == "accoa" and b_ == "ethyl_acetate":
            con = "arc3,rad=0.15"
        if a_ == "fa":
            con = "arc3,rad=0.0"
        if sty == "--":
            con = "arc3,rad=-0.3"
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>" if sty == "-" else "-", mutation_scale=5.5, color=GREY, lw=0.7, ls="-" if sty == "-" else (0, (2.5, 1.5)), shrinkA=sh0 * pt, shrinkB=sh1 * pt, connectionstyle=con, zorder=1))
        if lab:
            if a_ == "fa":
                ax.text((x0 + x1) / 2 + 1.0, (y0 + y1) / 2 + 1.6, lab, fontsize=FS_T - 1.0, color=GREY, ha="center", va="bottom", rotation=26, zorder=2)
            elif x0 == x1:
                ax.text(x0 - 0.9, (y0 + y1) / 2, lab, fontsize=FS_T - 1.0, color=GREY, ha="right", va="center", zorder=2)
            else:
                ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.0, lab, fontsize=FS_T - 1.0, color=GREY, ha="center", va="bottom", zorder=2)
    ax.text(71.0, 46.2, "+ 乙醇", fontsize=FS_T - 1.0, color=GREY, ha="center", va="top")
    for k, (nm, x, y) in PATH_HIDDEN.items():
        ax.add_patch(Circle((x, y), rn * 0.62, fc="white", ec=MID, lw=0.7, ls=(0, (2, 1.2)), zorder=3))
        if k == "fa":
            ax.text(x - 1.8, y + rn * 0.62 + 0.4, nm, fontsize=FS_T - 0.8, color=GREY, ha="center", va="bottom", zorder=4)
        else:
            ax.text(x, y - rn * 0.62 - 0.5, nm, fontsize=FS_T - 0.8, color=GREY, ha="center", va="top", zorder=4)
    for k, (nm, x, y, where) in PATH_NODES.items():
        vlo, vhi = float(L.loc[lo, k].mean()), float(L.loc[hi, k].mean())
        ax.add_patch(Wedge((x, y), rn, 90, 270, fc=cm(nrm(np.clip(vlo, -lim, lim))), ec="none", zorder=3))
        ax.add_patch(Wedge((x, y), rn, 270, 450, fc=cm(nrm(np.clip(vhi, -lim, lim))), ec="none", zorder=3))
        sys_ = bool(T.systematic.get(k, False))
        ax.add_patch(Circle((x, y), rn, fc="none", ec=INK if sys_ else MID, lw=1.1 if sys_ else 0.6, zorder=4))
        ax.plot([x, x], [y - rn, y + rn], color="white", lw=0.5, zorder=4)
        if where == "b":
            ax.text(x, y - rn - 0.5, nm, fontsize=FS_T - 0.3, color=INK, ha="center", va="top", zorder=5)
        elif where == "t":
            ax.text(x, y + rn + 0.4, nm, fontsize=FS_T - 0.3, color=INK, ha="center", va="bottom", zorder=5)
        else:
            ax.text(x + rn + 0.6, y, nm, fontsize=FS_T - 0.3, color=INK, ha="left", va="center", zorder=5)
        if k in PATH_RATIO:
            r_ = T.ratio_phys[k]
            dx, dy = PATH_RATIO[k]
            hot = r_ > 1.5
            txt = f"×{r_:.2f}" + ("  糖未被消耗" if hot else "")
            ax.text(x + (rn + 0.4) * np.sign(dx) if dx else x, y + rn + 0.3 if dy else y - rn - 0.3, txt, fontsize=FS_T - 1.0, color=CORAL if hot else GREY, ha="left" if dx > 0 else ("right" if dx < 0 else "center"), va="bottom" if dy else "top", zorder=5)
    badges = [("1", 87.5, 61.5), ("2", 20.5, 56.0), ("3", 46.5, 17.5), ("4", 8.6, 27.6)]
    for t_, x, y in badges:
        ax.add_patch(Circle((x, y), 1.55, fc=TEAL, ec="none", zorder=6))
        ax.text(x, y - 0.05, t_, fontsize=FS_T - 0.5, color="white", ha="center", va="center", fontweight="bold", zorder=7)
    # 右侧说明
    lx = fig.add_axes([0.862, 0.58, 0.125, 0.30])
    lx.set_xlim(0, 10)
    lx.set_ylim(0, 10)
    lx.set_aspect("equal")
    lx.axis("off")
    lx.add_patch(Wedge((5, 6.4), 2.3, 90, 270, fc=cm(nrm(-1.5)), ec="none"))
    lx.add_patch(Wedge((5, 6.4), 2.3, 270, 450, fc=cm(nrm(-0.4)), ec="none"))
    lx.add_patch(Circle((5, 6.4), 2.3, fc="none", ec=INK, lw=1.1))
    lx.plot([5, 5], [4.1, 8.7], color="white", lw=0.6)
    lx.text(2.4, 6.4, "限制\n发酵", fontsize=FS_T - 0.5, ha="right", va="center", linespacing=1.1)
    lx.text(7.6, 6.4, "充分\n发酵", fontsize=FS_T - 0.5, ha="left", va="center", linespacing=1.1)
    lx.text(5, 3.2, "粗黑边：系统性偏移\n虚线圈：未测中间体", fontsize=FS_T - 0.8, ha="center", va="top", color=GREY, linespacing=1.2)
    cax = fig.add_axes([0.872, 0.455, 0.11, 0.017])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cm, norm=nrm, orientation="horizontal", ticks=[-2, -1, 0, 1, 2])
    cb.outline.set_visible(False)
    cax.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    cax.tick_params(labelsize=FS_T - 1.0, length=1.5, pad=1)
    cax.set_title("÷ 孪生（组内几何均值）", fontsize=FS_T - 0.6, pad=2)
    fig.text(0.868, 0.37, "灰字 ×：8 款酒合计\n的浓度比", fontsize=FS_T - 0.8, color=GREY, va="top", linespacing=1.15)
    fig.add_artist(Circle((0.878, 0.255), 0.009, transform=fig.transFigure, fc=TEAL, ec="none"))
    fig.text(0.893, 0.255, "抓手 1–4：抓手\n组合图中的逐步\n路径", fontsize=FS_T - 0.8, color=INK, va="center", linespacing=1.15)
    return fk.save(fig, out)
