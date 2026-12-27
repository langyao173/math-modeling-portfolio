"""模型检验图：两问的结论对设计选择的稳健性（只读结果文件，不做计算以外的推断）。

fig_robust —— (a) 问题一：49 个系统性偏移在 7 个设计变体与 8 次去一刀切下的方向与显著性；
              (b) 问题二：被遮单元格的留出重构 R² 随收缩强度 γ 的变化。
"""
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import figkit as fk
from figkit import INK, GREY, MID, LIGHT, PANEL, TEAL, SLATE, CORAL, SLATE_L, CORAL_L, FS, FS_S, FS_T, W_FULL

VARIANTS = [  # 与正文、附录表的次序一致
    ("winsor4", "匹配特征 ±4 SD 截尾"),
    ("phys", "物理量尺度匹配"),
    ("sour150", "酸啤界限 150 mg/L"),
    ("sour1000", "酸啤界限 1000 mg/L"),
    ("lam0.1", "惩罚强度 λ = 0.1"),
    ("lam1", "惩罚强度 λ = 1"),
    ("seed2", "更换置换种子"),
]
NAMED = {"ethanol..v.v.": "乙醇", "ethyl_acetate": "乙酸乙酯", "glycerol": "甘油", "isoamyl_alcohol": "异戊醇", "acetaldehyde": "乙醛", "DMS": "二甲基硫", "CO2.PSI.": "CO$_2$", "GFS": "残糖"}


def robust_matrix(q1="q1", rob="q1_robust"):
    """主设计的系统性偏移（按偏移升序）在各次复算中的偏移值 G 与是否仍达标 S（行：7 个变体 + 8 次刀切）。"""
    st = pd.read_csv(f"{q1}/shift_table.csv", index_col=0)
    sy = st[st.systematic].sort_values("gap_z")
    G, S, rows = [], [], []
    for v, lab in VARIANTS:
        t = pd.read_csv(f"{rob}/{v}/shift_table.csv", index_col=0).loc[sy.index]
        G.append(t.gap_z.values), S.append(t.systematic.values.astype(bool)), rows.append(lab)
    jk = pd.read_csv(f"{rob}/jackknife_chem.csv", index_col=0).loc[sy.index]
    beers = [c[len("gap_drop_"):] for c in jk.columns if c.startswith("gap_drop_")]
    for b in beers:
        G.append(jk[f"gap_drop_{b}"].values), S.append((jk[f"q_drop_{b}"] < 0.05).values), rows.append(b)
    return sy, np.array(G), np.array(S), rows, len(VARIANTS)


def fig_robust(q1="q1", rob="q1_robust", q2="q2", out="paper/figs/fig_checks.png"):
    sy, G, S, rows, nv = robust_matrix(q1, rob)
    main = sy.gap_z.values
    n, nr = len(main), len(G)
    flips = int((np.sign(G) != np.sign(main)).sum())
    assert flips == 0  # 图题与正文：方向无一改变
    summ = pd.read_csv(f"{rob}/summary.csv").set_index("variant")
    assert all(int(S[i].sum()) == int(summ.n_common[v]) for i, (v, _) in enumerate(VARIANTS))

    W, H = W_FULL, 2.62
    fig = plt.figure(figsize=(W, H))
    bg = fk.bare(fig.add_axes([0, 0, 1, 1]))
    bg.set_xlim(0, W), bg.set_ylim(0, H), bg.patch.set_alpha(0)
    axin = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    col = lambda g: SLATE if g < 0 else CORAL

    # ------------------------------------------------------------ (a) 上：主设计的偏移与 15 次复算的范围
    x0, cw = 1.16, 0.0625
    mw = cw * n
    y_top, ch = H - 0.34, 0.70
    ax = axin(x0, y_top - ch, mw, ch)
    lo, hi = -6.3, 3.5
    ax.set_xlim(-0.5, n - 0.5), ax.set_ylim(lo, hi)
    ax.axhline(0, color=INK, lw=0.6, zorder=1)
    gmin, gmax = np.minimum(G.min(0), main), np.maximum(G.max(0), main)
    for j in range(n):
        c = col(main[j])
        ax.plot([j, j], [max(gmin[j], lo), gmax[j]], color=fk.blend(c, 0.45), lw=1.5, solid_capstyle="butt", zorder=2)
        if main[j] > lo:
            ax.plot(j, main[j], "o", ms=2.3, mfc=c, mec="white", mew=0.3, zorder=3)
        else:  # 超出坐标范围：在下沿标出数值
            ax.plot(j, lo + 0.25, marker="v", ms=3.0, mfc=c, mec="none", zorder=3, clip_on=False)
    ax.set_xticks([]), ax.set_yticks([-6, -4, -2, 0, 2])
    ax.tick_params(axis="y", labelsize=FS_T, length=2, pad=1.5)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_ylabel("相对孪生的偏移\n（标准差）", fontsize=FS_T, labelpad=2, linespacing=1.15)
    # 具名化合物：文字排在零线上方，引线指向各自的点
    idx = {k: list(sy.index).index(k) for k in NAMED if k in sy.index}
    neg = sorted([k for k in idx if main[idx[k]] < 0], key=lambda k: idx[k])
    x_next = -0.2
    for k in neg:  # 自左向右依次排开，文字宽度按字符数估计（列宽为单位）
        j = idx[k]
        lab = NAMED[k] + (f" {main[j]:.1f}".replace("-", "−") if main[j] <= lo else "")
        wid = sum(1.42 if ord(ch) > 0x2E7F else 0.78 for ch in lab.replace("$", "").replace("_", ""))
        x_t = max(j + 0.9, x_next) if j < n - 8 else j - wid / 2
        x_next = x_t + wid + 1.3
        y_dot = max(main[j], lo + 0.55)
        ax.plot([j, j, x_t + 0.4], [y_dot + 0.3, 0.5, 1.02], color=MID, lw=0.4, zorder=1)
        ax.text(x_t, 1.12, lab, fontsize=FS_T - 0.3, color=INK, ha="left", va="bottom")
    for k in [k for k in idx if main[idx[k]] > 0]:
        j = idx[k]
        ax.plot([j, j], [main[j] - 0.3, -0.95], color=MID, lw=0.4, zorder=1)
        ax.text(j, -1.05, NAMED[k], fontsize=FS_T - 0.3, color=INK, ha="center", va="top")
    ax.text(0.60, 0.0, "0", transform=ax.transAxes, fontsize=17, fontweight="bold", color=INK, ha="right", va="bottom")
    ax.text(0.615, 0.20, f"/ {n * nr} 格改变方向", transform=ax.transAxes, fontsize=FS, color=INK, ha="left", va="bottom")
    ax.text(0.615, 0.03, f"{int(S.sum())} 格（{100 * S.mean():.1f}%）仍达标", transform=ax.transAxes, fontsize=FS_T, color=GREY, ha="left", va="bottom")
    fk.panel(ax, "a", f"问题一：{n} 个系统性偏移在 {nr} 次复算中的方向与显著性", dx=-78, dy=9)

    # ------------------------------------------------------------ (a) 下：复算矩阵（行 = 一次复算，列 = 化合物）
    rv, rj, gap = 0.094, cw, 0.05
    y = y_top - ch - 0.08
    ys = []
    for i in range(nr):
        h = rv if i < nv else rj
        if i == nv:
            y -= gap
        y -= h
        ys.append((y, h))
        for j in range(n):
            c = col(G[i, j])
            if S[i, j]:
                bg.add_patch(Rectangle((x0 + j * cw + 0.006, y + 0.006), cw - 0.012, h - 0.012, fc=c, ec="none"))
            else:
                bg.add_patch(Rectangle((x0 + j * cw + 0.009, y + 0.009), cw - 0.018, h - 0.018, fc="white", ec=c, lw=0.55))
        if i < nv:
            bg.text(x0 - 0.06, y + h / 2, rows[i], fontsize=FS_T, color=INK, ha="right", va="center")
            bg.text(x0 + mw + 0.07, y + h / 2, f"{int(S[i].sum())}", fontsize=FS_T, color=INK, ha="left", va="center")
    bg.text(x0 + mw + 0.07, ys[0][0] + rv + 0.02, f"保持数\n（共 {n}）", fontsize=FS_T - 0.5, color=GREY, ha="left", va="bottom", linespacing=1.1)
    yj0, yj1 = ys[-1][0], ys[nv][0] + rj
    bg.text(x0 - 0.06, (yj0 + yj1) / 2, f"逐一去掉一款酒\n（{nr - nv} 次刀切）", fontsize=FS_T, color=INK, ha="right", va="center", linespacing=1.2)
    bg.plot([x0 + mw + 0.045] * 2, [yj0 + 0.01, yj1 - 0.01], color=MID, lw=0.6)
    bg.text(x0 + mw + 0.08, (yj0 + yj1) / 2, f"{int(S[nv:].all(0).sum())} 个\n{nr - nv} 次\n全保持", fontsize=FS_T - 0.5, color=INK, ha="left", va="center", linespacing=1.15)
    yv0, yv1 = ys[nv - 1][0], ys[0][0] + rv
    bg.text(0.06, (yv0 + yv1) / 2, "设计变体", fontsize=FS_T, color=GREY, ha="left", va="center", rotation=90)
    # 图例
    yl, xl = yj0 - 0.17, x0
    for c, lab, dx in ((SLATE, "低于孪生", 0.0), (CORAL, "高于孪生", 0.62)):
        bg.add_patch(Rectangle((xl + dx, yl), 0.075, 0.075, fc=c, ec="none"))
        bg.text(xl + dx + 0.11, yl + 0.037, lab, fontsize=FS_T, color=INK, va="center")
    bg.add_patch(Rectangle((xl + 1.36, yl), 0.075, 0.075, fc=GREY, ec="none"))
    bg.text(xl + 1.47, yl + 0.037, "该次复算仍达标", fontsize=FS_T, color=INK, va="center")
    bg.add_patch(Rectangle((xl + 2.29, yl + 0.004), 0.067, 0.067, fc="white", ec=GREY, lw=0.55))
    bg.text(xl + 2.40, yl + 0.037, "未达标，方向不变", fontsize=FS_T, color=INK, va="center")

    # ------------------------------------------------------------ (b) 收缩强度的灵敏度
    g = pd.read_csv(f"{q2}/gamma_sensitivity.csv")
    g = g[g.gamma >= 0.05]
    sel = [round(float(np.load(f)["gamma"]), 2) for f in sorted(__import__("glob").glob(f"{q2}/pred/main_r*f*.npz"))]
    assert len(set(sel)) == 1  # 各外层训练折选出同一个值
    gs = sel[0]
    bx = axin(5.14, yj0 + 0.07, 0.86, y_top - (yj0 + 0.07))
    ylo, yhi = 0.22, 0.615
    bx.set_xlim(0.02, 0.64), bx.set_ylim(ylo, yhi)
    bx.axvspan(0.02, 0.075, color=fk.blend(CORAL, 0.86), lw=0)
    bx.text(0.047, yhi - 0.008, "发散区", fontsize=FS_T - 0.3, color=CORAL, ha="center", va="top", rotation=90)
    bx.axvspan(0.3, 0.5, color=PANEL, lw=0)
    bx.text(0.40, yhi - 0.008, "平台", fontsize=FS_T, color=GREY, ha="center", va="top")
    shades = {0.3: fk.blend(TEAL, 0.45), 0.5: TEAL, 0.7: fk.blend(TEAL, 0.38, "#000000")}
    for rate, c in shades.items():
        d = g[np.isclose(g.rate, rate)].sort_values("gamma")
        ok = d.recon_r2 > ylo
        bx.plot(d.gamma[ok], d.recon_r2[ok], "-o", color=c, lw=1.1, ms=2.6, mec="white", mew=0.3, zorder=3)
        if (~ok).any():  # 发散的点：折线向下穿出坐标区
            a, b = d[~ok].iloc[-1], d[ok].iloc[0]
            bx.plot([a.gamma + 0.012, b.gamma], [ylo, b.recon_r2], "-", color=c, lw=1.1, zorder=2)
        e = d.iloc[-1]
        bx.text(0.625, e.recon_r2 + (0.004 if rate != 0.5 else 0.0), f"{int(rate * 100)}%", fontsize=FS_T, color=c, ha="left", va="center", clip_on=False)
    bx.text(0.625, yhi - 0.03, "缺失率", fontsize=FS_T - 0.5, color=GREY, ha="left", va="center", clip_on=False)
    bx.axvline(gs, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=1)
    bx.text(gs + 0.012, ylo + 0.012, f"折内选定\nγ = {gs:g}", fontsize=FS_T - 0.3, color=INK, ha="left", va="bottom", linespacing=1.15)
    bx.set_xticks([0.2, 0.4, 0.6]), bx.set_xticks([0.1, 0.3, 0.5], minor=True)
    bx.tick_params(which="minor", length=1.5)
    bx.set_yticks([0.3, 0.4, 0.5, 0.6])
    bx.tick_params(labelsize=FS_T, length=2, pad=1.5)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.set_xlabel("收缩强度 γ", fontsize=FS_T, labelpad=2)
    bx.set_ylabel("被遮单元格的留出重构 $R^2$", fontsize=FS_T, labelpad=2)
    fk.panel(bx, "b", "问题二：γ 的灵敏度", dx=-30, dy=9)
    return fk.save(fig, out)
