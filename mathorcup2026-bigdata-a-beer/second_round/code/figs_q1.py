"""问题一的论文图（纯 matplotlib；只读取 q1/ 与 q1_robust/ 下的结果文件，不重新计算）。每个函数返回 figure 并存为 PNG。"""

import json, os
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
import figkit as fk
from figkit import INK, GREY, MID, LIGHT, PANEL, TEAL, SLATE, MAUVE, CORAL, AMBER, TEAL_L, SLATE_L, MAUVE_L, CORAL_L, FS, FS_S, FS_T, W_FULL

GROUP_SHORT = {
    "乙醇与热量": "乙醇",
    "甘油": "甘油",
    "硫化物": "硫化物",
    "CO2": "CO$_2$",
    "乙酯及其他酯": "乙酯及其他酯",
    "乙酸酯": "乙酸酯",
    "酸与pH": "酸",
    "羰基与老化物": "羰基",
    "高级醇": "高级醇",
    "糖与浸出物": "残糖",
    "麦芽基质": "麦芽",
    "苦味物质": "苦味",
    "酒花香气物": "酒花香气物",
    "香料物": "香料物",
    "酚类": "酚类",
    "热负荷标志物": "热负荷",
    "其他": "其他",
}
F_GROUPS = ["乙酯及其他酯", "乙酸酯", "高级醇", "甘油", "硫化物", "羰基与老化物", "酸与pH", "CO2", "糖与浸出物"]  # 与 q1_decomp 的 F 块一致


def _block(g):
    return "E" if g == "乙醇与热量" else "F" if g in F_GROUPS else "R"


BLOCK_COLOR = {"E": INK, "F": TEAL, "R": MAUVE}


def _hdr_fill(ax, xy, levels=(0.9, 0.5), colors=(PANEL, LIGHT), pad=0.15, n=160):
    """供体的二维核密度最高密度区（HDR）：按点的密度分位取等高线阈值，画出 90% 与 50% 区域。"""
    from scipy.stats import gaussian_kde

    k = gaussian_kde(xy.T)
    lo, hi = xy.min(0), xy.max(0)
    span = hi - lo
    gx, gy = np.meshgrid(np.linspace(lo[0] - pad * span[0], hi[0] + pad * span[0], n), np.linspace(lo[1] - pad * span[1], hi[1] + pad * span[1], n))
    dens = k(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    at = k(xy.T)
    for lev, c in zip(levels, colors):
        ax.contourf(gx, gy, dens, levels=[np.quantile(at, 1 - lev), dens.max() * 1.01], colors=[c], zorder=0)


def _twin_space(ax, Gm, key, info, xlab, ylab, lim):
    don, l, t = Gm[f"{key}_donor"], Gm[f"{key}_lna"], Gm[f"{key}_twin"]
    _hdr_fill(ax, don)
    ax.scatter(don[:, 0], don[:, 1], s=2.2, color=GREY, alpha=0.55, linewidths=0, zorder=1)
    for (x0, y0), (x1, y1) in zip(t, l):
        fk.arrow(ax, (x0, y0), (x1, y1), color=CORAL, lw=0.75, ms=5.0, z=3, shrinkA=2.2, shrinkB=2.6)
    ax.scatter(t[:, 0], t[:, 1], s=13, facecolors="white", edgecolors=SLATE, linewidths=0.8, zorder=4)
    ax.scatter(l[:, 0], l[:, 1], s=13, color=CORAL, edgecolors="white", linewidths=0.35, zorder=5)
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlab, labelpad=1.5)
    ax.set_ylabel(ylab, labelpad=1.5)
    ev = info[key]["ev12"]
    return ev


def fig_twin(res="q1", out="paper/figs/fig_q1_twin.png"):
    """合成孪生的识别逻辑。a：孪生匹配所用的 6 项处理前特征；b：从未参与匹配的 95 项发酵产物。两空间的坐标轴都是 198 款洁净全醇供体的
    前两个主成分（只用供体定轴），浅色区为供体的 50% / 90% 最高密度区，箭头从孪生指向低/无醇酒本身。c：8 款酒相对孪生的平均位移
    （均方根，标准差单位）与随机 8 款供体的置换零分布（B = 20000）。数据：q1/geometry.npz、q1/geometry.json（q1_geometry.py）。"""
    import fs_common as fc

    Gm = np.load(f"{res}/geometry.npz")
    info = json.load(open(f"{res}/geometry.json"))
    H = 2.62
    fig = plt.figure(figsize=(W_FULL, H))
    a = fig.add_axes([0.068, 0.215, 0.27, 0.62])
    b = fig.add_axes([0.418, 0.215, 0.27, 0.62])
    ev_a, ev_b = info["pre"]["ev12"], info["ferm"]["ev12"]
    chem = list(fc.load_q1("log")["chem"])
    cols = Gm["ferm_cols"]
    v2 = Gm["ferm_V"][1]
    named = [(v2[i], fc.CHEM_CN[chem[c]]) for i, c in enumerate(cols) if chem[c] in fc.CHEM_CN]
    top = [n for _, n in sorted(named, key=lambda t_: -t_[0])[:3]]  # 主成分 2 上载荷最大的已命名化合物（低/无醇的位移主要沿此轴）
    _twin_space(a, Gm, "pre", info, f"主成分 1（{100 * ev_a[0]:.0f}%）", f"主成分 2（{100 * ev_a[1]:.0f}%）", ((-4.2, 4.9), (-3.6, 4.0)))
    _twin_space(b, Gm, "ferm", info, f"主成分 1（{100 * ev_b[0]:.0f}%）", f"主成分 2（{100 * ev_b[1]:.0f}%）", ((-8.0, 17.0), (-21.5, 8.0)))
    b.text(1.025, 0.5, "↑ " + "、".join(top) + " 等更高", transform=b.transAxes, rotation=90, fontsize=FS_T, color=GREY, ha="left", va="center")
    a.text(0.03, 0.97, "孪生与原酒几乎重合", transform=a.transAxes, fontsize=FS_T, color=SLATE, ha="left", va="top")
    b.text(0.97, 0.97, "孪生落在供体云内\n原酒整体下移", transform=b.transAxes, fontsize=FS_T, color=CORAL, ha="right", va="top", linespacing=1.2)
    fk.panel(a, "a", f"处理前特征（匹配用的 {info['pre']['n_features']} 项）", dx=-30, dy=6)
    fk.panel(b, "b", f"发酵产物（未参与匹配的 {info['ferm']['n_features']} 项）", dx=-30, dy=6)

    # c：两空间的置换零分布（对数轴）
    c = fig.add_axes([0.772, 0.215, 0.215, 0.62])
    bins = np.logspace(np.log10(0.005), np.log10(20), 78)
    for key, lab, y0 in (("pre", "处理前特征", 1.22), ("ferm", "发酵产物", 0.0)):
        h, e = np.histogram(Gm[f"{key}_null"], bins=bins)
        h = h / h.max() * 0.72
        xs = np.repeat(e, 2)[1:-1]
        ys = y0 + np.repeat(h, 2)
        c.fill_between(xs, y0, ys, color=LIGHT, lw=0, zorder=1)
        c.plot(xs, ys, color=GREY, lw=0.5, zorder=2)
        c.plot([bins[0], bins[-1]], [y0, y0], color=INK, lw=0.5, zorder=2)
        q95 = info[key]["null_q95"]
        c.plot([q95, q95], [y0, y0 + 0.80], color=GREY, lw=0.6, ls=(0, (2, 1.4)), zorder=2)
        obs, p = info[key]["obs_rms"], info[key]["p"]
        c.plot([obs, obs], [y0, y0 + 0.88], color=CORAL, lw=1.4, zorder=3, solid_capstyle="butt")
        ptxt = r"$p<10^{-4}$" if p < 1e-4 else f"$p={p:.2f}$"
        if key == "pre":
            c.text(obs, y0 + 0.93, f"{obs:.2f}, {ptxt}", fontsize=FS_T, color=CORAL, ha="left", va="bottom")
            c.text(bins[-1] / 1.15, y0 + 0.40, lab, fontsize=FS_T, color=INK, ha="right", va="center")
        else:
            c.text(obs * 1.15, y0 + 0.86, f"{obs:.2f}\n{ptxt}", fontsize=FS_T, color=CORAL, ha="left", va="top", linespacing=1.15)
            c.text(bins[0] * 1.15, y0 + 0.40, lab, fontsize=FS_T, color=INK, ha="left", va="center")
    c.set_xscale("log")
    c.set_xlim(bins[0], bins[-1])
    c.set_xticks([0.01, 0.1, 1, 10])
    c.set_xticklabels(["0.01", "0.1", "1", "10"])
    c.set_ylim(-0.06, 2.42)
    c.set_yticks([])
    c.spines["left"].set_visible(False)
    c.set_xlabel("平均位移的均方根（标准差）", labelpad=1.5)
    fk.panel(c, "c", "位移与置换零分布", dx=-6, dy=6)

    # 图例（a、b 共用）
    items = [("lna", "低/无醇啤酒"), ("twin", "全醇合成孪生"), ("arrow", "位移：原酒 − 孪生"), ("don", "洁净全醇供体（浅色：50% / 90% 密度区）")]
    x = 0.068
    for kind, s in items:
        if kind == "lna":
            fig.lines.append(plt.Line2D([x + 0.006], [0.045], transform=fig.transFigure, marker="o", ms=3.6, color=CORAL, mec="white", mew=0.35, lw=0))
        elif kind == "twin":
            fig.lines.append(plt.Line2D([x + 0.006], [0.045], transform=fig.transFigure, marker="o", ms=3.6, mfc="white", mec=SLATE, mew=0.8, lw=0))
        elif kind == "arrow":
            fig.patches.append(mpl.patches.FancyArrowPatch((x - 0.004, 0.045), (x + 0.018, 0.045), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=5, color=CORAL, lw=0.75))
        else:
            fig.patches.append(plt.Rectangle((x - 0.002, 0.033), 0.016, 0.024, transform=fig.transFigure, fc=LIGHT, ec="none"))
            fig.lines.append(plt.Line2D([x + 0.006], [0.045], transform=fig.transFigure, marker="o", ms=1.6, color=GREY, lw=0))
        fig.text(x + 0.024, 0.045, s, fontsize=FS_T, va="center", ha="left")
        x += 0.024 + 0.0125 * len(s) + 0.03
    return fk.save(fig, out)


def fig_sensory(res="q1", out="paper/figs/fig_q1_sensory.png", phys="q1_robust/phys"):
    """a: 9 项稳健缺陷的幅度（两种匹配尺度；50 项属性的全貌见 Circos 图的感官环）；
    b: 不依赖孪生的苦味检验——洁净全醇啤酒的“苦味值→感知苦味”保序曲线与 8 款低/无醇啤酒。"""
    import fs_common as fc
    from sklearn.isotonic import IsotonicRegression

    S = pd.read_csv(f"{res}/sensory_gap.csv", index_col=0)
    Sp = pd.read_csv(f"{phys}/sensory_gap.csv", index_col=0)
    rob = S.robust.astype(bool)
    fig = plt.figure(figsize=(W_FULL, 2.3))

    # a: 稳健缺陷的幅度
    R = S[rob & (S.lna_raw06 < S.twin_raw06)].copy()
    R["g_log"] = R.twin_raw06 - R.lna_raw06
    R["g_phys"] = (Sp.twin_raw06 - Sp.lna_raw06).reindex(R.index)
    R = R.sort_values("g_log", ascending=False)
    b = fig.add_axes([0.135, 0.19, 0.29, 0.64])
    yy = np.arange(len(R))
    b.barh(yy, R.g_log, height=0.62, color=CORAL, linewidth=0, zorder=2)
    b.scatter(R.g_phys, yy, marker="|", s=55, color=INK, linewidths=1.2, zorder=4)
    for y_, v in zip(yy, R.g_log):
        b.text(v + 0.06, y_, f"{v:.1f}", va="center", ha="left", fontsize=FS_T, color=GREY)
    b.set_yticks(yy)
    b.set_yticklabels([fk.attr_cn(k_) for k_ in R.index])
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_ylim(len(R) - 0.4, -0.6)
    b.set_xlim(0, 3.3)
    b.set_xticks([0, 1, 2, 3])
    b.set_xlabel("孪生 − 低/无醇（卡面等级）", labelpad=1.5)
    b.text(3.3, len(R) - 2.0, "竖线：按物理量尺度\n匹配的孪生", fontsize=FS_T, color=GREY, ha="right", va="center", linespacing=1.2)
    fk.panel(None, "a", "稳健缺陷的幅度", fig=fig, xy=(0.012, 0.93))

    # b: 苦味的剂量—反应
    D = fc.load_q1()
    T = np.load(f"{res}/twins.npz")
    info = json.load(open(f"{res}/bitter_check.json"))["specs"]["card_iso_clean"]
    ibu = 10 ** T["Xc"][:, D["chem"].index("bitterness")]
    yb = D["raw_mean"]["bitternes"].values.astype(float)
    clean = T["clean"]
    lna = D["style"] == "Low/No alcohol"
    iso = IsotonicRegression(out_of_bounds="clip").fit(np.log10(ibu[clean]), yb[clean])
    xs = np.linspace(np.log10(max(ibu[clean].min(), 0.5)), np.log10(ibu[clean].max()), 200)
    c = fig.add_axes([0.605, 0.19, 0.37, 0.64])
    c.scatter(ibu[clean], yb[clean], s=5, color=MID, linewidths=0, zorder=2)
    c.plot(10**xs, iso.predict(xs), color=SLATE, lw=1.4, zorder=3)
    for x_, y_ in zip(ibu[lna], yb[lna]):
        c.plot([x_, x_], [y_, float(iso.predict([np.log10(x_)])[0])], color=CORAL, lw=0.8, zorder=3)
    c.scatter(ibu[lna], yb[lna], s=17, color=CORAL, zorder=4, linewidths=0)
    c.set_xlim(-2, float(ibu[clean].max()) + 3)
    c.set_ylim(-0.1, float(max(yb[clean].max(), yb[lna].max())) + 0.25)
    c.set_yticks([0, 2, 4])
    c.set_xlabel("苦味值（定标值）", labelpad=1.5)
    c.set_ylabel("感知苦味（卡面等级）")
    c.text(float(ibu[clean].max()) + 1, 0.15, f"同等苦味值下低 {abs(info['mean_resid']):.2f} 级\n{info['n_negative']}/8 款为负，p < 0.001", fontsize=FS_T, color=CORAL, ha="right", va="bottom", linespacing=1.25)
    c.text(2, 4.95, "洁净全醇酒与保序拟合", fontsize=FS_T, color=SLATE, ha="left", va="top")
    fk.panel(None, "b", "同样的苦味值，尝起来更不苦", fig=fig, xy=(0.50, 0.93))
    return fk.save(fig, out)


BLOCKS = [("E", "乙醇与热量", INK), ("F", "发酵副产物", TEAL), ("R", "原料与工艺", MAUVE)]


def fig_decomp(res="q1", out="paper/figs/fig_q1_decomp.png", attrs=("alcohol", "aftertaste", "bitternes", "body", "A_hops_all", "co2", "A_esters_all", "overall")):
    """a: 感官差距的三块分解（全醇定价的岭回归，对数尺度联合估计）、乙醇份额的识别区间与未解释部分；
    b: 把全醇定价模型用到 8 款低/无醇啤酒的实测化学成分上，预测评分与实测评分逐酒对照。"""
    D = pd.read_csv(f"{res}/decomp_summary_twin.csv").set_index("attribute").loc[list(attrs)]
    fig = plt.figure(figsize=(W_FULL, 2.95))
    a = fig.add_axes([0.105, 0.225, 0.515, 0.655])
    yy = np.arange(len(D))
    left = np.zeros(len(D))
    for key, lab, col in BLOCKS:
        v = D[f"{key}_log"].clip(lower=0).values
        a.barh(yy, v, left=left, height=0.5, color=col, linewidth=0, zorder=2, label=lab)
        left += v
    un = (D.observed_gap.values - left).clip(min=0)
    a.barh(yy, un, left=left, height=0.5, color="white", edgecolor=CORAL, linewidth=0.7, hatch="//////", zorder=2, label="未解释")
    a.scatter(D.observed_gap, yy, marker="|", s=150, color=CORAL, linewidths=1.6, zorder=5, label="实测差距")
    for y_, (k_, r) in zip(yy, D.iterrows()):
        a.plot([r.E_min, r.E_max], [y_ + 0.4] * 2, color=INK, lw=0.9, zorder=3, solid_capstyle="butt")
        for x_ in (r.E_min, r.E_max):
            a.plot([x_] * 2, [y_ + 0.34, y_ + 0.46], color=INK, lw=0.9, zorder=3)
        p = r.p_unexplained_log
        s = f"{r.unexplained_log:+.2f}" + ("（p<0.001）" if p < 0.001 else f"（p={p:.2f}）")
        a.text(max(r.observed_gap, left[y_]) + 0.06, y_, s, va="center", ha="left", fontsize=FS_T, color=CORAL if p < 0.05 else GREY, fontweight="bold" if p < 0.05 else "normal")
    a.plot([], [], color=INK, lw=0.9, label="乙醇份额的识别区间")
    a.set_yticks(yy)
    a.set_yticklabels([fk.attr_cn(k_) for k_ in D.index])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_ylim(len(D) - 0.3, -0.6)
    a.set_xlim(-0.3, 3.3)
    a.set_xticks([0, 1, 2, 3])
    a.set_xlabel("全醇孪生 − 低/无醇（标准化评分单位）", labelpad=2)
    a.text(3.3, -0.62, "未解释部分", fontsize=FS_T, color=GREY, ha="right", va="bottom")
    h, l = a.get_legend_handles_labels()
    o = [l.index(s) for s in ("乙醇与热量", "发酵副产物", "原料与工艺", "未解释", "实测差距", "乙醇份额的识别区间")]
    a.legend([h[i] for i in o], [l[i] for i in o], loc="upper left", bbox_to_anchor=(-0.2, -0.2), ncol=6, handletextpad=0.35, columnspacing=0.9, borderaxespad=0, fontsize=FS_T, handlelength=1.1)
    fk.panel(None, "a", "差距被哪一块化合物“定价”", fig=fig, xy=(0.012, 0.935))

    E = pd.read_csv(f"{res}/extrapolation_per_beer.csv")
    b = fig.add_axes([0.725, 0.225, 0.255, 0.655])
    sets = [("alcohol", "酒精感", SLATE, "o"), ("body", "酒体", TEAL, "s"), ("aftertaste", "余味", CORAL, "^"), ("overall", "综合评价", MAUVE, "D")]
    lim = (-3.2, 0.6)
    b.plot(lim, lim, color=MID, lw=0.7, zorder=1)
    for k_, lab, col, mk in sets:
        b.scatter(E[f"{k_}_pred_log"], E[f"{k_}_obs"], s=15, color=col, marker=mk, linewidths=0, zorder=3, label=lab)
    b.set_xlim(*lim)
    b.set_ylim(*lim)
    b.set_xticks([-3, -2, -1, 0])
    b.set_yticks([-3, -2, -1, 0])
    b.set_aspect("equal", adjustable="box")
    b.set_xlabel("模型预测的评分", labelpad=2)
    b.set_ylabel("实测评分", labelpad=2)
    b.text(-3.05, 0.42, "实测高于预测", fontsize=FS_T, color=GREY, ha="left", va="center")
    b.text(0.5, -3.05, "实测低于预测", fontsize=FS_T, color=GREY, ha="right", va="center")
    b.legend(loc="upper left", bbox_to_anchor=(-0.32, -0.2), ncol=4, handletextpad=0.1, columnspacing=0.6, borderaxespad=0, fontsize=FS_T, markerscale=1.1)
    fk.panel(None, "b", "逐酒外推检验", fig=fig, xy=(0.672, 0.935))
    return fk.save(fig, out)


