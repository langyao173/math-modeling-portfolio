"""问题二的论文图（纯 matplotlib；只读取 q2/ 下的结果文件，不重新计算）。每个函数返回 figure 并存为 PNG。"""

import glob, json
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
import figkit as fk
from figkit import INK, GREY, MID, LIGHT, PANEL, TEAL, SLATE, MAUVE, CORAL, AMBER, TEAL_L, SLATE_L, MAUVE_L, CORAL_L, FS, FS_S, FS_T, W_FULL

DASH = (0, (3, 1.6))
ORIGINS = [("Yeast", "酵母代谢", TEAL), ("Hops", "酒花来源", SLATE), ("Malt", "麦芽", AMBER), ("Spices", "香料", MAUVE), ("Others", "其他", GREY)]


def _origin_order(meta):
    """231 个检测项按来源排序（同一来源内常规理化指标在前，其余定标项次之）。返回各项的来源、常规理化标记、定标标记与排序下标。"""
    org = meta.origin_paper.fillna("Others").replace({"Wild flora": "Others", "Internal standard solution": "Others"}).values
    rank = {k_: i for i, (k_, _, _) in enumerate(ORIGINS)}
    cal = meta.calibrated_sheet_available.values.astype(bool)
    routine = meta.calibrated.values == "yes"
    return org, routine, cal, np.lexsort((~cal, ~routine, [rank[v] for v in org]))


def fig_attr(res="q2", tag="main", out="paper/figs/fig_q2_attr.png"):
    """a: 40 项感官属性的留出 R²（无缺失）对评审团信度（逐人记录对半、Spearman–Brown 校正；q2_attr_ceiling.py），
    对角线为信度给出的上限，标注为两者在 40 项属性上的秩相关；b: 四路基学习器与融合的宏 R²（无缺失与缺失 70%）；c: 三项任务的留出融合权重（15 个外层训练折的平均）。"""
    S = pd.read_csv(f"{res}/{tag}_summary.csv").set_index("group")
    Rl = pd.read_csv(f"{res}/attr_reliability.csv", index_col=0)
    info = json.load(open(f"{res}/attr_reliability.json"))
    Rl["sector"] = [fk.sector_of(k_) for k_ in Rl.index]
    fam = {0: ("麦芽", SLATE), 3: ("麦芽", SLATE), 1: ("酒花", TEAL), 4: ("酒花", TEAL), 2: ("酯", MAUVE), 5: ("酯", MAUVE), 6: ("口感与基本味", CORAL), 7: ("香料与酸类", AMBER), 8: ("缺陷风味", GREY), 9: ("综合", INK)}
    H = 3.5
    fig = plt.figure(figsize=(W_FULL, H))
    ax = fig.add_axes([0.085, 0.205, 0.45, 0.45 * W_FULL / H * 0.82])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.82)
    ax.set_aspect("equal", adjustable="box")
    xx = np.linspace(0, 1, 50)
    ax.fill_between(xx, xx, 0.82, color=PANEL, lw=0, zorder=0)
    ax.plot([0, 0.82], [0, 0.82], color=INK, lw=0.8, zorder=1)
    ax.text(0.04, 0.79, "对角线：评审团信度给出的上限，其上方不可达", fontsize=FS_T - 0.3, color=GREY, ha="left", va="top")
    for sec_, g_ in Rl.groupby("sector"):
        ax.scatter(g_.reliability, g_.r2_0, s=17, color=fam[sec_][1], edgecolors="white", linewidths=0.4, zorder=3)
    lab_pos = [  # (属性组, 文字位置, 对齐)：相邻的两项合并成一条标注，引线指向两点的中点
        (["acidity"], (0.905, 0.765), "right", "、"),
        (["lactic"], (0.878, 0.674), "left", "、"),
        (["bitternes", "acetic"], (0.815, 0.598), "right", "、"),
        (["F_hops_all", "F_malt_all"], (0.855, 0.497), "left", "\n"),
        (["A_hops_woody"], (0.17, 0.16), "left", "、"),
        (["F_esters_flower"], (0.192, 0.072), "left", "、"),
        (["A_esters_flower"], (0.28, 0.03), "left", "、"),
    ]
    for ks, (tx, ty), ha, sep in lab_pos:
        ks = [k_ for k_ in ks if k_ in Rl.index]
        if not ks:
            continue
        x0, y0 = Rl.loc[ks, "reliability"].mean(), Rl.loc[ks, "r2_0"].mean()
        ax.annotate(sep.join(fk.attr_cn(k_) for k_ in ks), (x0, y0), (tx, ty), fontsize=FS_T, ha=ha, va="center", color=INK, linespacing=1.15, arrowprops=dict(arrowstyle="-", color=MID, lw=0.5, shrinkA=1, shrinkB=3))
    from scipy.stats import spearmanr

    rho = float(spearmanr(Rl.reliability, Rl.r2_0)[0])
    ax.text(0.05, 0.62, f"ρ = {rho:.2f}", fontsize=17, fontweight=300, color=TEAL, ha="left", va="center")
    ax.text(0.05, 0.545, "信度与 R² 的秩相关\n评审团越一致，预测越准", fontsize=FS_T, color=INK, ha="left", va="top", linespacing=1.3)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("评审团均分的信度（对半相关经 Spearman–Brown 校正）", labelpad=2)
    ax.set_ylabel("留出 R²（无缺失）", labelpad=2)
    seen, x = [], 0.085
    for sec_ in sorted(Rl.sector.unique()):
        nm, col = fam[sec_]
        if nm in seen:
            continue
        seen.append(nm)
        fig.lines.append(plt.Line2D([x + 0.005], [0.031], transform=fig.transFigure, marker="o", ms=3.8, color=col, mec="white", mew=0.4, lw=0))
        fig.text(x + 0.016, 0.031, nm, fontsize=FS_T, va="center", ha="left")
        x += 0.016 + 0.0118 * len(nm) + 0.026
    fk.panel(ax, "a", "可预测性随评审团信度升高（40 项属性）", dx=-34, dy=8)

    comps = [("r2_t40", "融合（本文）", TEAL), ("r2_t40_et", "极端随机树", SLATE), ("r2_t40_krr", "核岭回归", SLATE), ("r2_t40_card", "评分卡图岭回归", SLATE), ("r2_t40_style", "风格后验均值", SLATE)]
    b = fig.add_axes([0.745, 0.565, 0.235, 0.325])
    for i, (c_, name, col) in enumerate(comps):
        v0, v7 = S.loc["mcar00", c_], S.loc["mcar70", c_]
        b.plot([v7, v0], [i, i], color=fk.blend(col, 0.55), lw=2.2, solid_capstyle="round", zorder=2)
        b.scatter(v0, i, s=20, color=col, zorder=4, linewidths=0)
        b.scatter(v7, i, s=17, facecolors="white", edgecolors=col, linewidths=1.0, zorder=4)
        b.text(v0 + 0.006, i, f"{v0:.3f}", fontsize=FS_T, color=GREY, va="center", ha="left")
    b.set_yticks(range(len(comps)))
    b.set_yticklabels([c_[1] for c_ in comps])
    b.get_yticklabels()[0].set_fontweight("bold")
    b.get_yticklabels()[0].set_color(TEAL)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_ylim(len(comps) - 0.5, -0.6)
    b.set_xlim(0.14, 0.285)
    b.set_xticks([0.15, 0.20, 0.25])
    b.set_xlabel("宏 R²（实心：无缺失；空心：缺失 70%）", labelpad=2, fontsize=FS_T, x=0.3)
    fk.panel(None, "b", "单路与融合", fig=fig, xy=(0.575, 0.948))

    fs = sorted(glob.glob(f"{res}/pred/{tag}_r*f*.npz"))
    wr = np.mean([np.load(f)["w_reg"] for f in fs], 0)
    wc = np.mean([np.load(f)["w_cls"] for f in fs], 0)
    wf = np.mean([np.load(f)["w_flt"][0] for f in fs], 0)
    rows = [("感官评分", wr, ["树", "核岭", "图岭", "风格"]), ("风格判定", wc, ["树", "判别", "逻辑"]), ("缺陷风险", wf, ["树", "逻辑", "预测分布"])]
    pal = [TEAL, SLATE, MAUVE, AMBER]
    c = fig.add_axes([0.745, 0.115, 0.235, 0.25])
    for i, (name, w, labs) in enumerate(rows):
        left = 0.0
        for j, (wj, lab) in enumerate(zip(w, labs)):
            c.barh(i, wj, left=left, height=0.62, color=pal[j], linewidth=0, zorder=2)
            if wj >= 0.14:
                c.text(left + wj / 2, i, f"{lab} {100 * wj:.0f}", ha="center", va="center", fontsize=FS_T - 0.5, color="white", zorder=3)
            left += wj
    c.set_yticks(range(len(rows)))
    c.set_yticklabels([r_[0] for r_ in rows])
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    c.set_ylim(len(rows) - 0.5, -0.6)
    c.set_xlim(0, 1)
    c.set_xticks([0, 0.5, 1])
    c.set_xticklabels(["0", "50", "100"])
    c.set_xlabel("留出融合权重（%）", labelpad=2, fontsize=FS_T)
    fk.panel(None, "c", "融合权重", fig=fig, xy=(0.575, 0.415))
    return fk.save(fig, out)


def fig_fault(res="q2", tag="main", out="paper/figs/fig_q2_fault.png"):
    """a: 校准（可靠性图）——按预测概率五等分，横轴为组内平均预测概率（横线：Venn–Abers 概率区间），纵轴为实际发生率（竖线：Wilson 95% 区间）；
    b: 决策曲线——按模型送检、全部送检、都不送检的净收益随阈值的变化（q2_decision.py）；c: 各类缺陷的 AUC 与评审团对半一致性上限。"""
    R = pd.read_csv(f"{res}/{tag}_detail_reliab.csv")
    S = pd.read_csv(f"{res}/{tag}_summary.csv").set_index("group")
    ceil = json.load(open(f"{res}/fault_panel_ceiling.json"))
    DC = pd.read_csv(f"{res}/decision_curve.csv")
    di = json.load(open(f"{res}/decision_curve.json"))
    fig = plt.figure(figsize=(W_FULL, 2.55))
    light = fk.blend(TEAL, 0.5)
    # a：可靠性图
    a = fig.add_axes([0.07, 0.205, 0.235, 0.235 * W_FULL / 2.55])
    a.plot([0, 0.6], [0, 0.6], color=INK, lw=0.7, zorder=1)
    a.text(0.585, 0.555, "完美校准", fontsize=FS_T - 0.3, color=GREY, rotation=45, ha="right", va="top", rotation_mode="anchor")
    for g, col, face, lab, dx in (("mcar00", TEAL, TEAL, "无缺失", -0.004), ("mcar70", light, "white", "缺失 70%", 0.004)):
        r = R[R.group == g].sort_values("bin")
        n, k = r.n.values, r.event_rate.values * r.n.values
        z = 1.96
        cen = (k + z**2 / 2) / (n + z**2)
        half = z * np.sqrt(k * (n - k) / n + z**2 / 4) / (n + z**2)
        x = r.p_mean.values + dx
        a.vlines(x, cen - half, cen + half, colors=fk.blend(col, 0.35), lw=0.8, zorder=2)
        a.hlines(r.event_rate.values, r.p0.values + dx, r.p1.values + dx, colors=col, lw=1.6, zorder=3)
        a.scatter(x, r.event_rate.values, s=16, facecolors=face, edgecolors=col, linewidths=1.0, zorder=4, label=lab)
    a.set_xlim(0, 0.6)
    a.set_ylim(0, 0.6)
    a.set_xticks([0, 0.2, 0.4, 0.6])
    a.set_yticks([0, 0.2, 0.4, 0.6])
    a.set_xticklabels(["0", "20", "40", "60"])
    a.set_yticklabels(["0", "20", "40", "60"])
    a.set_xlabel("预测的缺陷概率（%）", labelpad=2)
    a.set_ylabel("实际发生率（%）", labelpad=2)
    a.legend(loc="upper left", fontsize=FS_T, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)
    fk.panel(a, "a", "概率校准", dx=-30, dy=6)

    # b：决策曲线
    b = fig.add_axes([0.40, 0.205, 0.30, 0.235 * W_FULL / 2.55])
    d0, d7 = DC[DC.scenario == "mcar00"], DC[DC.scenario == "mcar70"]
    lo, hi = di["mcar00"]["t_lo_005"], di["mcar00"]["t_hi_005"]
    b.axvspan(lo, hi, color=TEAL_L, alpha=0.55, lw=0, zorder=0)
    b.axhline(0, color=INK, lw=0.8, zorder=2)
    b.plot(d0.threshold, d0.nb_all, color=GREY, lw=1.0, zorder=2)
    b.plot(d7.threshold, d7.nb_model, color=light, lw=1.2, ls=DASH, zorder=3)
    b.plot(d0.threshold, d0.nb_model, color=TEAL, lw=1.6, zorder=4)
    prev, tm, gm = di["prevalence"], di["mcar00"]["t_max_gain"], di["mcar00"]["nb_max_gain"]
    nbm = float(np.interp(tm, d0.threshold, d0.nb_model))
    b.annotate("", xy=(tm, nbm), xytext=(tm, max(float(np.interp(tm, d0.threshold, d0.nb_all)), 0)), arrowprops=dict(arrowstyle="<->", color=CORAL, lw=0.8, mutation_scale=5, shrinkA=0, shrinkB=0), zorder=5)
    b.text(tm + 0.045, 0.088, f"阈值 {tm:.2f}：每 100 批\n净多查出 {100 * gm:.1f} 批\n真缺陷", fontsize=FS_T, color=CORAL, ha="left", va="center", linespacing=1.15)
    b.plot([tm + 0.004, tm + 0.04], [nbm * 0.6, 0.088], color=CORAL, lw=0.5, zorder=5)
    b.text(0.06, -0.034, "都不送检", fontsize=FS_T - 0.3, color=INK, ha="left", va="top")
    b.text(0.115, 0.155, "全部送检", fontsize=FS_T - 0.3, color=GREY, ha="left", va="bottom")
    b.text(0.495, 0.195, "按模型送检（无缺失）", fontsize=FS_T - 0.3, color=TEAL, ha="right", va="top")
    b.text(0.495, 0.172, "按模型送检（缺失 70%）", fontsize=FS_T - 0.3, color=light, ha="right", va="top")
    b.text((lo + hi) / 2, -0.062, f"模型占优：{lo:.2f}–{hi:.2f}", fontsize=FS_T - 0.3, color=TEAL, ha="center", va="bottom")
    b.set_xlim(0.05, 0.5)
    b.set_ylim(-0.07, 0.2)
    b.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    b.set_yticks([0, 0.05, 0.1, 0.15, 0.2])
    b.set_xlabel("送检阈值（预测概率）", labelpad=2)
    b.set_ylabel("净收益（每批）", labelpad=2)
    fk.panel(b, "b", "决策曲线：何时值得按模型送检", dx=-30, dy=6)

    items = [("任一缺陷", "fault_auc"), ("4VG", "auc_X4vg"), ("双乙酰", "auc_diacetyl"), ("DMS", "auc_dms"), ("纸板味", "auc_t2n"), ("陈酒花", "auc_stale_hops")]
    items = [(n, k_) for n, k_ in items if np.isfinite(S.loc["mcar00", k_])]
    b = fig.add_axes([0.805, 0.205, 0.18, 0.235 * W_FULL / 2.55])
    c0, sd = ceil["split_half_auc"], ceil["split_half_auc_sd"]
    b.axvline(0.5, color=MID, lw=0.7, zorder=1)
    b.fill_betweenx([-0.45, 0.45], c0 - sd, c0 + sd, color=CORAL_L, linewidth=0, zorder=1)
    b.plot([c0, c0], [-0.45, 0.45], color=CORAL, lw=1.0, zorder=2)
    b.text(c0, -0.62, f"评审团上限 {c0:.2f}", color=CORAL, fontsize=FS_T - 0.3, va="bottom", ha="center")
    for i, (n, k_) in enumerate(items):
        v0, v7 = S.loc["mcar00", k_], S.loc["mcar70", k_]
        b.plot([v0, v7], [i, i], color=fk.blend(TEAL, 0.55), lw=2.2, solid_capstyle="round", zorder=3)
        b.scatter(v0, i, s=22, color=TEAL, zorder=5, linewidths=0)
        b.scatter(v7, i, s=18, facecolors="white", edgecolors=TEAL, linewidths=1.0, zorder=5)
        b.text(min(v0, v7) - 0.028, i, f"{v0:.2f}", fontsize=FS_T, color=GREY, va="center", ha="right")
    b.text(0.502, len(items) - 0.42, "随机水平", fontsize=FS_T, color=GREY, ha="left", va="center")
    b.set_yticks(range(len(items)))
    b.set_yticklabels([n for n, _ in items])
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_ylim(len(items) - 0.2, -0.7)
    b.set_xlim(0.47, 0.85)
    b.set_xticks([0.5, 0.6, 0.7, 0.8])
    b.set_xlabel("AUC（空心：缺失 70%）", labelpad=2)
    fk.panel(b, "c", "判别力与上限", dx=-30, dy=6)
    return fk.save(fig, out)


def fig_blocks(res="q2", tag="main", out="paper/figs/fig_q2_blocks.png"):
    """a: 六种检测方案各自测了哪些字段（231 个字段按来源排序；深色 = 已测）；b: 各方案相对“全部检测”保留的性能（%）。"""
    import fs_common as fc

    meta = fc.load_q1()["meta"]
    S = pd.read_csv(f"{res}/{tag}_summary.csv").set_index("group")
    names = ORIGINS
    org, routine, cal, o = _origin_order(meta)
    rows = [
        ("mcar00", "全部 231 项", np.zeros(len(meta), bool)),
        ("blk_calibrated70", "仅定标的 70 项", ~cal),
        ("blk_no_hops", "不测酒花来源物", org == "Hops"),
        ("blk_no_yeast", "不测酵母代谢物", org == "Yeast"),
        ("blk_no_hops_spices", "不测酒花与香料", np.isin(org, ["Hops", "Spices"])),
        ("blk_routine23", "仅常规理化 23 项", ~routine),
    ]
    fig = plt.figure(figsize=(W_FULL, 2.4))
    a = fig.add_axes([0.205, 0.2, 0.46, 0.585])
    n = len(meta)
    for i, (_, lab, miss) in enumerate(rows):
        m = miss[o]
        for j, (k_, _, col) in enumerate(names):
            sel = (org[o] == k_) & ~m
            a.bar(np.where(sel)[0], 0.66, bottom=i - 0.33, width=1.0, color=col, linewidth=0, zorder=2)
        a.bar(np.where(m)[0], 0.66, bottom=i - 0.33, width=1.0, color=LIGHT, linewidth=0, zorder=1)
        a.text(n + 3, i, f"{int((~m).sum())}", fontsize=FS_T, color=GREY, va="center", ha="left")
    start = 0
    for k_, lab, col in names:
        cnt = int((org == k_).sum())
        a.plot([start + 0.6, start + cnt - 0.6], [-0.72, -0.72], color=col, lw=2.0, solid_capstyle="butt", clip_on=False)
        a.text(start + cnt / 2, -0.92, f"{lab} {cnt}" if cnt > 40 else lab, fontsize=FS_T, color=col, ha="center", va="bottom")
        start += cnt
    a.text(n + 3, -0.92, "已测", fontsize=FS_T, color=GREY, ha="left", va="bottom")
    a.set_yticks(range(len(rows)))
    a.set_yticklabels([r_[1] for r_ in rows])
    a.set_ylim(len(rows) - 0.5, -0.6)
    a.set_xlim(-0.5, n + 14)
    fk.bare(a)
    a.set_yticks(range(len(rows)))
    a.set_yticklabels([r_[1] for r_ in rows])
    a.tick_params(length=0)
    fk.panel(None, "a", "检测方案：测了哪些字段", fig=fig, xy=(0.012, 0.91))

    b = fig.add_axes([0.745, 0.2, 0.235, 0.585], sharey=a)
    b.axvline(100, color=INK, lw=0.6, zorder=1)
    mk = [("r2_t40", "感官 R²", "o", TEAL), ("acc", "风格准确率", "s", SLATE), ("fault_auc", "缺陷 AUC", "^", CORAL)]
    for i, (g, _, _) in enumerate(rows):
        vals = [100 * S.loc[g, k_] / S.loc["mcar00", k_] for k_, *_ in mk]
        b.plot([min(vals), max(vals)], [i, i], color=LIGHT, lw=2.4, solid_capstyle="round", zorder=2)
        for v, (k_, lab, m_, col) in zip(vals, mk):
            b.scatter(v, i, s=17, marker=m_, color=col, linewidths=0, zorder=4, label=lab if i == 0 else None)
    plt.setp(b.get_yticklabels(), visible=False)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_xlim(76, 104)
    b.set_xticks([80, 90, 100])
    b.set_xlabel("相对全部检测保留的性能（%）", labelpad=2)
    b.legend(loc="lower left", bbox_to_anchor=(-0.1, 1.0), ncol=3, handletextpad=0.05, columnspacing=0.5, fontsize=FS_T, borderaxespad=0.2)
    fk.panel(None, "b", "保留的性能", fig=fig, xy=(0.705, 0.91))
    return fk.save(fig, out)


DEMO_BATCH = "demo6_beer45_blk_no_hops"  # 正文展示的示例批次（样本外：该酒不在训练库中）


def _demo_desc(batch, row):
    kind = batch.split("_", 2)[2]
    if kind == "full":
        return "检测项齐全"
    if kind == "blk_routine23":
        return f"只做常规理化 {int(row.n_measured)} 项"
    if kind == "blk_no_hops":
        return f"未测酒花来源物 {231 - int(row.n_measured)} 项"
    return f"随机缺失 {100 * row.missing_rate:.0f}%"


def fig_demo(res="q2", out="paper/figs/fig_q2_demo.png", batch=DEMO_BATCH):
    """一张批次预警单的示例（样本外演示批次；真值取自留出数据，仅用于对照）。
    ① 风格判定：后验概率最高的三种风格、90% 预测集及其成员在化学谱系叶序中的位置；
    ② 全部 40 项感官评分的预测值、90% 区间与评审团实测值，按评分卡“香气/口味 × 麦芽/酒花/酯”的层级排列；
    ③ 缺陷风险概率、概率区间与五个分项；④ 231 个检测项的覆盖情况（按来源排序，浅色为未测）与优先补测的三项。"""
    import fs_common as fc

    row = pd.read_csv(f"{res}/demo/batch_summary.csv").set_index("batch").loc[batch]
    sen = pd.read_csv(f"{res}/demo/batch_sensory.csv")
    sen = sen[(sen.batch == batch) & sen.in_40].set_index("attribute")
    truth = pd.read_csv(f"{res}/demo/demo_truth.csv").set_index("batch").loc[batch]
    din = pd.read_csv(f"{res}/demo/demo_input.csv").set_index("batch").loc[batch]
    S = pd.read_csv(f"{res}/main_summary.csv").set_index("group")
    tree = json.load(open(f"{res}/style_map.json"))
    base = float(S.loc["mcar00", "fault_base"])
    D = fc.load_q1()
    chem, meta = D["chem"], D["meta"]
    beer = int(batch.split("_")[1].replace("beer", ""))
    ytrue = D["Y"].loc[D["X"].beer.values == beer].iloc[0]
    Hh = 3.62
    fig = plt.figure(figsize=(W_FULL, Hh))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W_FULL)
    bg.set_ylim(0, Hh)
    bg.axis("off")
    rend = fig.canvas.get_renderer()

    def tw(t):  # 文字宽度（英寸）
        return t.get_window_extent(rend).width / fig.dpi

    def sub_axes(x, y, w, h):
        return fig.add_axes([x / W_FULL, y / Hh, w / W_FULL, h / Hh])

    def head(x_, y_, num, title):
        bg.text(x_, y_, num, fontsize=FS + 1, fontweight="bold", color=TEAL, va="center", ha="left")
        bg.text(x_ + 0.17, y_, title, fontsize=FS_S + 0.3, fontweight="bold", va="center", ha="left")

    # ---- 单据外框与抬头
    bg.add_patch(plt.Rectangle((0.04, 0.04), W_FULL - 0.08, Hh - 0.08, fc="white", ec=LIGHT, lw=0.8, zorder=0))
    bg.add_patch(plt.Rectangle((0.04, Hh - 0.46), W_FULL - 0.08, 0.42, fc=PANEL, ec="none", zorder=0))
    y_t = Hh - 0.25
    bg.text(0.20, y_t, "批次预警单", fontsize=FS + 2, fontweight="bold", va="center", ha="left")
    bg.text(1.12, y_t - 0.005, f"啤酒 {beer} · 样本外批次（{_demo_desc(batch, row)}）", fontsize=FS_S, color=GREY, va="center", ha="left")
    x = W_FULL - 0.20
    for lab, val in (("信息保留率", f"{100 * row.info_retention:.0f}%"), ("缺失率", f"{100 * row.missing_rate:.0f}%"), ("已测", f"{int(row.n_measured)}/231 项")):
        t = bg.text(x, y_t - 0.005, val, fontsize=FS_S, fontweight="bold", va="center", ha="right")
        x -= tw(t) + 0.05
        t = bg.text(x, y_t - 0.005, lab, fontsize=FS_S, color=GREY, va="center", ha="right")
        x -= tw(t) + 0.22
    y_head = Hh - 0.66

    # ---- ① 风格判定
    head(0.20, y_head, "①", "风格判定")
    top3 = [(s.rsplit(" ", 1)[0], float(s.rsplit(" ", 1)[1])) for s in row.style_top3.split("; ")]
    members = row.style_set_90.split("; ")
    a = sub_axes(0.80, 2.26, 0.42, 0.52)
    for i, (nm, p) in enumerate(top3):
        a.barh(i, p, height=0.6, color=TEAL if i == 0 else fk.blend(TEAL, 0.6), linewidth=0)
        a.text(p + 0.03, i, f"{100 * p:.0f}%", fontsize=FS_T, va="center", ha="left", color=INK if i == 0 else GREY)
    a.set_ylim(len(top3) - 0.5, -0.5)
    a.set_xlim(0, 0.8)
    fk.bare(a)
    a.set_yticks(range(len(top3)))
    a.set_yticklabels([nm for nm, _ in top3], fontsize=FS_S)
    a.tick_params(length=0)
    hit = "首选命中" if top3[0][0] == truth.true_style else "在预测集内" if truth.true_style in members else "未覆盖"
    bg.text(0.20, 2.09, f"真实风格 {truth.true_style}：{hit}", fontsize=FS_T, color=TEAL, va="center", ha="left")
    same3 = set(members) == {nm for nm, _ in top3}
    bg.text(0.20, 1.92, "90% 预测集：" + ("以上 3 种" if same3 else f"{len(members)} 种"), fontsize=FS_T, color=INK, va="center", ha="left")
    # 预测集成员在化学谱系叶序中的位置
    leaf, clade = tree["leaf_order"], dict(zip(tree["styles"], tree["clade"]))
    bg.text(0.20, 1.68, "在化学谱系中的位置", fontsize=FS_T, color=GREY, va="center", ha="left")
    xs, xk, prev = [], 0.235, None
    for nm in leaf:
        if prev is not None and clade[nm] != prev:
            xk += 0.045
        xs.append(xk)
        prev = clade[nm]
        xk += 0.0495
    for nm, xk in zip(leaf, xs):
        inset = nm in members
        bg.add_patch(plt.Rectangle((xk - 0.019, 1.50), 0.038, 0.085, fc=TEAL if inset else LIGHT, ec="none", zorder=3))
        if nm == truth.true_style:
            bg.plot([xk], [1.463], marker="^", ms=2.6, color=INK, mew=0, zorder=4)
    blocks = []
    for k, nm in enumerate(leaf):
        if not blocks or clade[nm] != blocks[-1][0]:
            blocks.append([clade[nm], k, k])
        blocks[-1][2] = k
    for (c_, k0, k1), lab in zip(blocks, ["Ⅰ", "Ⅱ", "Ⅲ"]):
        bg.text((xs[k0] + xs[k1]) / 2, 1.395, lab, fontsize=FS_T - 0.5, color=GREY, va="center", ha="center")
    cl_set = sorted({clade[nm] for nm in members})
    lab_of = {c_: lab for (c_, _, _), lab in zip(blocks, ["Ⅰ", "Ⅱ", "Ⅲ"])}
    note = f"候选同属分支 {lab_of[cl_set[0]]}" if len(cl_set) == 1 else f"候选分属 {len(cl_set)} 个分支"
    bg.text(0.20, 1.24, note, fontsize=FS_T, color=INK, va="center", ha="left")

    # ---- ② 感官评分：香气/口味 × 麦芽/酒花/酯，另列基本味、香料与酸类
    head(1.66, y_head, "②", "感官评分与 90% 区间（40 项）")
    fams = [("malt", "麦芽", ["all", "grain", "bread", "cara", "burn"]), ("hops", "酒花", ["all", "citrus", "tropical", "noble", "woody"]), ("esters", "酯", ["all", "ethac", "isoaa", "flower", "fruity"])]
    rows = [(f, cn, sub) for f, cn, subs in fams for sub in subs]
    other = ["bitternes", "sweetness", "acidity", "metallic", "orange", "coriander", "clove", "lactic", "acetic", "barnyard"]
    assert sorted([f"{p}_{f}_{sub}" for p in "AF" for f, _, sub in rows] + other) == sorted(sen.index)
    y_top, pitch = Hh - 0.90, 0.100
    xl = (-1.45, 1.65)
    n_in = 0

    def forest(ax, keys):
        nonlocal n_in
        ax.axvline(0, color=MID, lw=0.5, zorder=1)
        for i, k_ in enumerate(keys):
            lo, hi, pr, yt = sen.lo90[k_], sen.hi90[k_], sen.score[k_], float(ytrue[k_])
            ok = lo <= yt <= hi
            n_in += int(ok)
            ax.plot([lo, hi], [i, i], color=TEAL_L, lw=2.6, solid_capstyle="butt", zorder=2)
            ax.scatter(pr, i, s=8, color=TEAL, linewidths=0, zorder=4)
            ax.plot([yt, yt], [i - 0.36, i + 0.36], color=INK if ok else CORAL, lw=0.9, solid_capstyle="butt", zorder=5)
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.set_xlim(*xl)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([-1, 0, 1])
        ax.tick_params(axis="x", labelsize=FS_T, pad=1.5, length=2)

    x_lab, xA, xF, wP = 2.14, 2.19, 2.96, 0.70
    axA = sub_axes(xA, y_top - 15 * pitch, wP, 15 * pitch)
    axF = sub_axes(xF, y_top - 15 * pitch, wP, 15 * pitch)
    forest(axA, [f"A_{f}_{sub}" for f, _, sub in rows])
    forest(axF, [f"F_{f}_{sub}" for f, _, sub in rows])
    for i, (f, cn, sub) in enumerate(rows):
        yy = y_top - (i + 0.5) * pitch
        if sub == "all":
            bg.text(x_lab, yy, cn, fontsize=FS_T, fontweight="bold", va="center", ha="right")
            if i:
                bg.plot([1.66, xF + wP], [yy + pitch / 2] * 2, color=LIGHT, lw=0.5, zorder=1)
        else:
            bg.text(x_lab, yy, fk._SUB[sub], fontsize=FS_T, color=GREY, va="center", ha="right")
    for xx_, lab in ((xA + wP / 2, "香气"), (xF + wP / 2, "口味")):
        bg.text(xx_, y_top + 0.075, lab, fontsize=FS_T, fontweight="bold", color=INK, va="center", ha="center")
    xT_lab, xT, wT = 4.20, 4.25, 0.62
    axT = sub_axes(xT, y_top - 10 * pitch, wT, 10 * pitch)
    forest(axT, other)
    for i, k_ in enumerate(other):
        bg.text(xT_lab, y_top - (i + 0.5) * pitch, fk.attr_cn(k_), fontsize=FS_T, color=INK if i < 4 else GREY, va="center", ha="right")
    bg.plot([3.80, xT + wT], [y_top - 4 * pitch] * 2, color=LIGHT, lw=0.5, zorder=1)
    bg.text(3.80, y_top + 0.075, "基本味、香料与酸类", fontsize=FS_T, fontweight="bold", va="center", ha="left")
    bg.text((xA + xF + wP) / 2, y_top - 15 * pitch - 0.235, "标准化评分（附件 4 的量纲）", fontsize=FS_T, color=GREY, va="center", ha="center")
    # 图例与读数
    yl = 1.49
    bg.plot([3.80, 4.04], [yl, yl], color=TEAL_L, lw=2.6, solid_capstyle="butt")
    bg.scatter([3.92], [yl], s=8, color=TEAL, linewidths=0, zorder=4)
    bg.text(4.09, yl, "预测值与 90% 区间", fontsize=FS_T, va="center", ha="left")
    bg.plot([3.92, 3.92], [yl - 0.17 - 0.032, yl - 0.17 + 0.032], color=INK, lw=0.9, solid_capstyle="butt")
    bg.text(4.09, yl - 0.17, "评审团实测值", fontsize=FS_T, va="center", ha="left")
    assert n_in == int(sum(sen.lo90[k_] <= float(ytrue[k_]) <= sen.hi90[k_] for k_ in sen.index))
    t = bg.text(3.80, yl - 0.38, f"{n_in}/40", fontsize=FS_S, fontweight="bold", color=TEAL, va="center", ha="left")
    bg.text(3.80 + tw(t) + 0.04, yl - 0.38, "项实测值落在区间内", fontsize=FS_T, va="center", ha="left")

    # ---- ③ 缺陷风险
    x3 = 5.08
    head(x3, y_head, "③", "缺陷风险")
    level = {"绿": ("绿色", TEAL), "黄": ("黄色预警", "#B8862B"), "红": ("红色预警", CORAL)}[row.fault_alarm]
    t = bg.text(x3, 2.68, f"{100 * row.fault_prob:.0f}%", fontsize=13, fontweight=500, va="center", ha="left")
    xr = x3 + tw(t) + 0.07
    bg.text(xr, 2.72, level[0], fontsize=FS_S, fontweight="bold", color=level[1], va="center", ha="left")
    bg.text(xr, 2.605, f"区间 {100 * row.fault_prob_low:.0f}–{100 * row.fault_prob_high:.0f}%", fontsize=FS_T, color=GREY, va="center", ha="left")
    g = sub_axes(x3, 2.32, 1.06, 0.10)
    top = 0.6
    for lo, hi, col in ((0, base, TEAL_L), (base, 2 * base, fk.AMBER_L), (2 * base, top, CORAL_L)):
        g.barh(0, hi - lo, left=lo, height=1, color=col, linewidth=0)
    g.plot([row.fault_prob_low, row.fault_prob_high], [0, 0], color=INK, lw=1.4, solid_capstyle="butt")
    g.scatter(row.fault_prob, 0, s=22, color=INK, zorder=5, linewidths=0)
    g.set_xlim(0, top)
    g.set_ylim(-0.5, 0.5)
    fk.bare(g)
    g.set_xticks([0, base, 2 * base, top])
    g.set_xticklabels(["0", f"{100 * base:.0f}", f"{200 * base:.0f}", "60%"], fontsize=FS_T)
    g.tick_params(length=0, pad=1.5)
    subs = [("DMS", row.p_dms), ("4VG", row.p_X4vg), ("双乙酰", row.p_diacetyl), ("陈酒花", row.p_stale_hops), ("纸板味", row.p_t2n)]
    bg.text(x3, 1.98, "五个分项", fontsize=FS_T, color=GREY, va="center", ha="left")
    s_ax = sub_axes(x3 + 0.42, 1.40, 0.42, 0.50)
    for i, (nm, p) in enumerate(subs):
        s_ax.barh(i, p, height=0.58, color=fk.blend(CORAL, 0.25), linewidth=0)
        s_ax.text(p + 0.008, i, f"{100 * p:.0f}%" if p >= 0.01 else "<1%", fontsize=FS_T, va="center", ha="left", color=GREY)
    s_ax.set_ylim(len(subs) - 0.5, -0.5)
    s_ax.set_xlim(0, 0.2)
    fk.bare(s_ax)
    s_ax.set_yticks(range(len(subs)))
    s_ax.set_yticklabels([nm for nm, _ in subs], fontsize=FS_T)
    s_ax.tick_params(length=0)
    bg.text(x3, 1.24, "评审团实测：" + ("出现缺陷" if int(truth.fault_event) else "未出现缺陷"), fontsize=FS_T, color=INK, va="center", ha="left")

    # ---- ④ 检测覆盖与建议补测
    bg.plot([0.04, W_FULL - 0.04], [0.90, 0.90], color=LIGHT, lw=0.8, zorder=1)
    head(0.20, 0.74, "④", "检测覆盖与建议补测")
    org, _, _, o = _origin_order(meta)
    miss = din[chem].isna().values[o]
    xb0, wb, yb0, hb = 0.20, W_FULL - 0.40, 0.33, 0.115
    cell = wb / len(chem)
    for k_, _, col in ORIGINS:
        for sel, c_ in (((org[o] == k_) & ~miss, col), ((org[o] == k_) & miss, LIGHT)):
            for j in np.where(sel)[0]:
                bg.add_patch(plt.Rectangle((xb0 + j * cell + 0.07 * cell, yb0), 0.86 * cell, hb, fc=c_, ec="none", zorder=2))
    start = 0
    for k_, lab, col in ORIGINS:
        cnt = int((org == k_).sum())
        nm_ = int(miss[org[o] == k_].sum())
        txt = f"{lab} {cnt}" + ("（未测）" if nm_ == cnt else f"（未测 {nm_}）" if nm_ else "")
        bg.plot([xb0 + start * cell + 0.02, xb0 + (start + cnt) * cell - 0.02], [yb0 - 0.045] * 2, color=col, lw=1.6, solid_capstyle="butt")
        bg.text(xb0 + (start + cnt / 2) * cell, yb0 - 0.14, txt, fontsize=FS_T, color=col, va="center", ha="center")
        start += cnt
    pos = {chem[j]: k for k, j in enumerate(o)}
    short = meta.chemical_name_short
    nxt = str(row.measure_next).split("; ")
    xm = np.array([xb0 + (pos[k_] + 0.5) * cell for k_ in nxt])
    names_ = [fc.CHEM_CN.get(k_, short.get(k_, k_)) for k_ in nxt]
    order = np.argsort(xm)
    xt, last = {}, -1.0
    for q in order:  # 标签自左向右排开，互不重叠
        t = bg.text(0, -1, f"{q + 1} {names_[q]}", fontsize=FS_T)
        w_ = tw(t)
        t.remove()
        left = max(xm[q] - w_ / 2, last + 0.10)
        xt[q] = left + w_ / 2
        last = left + w_
    for q in range(len(nxt)):
        bg.plot([xm[q]], [yb0 + hb + 0.035], marker="v", ms=3.2, color=INK, mew=0, zorder=5)
        bg.plot([xm[q], xt[q]], [yb0 + hb + 0.06, yb0 + hb + 0.115], color=MID, lw=0.5, zorder=3)
        bg.text(xt[q], yb0 + hb + 0.175, f"{q + 1} {names_[q]}", fontsize=FS_T, color=INK, va="center", ha="center")
    bg.text(W_FULL - 0.20, 0.74, "深色为已测，浅色为未测；▼ 为建议优先补测的三项（按序）", fontsize=FS_T, color=GREY, va="center", ha="right")
    for xx_ in (1.53, 4.96):
        bg.plot([xx_, xx_], [1.03, Hh - 0.56], color=LIGHT, lw=0.6)
    return fk.save(fig, out)


def fig_arch(res="q2", tag="main", out="paper/figs/fig_q2_arch.png", batch=DEMO_BATCH):
    """问题二的模型结构，用图 16 的示例批次走一遍：三个模态（缩略图均由真实数据绘制）→ 1 补全（上：该批次补全前后的 231 项正态分数，
    按来源排序；下：留出批次遮去同样的检测项）→ 2 融合（三组基学习器的留出凸组合）→ 3 校准（同一缺失模式下的留出残差给出校准量）。
    右列的三个小图是该批次的实际输出。浅青色竖带标出未测项所在的列。"""
    import fs_common as fc, q2_core
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.stats import rankdata, norm

    D = fc.load_q1()
    chem, meta = D["chem"], D["meta"]
    org, _, _, o = _origin_order(meta)
    C = pd.read_csv(f"{res}/demo/batch_completed.csv")
    C = C[C.batch == batch].set_index("field").loc[chem]
    z_new, meas = C.z.values[o], C.measured.values.astype(bool)[o]
    blk = np.where(~meas)[0]
    assert len(blk) and (np.diff(blk) == 1).all()  # 示例批次的未测项在来源排序下是连续的一段
    row = pd.read_csv(f"{res}/demo/batch_summary.csv").set_index("batch").loc[batch]
    sen = pd.read_csv(f"{res}/demo/batch_sensory.csv")
    sen = sen[(sen.batch == batch) & sen.in_40].set_index("attribute")
    base = float(pd.read_csv(f"{res}/{tag}_summary.csv").set_index("group").loc["mcar00", "fault_base"])
    X = D["X_file"][chem].values.astype(float)
    Z = np.full(X.shape, np.nan)
    for j in range(X.shape[1]):
        ok = np.isfinite(X[:, j])
        Z[ok, j] = norm.ppf((rankdata(X[ok, j]) - 0.5) / ok.sum())
    Z = np.nan_to_num(Z)[:, o]
    demo_beers = {int(b.split("_")[1].replace("beer", "")) for b in pd.read_csv(f"{res}/demo/batch_summary.csv").batch}
    lib = np.where(~np.isin(D["X"].beer.values, list(demo_beers)))[0]  # 留在库内的酒
    cm = fk.cmap_div()
    cm.set_bad("white")

    Hh, Y0 = 3.30, 0.36  # 版面纵坐标沿用 0–Hh 的设计坐标，画布从 Y0 起
    fig = plt.figure(figsize=(W_FULL, Hh - Y0))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W_FULL)
    bg.set_ylim(Y0, Hh)
    bg.axis("off")

    def ax_in(x, y, w, h):
        ax = fk.bare(fig.add_axes([x / W_FULL, (y - Y0) / (Hh - Y0), w / W_FULL, h / (Hh - Y0)]))
        ax.patch.set_alpha(0)
        return ax

    def stage(x, num, title, sub=""):
        bg.text(x, Hh - 0.14, num, fontsize=FS + 1.5, fontweight="bold", color=TEAL, va="center", ha="left")
        t = bg.text(x + 0.13, Hh - 0.14, title, fontsize=FS_S + 0.4, fontweight="bold", va="center", ha="left")
        if sub:
            w_ = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
            bg.text(x + 0.13 + w_ + 0.07, Hh - 0.145, sub, fontsize=FS_T, color=GREY, va="center", ha="left")

    def strip(x, y, w, h, vals, hollow=None, mark=None):
        """一条 231 项的色带；hollow 指定的项画成空心（未测），mark 指定的项加青绿色边框（补全得到）。"""
        ax = ax_in(x, y, w, h)
        v = np.array(vals, float)[None, :]
        if hollow is not None:
            v = np.ma.masked_where(hollow[None, :], v)
        ax.imshow(v, cmap=cm, vmin=-2.2, vmax=2.2, aspect="auto", interpolation="nearest")
        for sel, kw in ((hollow, dict(fc="white", ec=MID, lw=0.5)), (mark, dict(fc="none", ec=TEAL, lw=0.9))):
            if sel is not None:
                a_, b_ = np.where(sel)[0][[0, -1]]
                ax.add_patch(plt.Rectangle((a_ - 0.5, -0.5), b_ - a_ + 1, 1, zorder=3, clip_on=False, **kw))
        return ax

    # ---- 三个模态
    bg.text(0.06, Hh - 0.14, "三个模态", fontsize=FS_S + 0.4, fontweight="bold", va="center", ha="left")
    bg.text(0.06, 2.95, "模态一  化合物", fontsize=FS_S, fontweight="bold", color=TEAL, va="center", ha="left")
    a1 = ax_in(0.08, 2.42, 1.26, 0.42)
    a1.imshow(Z[lib][np.argsort(D["style"][lib], kind="stable")][::5][:44, ::2], cmap=cm, vmin=-2.2, vmax=2.2, aspect="auto", interpolation="nearest")
    bg.text(0.06, 2.32, "附件 1 · 250 款 × 231 项", fontsize=FS_T - 0.3, color=GREY, va="center", ha="left")
    bg.text(0.06, 2.06, "模态二  相关结构", fontsize=FS_S, fontweight="bold", color=SLATE, va="center", ha="left")
    R = np.nan_to_num(D["C2"].values.astype(float), nan=0.0)
    np.fill_diagonal(R, 1.0)
    oc = leaves_list(linkage(R, method="average", metric="euclidean"))
    a2 = ax_in(0.08, 1.40, 0.54, 0.54)
    a2.imshow(R[np.ix_(oc, oc)], cmap=fk.cmap_div(), vmin=-1, vmax=1, aspect="equal", interpolation="nearest")
    bg.text(0.70, 1.74, "附件 2\n231 × 231 秩相关", fontsize=FS_T - 0.3, color=GREY, va="center", ha="left", linespacing=1.25)
    bg.text(0.06, 1.12, "模态三  评分规范", fontsize=FS_S, fontweight="bold", color=MAUVE, va="center", ha="left")
    A, _ = q2_core.card_graph(D["sens"])
    sec = np.array([fk.sector_of(s_) for s_ in D["sens"]])
    order = np.argsort(sec, kind="stable")
    ang = np.empty(len(order))
    ang[order] = np.pi / 2 - np.linspace(0, 2 * np.pi, len(order), endpoint=False)
    px, py = np.cos(ang), np.sin(ang)
    a3 = ax_in(0.08, 0.46, 0.54, 0.54)
    for i in range(len(A)):
        for j in range(i + 1, len(A)):
            if A[i, j] > 0:
                a3.plot([px[i], px[j]], [py[i], py[j]], color=MAUVE, lw=0.35, alpha=0.6 if A[i, j] >= 1 else 0.3, zorder=1)
    a3.scatter(px, py, s=4, c=[fk.SECTORS[s_][1] for s_ in sec], zorder=3, linewidths=0)
    a3.set_xlim(-1.12, 1.12)
    a3.set_ylim(-1.12, 1.12)
    a3.set_aspect("equal")
    bg.text(0.70, 0.80, "附件 3\n50 项属性的\n层级与分区", fontsize=FS_T - 0.3, color=GREY, va="center", ha="left", linespacing=1.25)

    # ---- 1 补全
    x1, w1 = 1.66, 1.60
    cell = w1 / len(chem)
    xb0, xb1 = x1 + blk[0] * cell, x1 + (blk[-1] + 1) * cell
    stage(x1, "1", "补全")
    bg.add_patch(plt.Rectangle((xb0, 0.96), xb1 - xb0, 1.93, fc=TEAL_L, ec="none", alpha=0.38, zorder=0))
    t = bg.text(x1, 2.975, "新批次", fontsize=FS_T, fontweight="bold", va="center", ha="left")
    bg.text(x1 + 0.36, 2.975, f"231 项，{len(blk)} 项未测", fontsize=FS_T, color=GREY, va="center", ha="left")
    strip(x1, 2.76, w1, 0.12, z_new, hollow=~meas)
    fk.arrow(bg, (x1 + w1 - 0.10, 2.71), (x1 + w1 - 0.10, 2.25), color=GREY, lw=0.8, ms=6)
    bg.text(x1 + 0.30, 2.565, r"$\hat{z}_m=\Sigma_{mo}\Sigma_{oo}^{-1}z_o$", fontsize=FS, ha="left", va="center")
    bg.text(x1 + 0.30, 2.385, r"$\Sigma=(1-\gamma)R+\gamma I$", fontsize=FS, ha="left", va="center")
    strip(x1, 2.10, w1, 0.12, z_new, mark=~meas)
    bg.text((xb0 + xb1) / 2, 2.005, "条件均值", fontsize=FS_T - 0.5, color=TEAL, va="center", ha="center")
    bg.text((xb0 + xb1) / 2, 0.895, f"未测的 {len(blk)} 项", fontsize=FS_T - 0.5, color=TEAL, va="center", ha="center")
    bg.text(x1, 1.615, f"留出批次遮去同样的 {len(blk)} 项", fontsize=FS_T, fontweight="bold", va="center", ha="left")
    rng = np.random.default_rng(3)
    for q, i in enumerate(rng.choice(lib, 5, replace=False)):
        strip(x1, 1.435 - 0.10 * q, w1, 0.07, Z[i], hollow=~meas)

    # ---- 2 融合
    x2, w2 = 3.52, 1.34
    stage(x2, "2", "融合", "只训练一次")
    rows = [(2.42, "感官评分", ["随机树", "核岭", "图岭", "风格"]), (1.74, "风格判定", ["随机树", "收缩判别", "逻辑回归"]), (1.06, "缺陷风险", ["随机树", "逻辑回归", "预测分布"])]
    for y, name, parts in rows:
        fk.card(bg, x2, y, w2, 0.52, fc=PANEL, r=0.04)
        bg.text(x2 + 0.07, y + 0.40, name, fontsize=FS_S, fontweight="bold", va="center", ha="left")
        bg.text(x2 + w2 - 0.07, y + 0.40, "留出凸组合", fontsize=FS_T - 0.5, color=GREY, va="center", ha="right")
        w = (w2 - 0.14 - 0.04 * (len(parts) - 1)) / len(parts)
        for i, p in enumerate(parts):
            px_ = x2 + 0.07 + i * (w + 0.04)
            special = p in ("图岭", "风格", "预测分布")
            fk.card(bg, px_, y + 0.07, w, 0.22, fc=MAUVE_L if special else TEAL_L, r=0.03, z=2)
            bg.text(px_ + w / 2, y + 0.178, p, fontsize=FS_T - 0.3, ha="center", va="center", zorder=3)
    bg.text(x2, 0.93, "浅紫：由评分规范或风格后验构造", fontsize=FS_T - 0.5, color=GREY, va="center", ha="left")
    # 输入括线：补全后的向量与评分规范进入三组学习器
    xk = x2 - 0.07
    bg.plot([xk + 0.04, xk, xk, xk + 0.04], [2.94, 2.94, 1.06, 1.06], color=MID, lw=0.7, solid_joinstyle="miter", zorder=2)
    fk.arrow(bg, (x1 + w1 + 0.03, 2.16), (xk - 0.01, 2.16), color=GREY, lw=0.8, ms=6)

    # ---- 3 校准：三项输出（该批次的实际结果）
    x3, w3 = 5.10, 1.14
    stage(x3 - 0.10, "3", "校准", "随缺失模式重算")
    xn = 4.975
    outs = [(2.42, "评分 + 90% 区间", "CV+"), (1.74, "风格 + 90% 预测集", "交叉保形"), (1.06, "缺陷概率 + 概率区间", "Venn–Abers")]
    for y, t1, t2 in outs:
        bg.text(x3, y + 0.42, t1, fontsize=FS_T, fontweight="bold", va="center", ha="left")
        bg.text(x3 + w3 - 0.04, y + 0.14, t2, fontsize=FS_T - 0.5, color=GREY, va="center", ha="right")
        bg.plot([x2 + w2 + 0.02, xn], [y + 0.26, y + 0.26], color=GREY, lw=0.8, zorder=2)
        fk.arrow(bg, (xn, y + 0.26), (x3 - 0.015, y + 0.26), color=TEAL, lw=0.9, ms=6, z=4)
        bg.scatter([xn], [y + 0.26], s=15, color=TEAL, zorder=5, linewidths=0)
    pick = sen.assign(a=sen.score.abs()).sort_values("a", ascending=False).head(6).sort_values("score", ascending=False)
    g1 = ax_in(x3, 2.44, 0.52, 0.30)
    yy = np.arange(len(pick))
    g1.axvline(0, color=MID, lw=0.5, zorder=1)
    g1.hlines(yy, pick.lo90, pick.hi90, colors=TEAL_L, lw=2.0, zorder=2)
    g1.scatter(pick.score, yy, s=6, color=TEAL, zorder=4, linewidths=0)
    g1.set_ylim(len(pick) - 0.4, -0.6)
    g1.set_xlim(-1.6, 1.8)
    top3 = [float(s_.rsplit(" ", 1)[1]) for s_ in row.style_top3.split("; ")]
    g2 = ax_in(x3, 1.77, 0.52, 0.28)
    for i, p in enumerate(top3):
        g2.barh(i, p, height=0.62, color=TEAL if i == 0 else fk.blend(TEAL, 0.6), linewidth=0)
    g2.set_ylim(len(top3) - 0.45, -0.55)
    g2.set_xlim(0, 0.8)
    g3 = ax_in(x3, 1.13, 0.52, 0.09)
    for lo, hi, col in ((0, base, TEAL_L), (base, 2 * base, fk.AMBER_L), (2 * base, 0.6, CORAL_L)):
        g3.barh(0, hi - lo, left=lo, height=1, color=col, linewidth=0)
    g3.plot([row.fault_prob_low, row.fault_prob_high], [0, 0], color=INK, lw=1.3, solid_capstyle="butt")
    g3.scatter(row.fault_prob, 0, s=14, color=INK, zorder=5, linewidths=0)
    g3.set_xlim(0, 0.6)
    g3.set_ylim(-0.5, 0.5)

    # ---- 连接：模态 → 各步；校准量 → 三项输出
    fk.arrow(bg, (1.36, 2.82), (x1 - 0.03, 2.82), color=TEAL, lw=0.9, ms=6)
    fk.arrow(bg, (1.37, 1.86), (x1 + 0.26, 2.385), color=SLATE, lw=0.9, ms=6, rad=-0.18)
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch

    def poly(pts, color, lw=0.9, r=0.07, z=3):
        """折线，转角处用二次曲线倒圆角"""
        pts = [np.asarray(p_, float) for p_ in pts]
        vs, cs = [pts[0]], [MPath.MOVETO]
        for a_, b_, c_ in zip(pts[:-2], pts[1:-1], pts[2:]):
            u, v = (a_ - b_) / np.linalg.norm(a_ - b_), (c_ - b_) / np.linalg.norm(c_ - b_)
            vs += [b_ + u * r, b_, b_ + v * r]
            cs += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
        vs.append(pts[-1])
        cs.append(MPath.LINETO)
        bg.add_patch(PathPatch(MPath(vs, cs), fc="none", ec=color, lw=lw, zorder=z, capstyle="round"))

    ym = 1.80
    poly([(1.37, 0.80), (1.52, 0.80), (1.52, ym), (xk - 0.10, ym)], MAUVE)
    fk.arrow(bg, (xk - 0.12, ym), (xk - 0.01, ym), color=MAUVE, lw=0.9, ms=6)
    bg.text(x1 + 0.02, ym + 0.065, "图基 · 缺陷阈值", fontsize=FS_T - 0.5, color=MAUVE, va="center", ha="left")
    yc = 0.74
    poly([(x1 + w1 + 0.03, 1.27), (x1 + w1 + 0.10, 1.27), (x1 + w1 + 0.10, yc), (xn, yc), (xn, 2.68)], TEAL)
    bg.text(x2 + 0.02, yc - 0.085, "同一缺失模式下的留出残差给出校准量", fontsize=FS_T, color=TEAL, va="center", ha="left")
    return fk.save(fig, out)


def fig_foundation(res="q2", out="paper/figs/fig_q2_fm.png"):
    """表格基础模型在缺失输入下的保留率：自带缺失处理迅速失效，接上本文的补全后与本文相当。"""
    from matplotlib.lines import Line2D

    R = pd.read_csv(f"{res}/pretrained_missing.csv").set_index(["task", "model", "mode"])
    xs = np.array([0, 30, 50, 70])
    keep = lambda row: np.array([100.0] + [100 * row[f"m{q}"] / row.m0 for q in (30, 50, 70)])
    W, H = W_FULL, 2.30
    fig = plt.figure(figsize=(W, H))
    axin = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    LS = {"tabpfn": "-", "tabicl": (0, (3.2, 1.6))}
    NAME = {"tabpfn": "TabPFN", "tabicl": "TabICLv2"}
    has_aug = any(k[2] == "aug" for k in R.index)

    def panel(ax, task, models, letter, title, ylab):
        ax.set_xlim(-4, 97), ax.set_ylim(18, 106)
        for y in (40, 60, 80, 100):
            ax.plot([0, 70], [y, y], color=LIGHT, lw=0.5, zorder=0)
        ends = []
        for m in models:
            nat, cm = keep(R.loc[(task, m, "nat")]), keep(R.loc[(task, m, "cmp")])
            ax.plot(xs, nat, color=MAUVE, lw=1.3, ls=LS[m], marker="o", ms=3.4, mfc=MAUVE, mec="white", mew=0.4, zorder=3)
            ax.plot(xs, cm, color=TEAL, lw=1.0, ls=LS[m], marker="o", ms=3.4, mfc="white", mec=TEAL, mew=0.9, zorder=4)
            ends += [(nat[-1], f"{nat[-1]:.0f}%", MAUVE, False), (cm[-1], f"{cm[-1]:.0f}%", TEAL, False)]
            if (task, m, "aug") in R.index:  # 自带处理，训练上下文加入同样缺失率的遮挡副本
                au = keep(R.loc[(task, m, "aug")])
                ax.plot(xs, au, color=MAUVE, lw=0.8, ls=LS[m], marker="D", ms=3.3, mfc="white", mec=MAUVE, mew=0.9, zorder=3.5)
                ends.append((au[-1], f"{au[-1]:.0f}%", MAUVE, False))
        o = keep(R.loc[(task, "ours", "fusion")])
        ax.plot(xs, o, color=TEAL, lw=2.2, marker="o", ms=4.2, mfc=TEAL, mec="white", mew=0.5, zorder=6)
        ends.append((o[-1], f"本文 {o[-1]:.0f}%", TEAL, True))
        ys = fk.repel([e[0] for e in ends], 6.4)
        for (y0, lab, c, bold), y in zip(ends, ys):
            ax.plot([71.4, 73.6], [y0, y], color=c, lw=0.4, zorder=2)
            ax.text(74.2, y, lab, fontsize=FS_T, color=c, va="center", ha="left", fontweight="bold" if bold else "normal")
        ax.set_xticks(xs), ax.set_xticklabels(["0", "30%", "50%", "70%"])
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.tick_params(labelsize=FS_T, length=2, pad=1.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_bounds(0, 70)
        ax.set_xlabel("检测项缺失率", fontsize=FS_T, labelpad=2, x=0.37)
        ax.set_ylabel(ylab, fontsize=FS_T, labelpad=2)
        fk.panel(ax, letter, title, dx=-30, dy=8)

    a = axin(0.50, 0.42, 3.05, 1.56)
    panel(a, "r2", ("tabpfn", "tabicl"), "a", "感官评分 $R^2$ 的保留率", "相对完整输入的保留率（%）")
    b = axin(4.12, 0.42, 2.10, 1.56)
    panel(b, "acc", ("tabicl",), "b", "风格准确率的保留率", "")
    hd = [
        Line2D([], [], color=TEAL, lw=2.2, marker="o", ms=4.2, mfc=TEAL, mec="white", mew=0.5, label="本文三路融合"),
        Line2D([], [], color=TEAL, lw=1.0, marker="o", ms=3.4, mfc="white", mec=TEAL, mew=0.9, label="基础模型＋本文的补全"),
        Line2D([], [], color=MAUVE, lw=1.3, marker="o", ms=3.4, mfc=MAUVE, mec="white", mew=0.4, label="基础模型自带的缺失处理"),
    ]
    if has_aug:
        hd.insert(2, Line2D([], [], color=MAUVE, lw=0.8, marker="D", ms=3.3, mfc="white", mec=MAUVE, mew=0.9, label="基础模型自带处理＋缺失副本"))
    a.legend(handles=hd, loc="lower left", bbox_to_anchor=(0.015, -0.01), fontsize=FS_T - 0.3, handlelength=2.0, labelspacing=0.28, borderpad=0.2, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    b.legend(handles=[Line2D([], [], color=GREY, lw=1.1, ls="-", label="TabPFN"), Line2D([], [], color=GREY, lw=1.1, ls=LS["tabicl"], label="TabICLv2")],
             loc="lower left", bbox_to_anchor=(0.015, -0.01), fontsize=FS_T - 0.3, handlelength=2.4, labelspacing=0.28, borderpad=0.2, title="线型", title_fontsize=FS_T - 0.3, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    return fk.save(fig, out)
