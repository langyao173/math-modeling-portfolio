"""问题二的论文数值宏与表格（由 make_paper_assets.py 调用）。"""

import os, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import fs_common as fc

GRP = {
    "m00": "mcar00",
    "m30": "mcar30",
    "m50": "mcar50",
    "m70": "mcar70",
    "cal70": "blk_calibrated70",
    "rout23": "blk_routine23",
    "nohops": "blk_no_hops",
    "noyeast": "blk_no_yeast",
    "nohs": "blk_no_hops_spices",
    "mnar": "mnar_low30",
    "mnarfl": "mnar_low30_floor",
}
MET = {
    "r2": "r2_t40",
    "r2sd": "r2_t40_std",
    "r2all": "r2_all50",
    "rmse": "rmse_t40",
    "cover": "cover_t40",
    "covmin": "cover_min_attr",
    "width": "width_t40",
    "acc": "acc",
    "accsd": "acc_std",
    "top3": "top3",
    "f1": "f1_macro",
    "ll": "logloss",
    "setcov": "set_cover",
    "setsize": "set_size",
    "auc": "fault_auc",
    "aucsd": "fault_auc_std",
    "ap": "fault_ap",
    "brier": "fault_brier",
    "brierref": "fault_brier_ref",
    "ece": "fault_ece",
    "vaw": "fault_va_width",
    "aucstd": "fault_std_auc",
    "auc10": "fault_ge10_auc",
    "auc20": "fault_ge20_auc",
    "aucdms": "auc_dms",
    "aucdiac": "auc_diacetyl",
    "auc4vg": "auc_X4vg",
    "info": "info",
    "r2et": "r2_t40_et",
    "r2krr": "r2_t40_krr",
    "r2card": "r2_t40_card",
    "r2style": "r2_t40_style",
}
DEG = {
    "d.r2": "degr_r2_t40",
    "d.rmse": "degr_rmse_t40",
    "d.acc": "degr_acc",
    "d.top3": "degr_top3",
    "d.f1": "degr_f1_macro",
    "d.auc": "degr_fault_auc",
    "d.aucskill": "degr_fault_auc_skill",
    "d.ll": "degr_logloss",
}
ND = {"setsize": 2, "width": 2, "ll": 2, "info": 2}


def q2(put, r, num, pval, res="q2", tag="main"):
    S = pd.read_csv(f"{res}/{tag}_summary.csv").set_index("group")

    def dump(S, prefix):
        for g in S.index:
            base, _, suf = g.partition("@")
            short = {v: k for k, v in GRP.items()}.get(base)
            if short is None:
                continue
            key = f"{prefix}.{short}" + (f".{suf.replace('_', '')}" if suf else "")  # 键名里不带下划线：knn_z -> knnz
            for k, c in MET.items():
                if c in S.columns and np.isfinite(S.loc[g, c]):
                    put(f"{key}.{k}", r(S.loc[g, c], ND.get(k, 3)))
            for k, c in DEG.items():
                if c in S.columns:
                    put(f"{key}.{k}", num(100 * S.loc[g, c], 1))
            put(f"{key}.miss", r(100 * S.loc[g, "miss_rate"], 1))
            put(f"{key}.wratio", r(S.loc[g, "width_ratio"], 3))
            put(f"{key}.setcovp", r(100 * S.loc[g, "set_cover"], 1))
            put(f"{key}.coverp", r(100 * S.loc[g, "cover_t40"], 1))
            put(f"{key}.covminp", r(100 * S.loc[g, "cover_min_attr"], 1))

    dump(S, "q2")
    for t in ("leak", "noaug", "plain", "leakn", "main1", "mnar", "imp"):
        p = f"{res}/{t}_summary.csv"
        if os.path.exists(p):
            dump(pd.read_csv(p).set_index("group"), f"q2{t}")
    # 与参照配置（main1：与各消融共用同一批缺失掩码）逐次重复配对的差值
    if os.path.exists(f"{res}/main1_metrics_by_rep.csv"):

        def byrep(t):
            M = pd.read_csv(f"{res}/{t}_metrics_by_rep.csv")
            P = M.pivot(index="rep", columns="scenario", values="r2_t40")
            A = M.pivot(index="rep", columns="scenario", values="acc")
            out = {"r2_00": P["mcar00"]}
            for q in (30, 50, 70):
                out[f"r2_{q}"] = P[f"mcar{q}_d0"]
                out[f"dr_{q}"] = 100 * (P["mcar00"] - P[f"mcar{q}_d0"]) / P["mcar00"]
                out[f"acc_{q}"] = A[f"mcar{q}_d0"]
                out[f"dacc_{q}"] = 100 * (A["mcar00"] - A[f"mcar{q}_d0"]) / A["mcar00"]
            return pd.DataFrame(out)

        B0 = byrep("main1")
        L0 = byrep("leak")
        under = [1 - L0[f"dr_{q}"].mean() / B0[f"dr_{q}"].mean() for q in (30, 50, 70)]
        assert 0.15 <= min(under) and max(under) <= 0.55, under                                    # 正文：R² 退化率被低报“二成到五成”
        assert 0.28 <= 1 - L0["dacc_70"].mean() / B0["dacc_70"].mean() <= 0.40                     # 正文：风格准确率退化率被低报“约三分之一”
        Ln = byrep("leakn")
        assert all(abs(Ln[f"dr_{q}"].mean() - L0[f"dr_{q}"].mean()) < 0.3 for q in (30, 50, 70))   # 正文：等样本量对照与直接用附件 2“几乎相同”
        for c in B0.columns:
            put(f"q2main1.rep.{c}", r(B0[c].mean(), 1 if c.startswith("d") else 3))
        for t in ("leak", "leakn", "noaug", "plain"):
            if not os.path.exists(f"{res}/{t}_metrics_by_rep.csv"):
                continue
            d = byrep(t) - B0
            for c in d.columns:
                nd = 1 if c.startswith("d") else 4 if c.startswith("r2") else 3
                put(f"q2.pair.{t}.{c}", num(d[c].mean(), nd, sign=True))
                put(f"q2.pair.{t}.{c}.sd", r(d[c].std(ddof=1), nd))
                put(f"q2.pair.{t}.{c}.npos", int((d[c] > 0).sum()))
    put("q2.info.mcar70", r(S.loc["mcar70", "info"], 2))
    put("q2.info.routine", r(S.loc["blk_routine23", "info"], 2))
    put("q2.info.cal70", r(S.loc["blk_calibrated70", "info"], 2))
    W = [np.load(f"{res}/pred/{tag}_r{a}f{b}.npz") for a in range(3) for b in range(5)]
    for nm, key, labs in (("reg", "w_reg", ("et", "krr", "card", "style")), ("cls", "w_cls", ("et", "lda", "lr"))):
        w = np.mean([z[key] for z in W], 0)
        for l, v in zip(labs, w):
            put(f"q2.w.{nm}.{l}", r(v, 2))
    wf = np.mean([z["w_flt"][0] for z in W], 0)
    for l, v in zip(("et", "lr", "route"), wf):
        put(f"q2.w.flt.{l}", r(v, 2))
    tm = pd.read_csv(f"{res}/{tag}_timing.csv")
    put("q2.time.fit", r(tm.fit_s.mean(), 0))
    put("q2.time.pred", r(tm.predict_s.mean(), 0))
    c = json.load(open(f"{res}/fault_panel_ceiling.json"))
    put("q2.ceil.auc", r(c["split_half_auc"], 2))
    put("q2.ceil.sd", r(c["split_half_auc_sd"], 3))
    put("q2.ceil.agree", r(100 * c["agreement"], 1))
    put("q2.ceil.kappa", r(c["kappa"], 2))
    put("q2.ceil.n", c["n_beers"])
    D = fc.load()
    X = D["X"]
    raw = D["raw_mean"].values
    sens = D["sens"]
    for f, col in (("dms", "DMS"), ("diacetyl", "X2.3.butanedione"), ("X4vg", "X4VG"), ("t2n", "X.E..2.nonenal")):
        x = X[col].values
        ok = ~np.isnan(x)
        put(f"q2.single.{f}", r(roc_auc_score(raw[ok, sens.index(f)] >= 1.5, x[ok]), 2))
    A = pd.read_csv(f"{res}/{tag}_detail_alarm.csv")
    A0 = A[A.group == "mcar00"].sort_values("threshold").reset_index(drop=True)
    for i, a in A0.iterrows():
        for k in ("flagged", "recall", "precision"):
            put(f"q2.alarm.{i}.{k}", r(100 * a[k], 0))
        put(f"q2.alarm.{i}.thr", r(a.threshold, 2))
        put(f"q2.alarm.{i}.lift", r(a.lift, 2))
    At = pd.read_csv(f"{res}/{tag}_detail_attr.csv")
    a0 = At[(At.group == "mcar00") & At.in_40].set_index("attribute")
    put("q2.attr.n_r2_ge30", int((a0.r2 >= 0.30).sum()))
    put("q2.attr.n_r2_lt10", int((a0.r2 < 0.10).sum()))
    put("q2.attr.max", r(a0.r2.max(), 2))
    put("q2.attr.min", r(a0.r2.min(), 2))
    put("q2.attr.covmin", r(100 * a0.cover.min(), 1))
    put("q2.attr.covmax", r(100 * a0.cover.max(), 1))
    for a in ("acidity", "lactic", "bitternes", "acetic", "sweetness", "F_hops_all", "A_esters_all"):
        put(f"q2.attr.{a}", r(a0.r2[a], 2))
    St = pd.read_csv(f"{res}/{tag}_detail_style.csv")
    s0 = St[St.group == "mcar00"].set_index("style")
    put("q2.style.best", s0.recall.idxmax())
    put("q2.style.bestv", r(100 * s0.recall.max(), 0))
    put("q2.style.n_zero", int((s0.recall < 0.2).sum()))
    # ---- 收缩强度：各外层训练折选出的值、留出重构误差随 gamma 的变化、固定 gamma=0.10 时的主评估（敏感性对照）
    gs = [round(float(z["gamma"]), 2) for z in W]
    mode = max(set(gs), key=gs.count)
    put("q2.gam.nfold", len(gs))
    put("q2.gam.selmin", r(min(gs), 1))
    put("q2.gam.selmax", r(max(gs), 1))
    put("q2.gam.selmode", r(mode, 1))
    put("q2.gam.seltext", f"均为 {r(mode, 1)}" if min(gs) == max(gs) else f"在 {r(min(gs), 1)}--{r(max(gs), 1)} 之间")
    put("q2.gam.nmode", gs.count(mode))
    if os.path.exists(f"{res}/gamma_sensitivity.csv"):
        G = pd.read_csv(f"{res}/gamma_sensitivity.csv")
        rec = lambda g, rate: float(G[np.isclose(G.gamma, g) & np.isclose(G.rate, rate)].recon_r2.iloc[0])
        for rate in (0.3, 0.5, 0.7):
            put(f"q2.gam.rec{int(rate * 100)}", r(rec(mode, rate), 2))
            put(f"q2.gam.g010.rec{int(rate * 100)}", r(rec(0.10, rate), 2))
        assert rec(0.05, 0.3) < 0 and rec(0.0, 0.7) < 0  # 正文：gamma 过小时补全发散
        E = json.load(open(f"{res}/gamma_eigen.json"))
        assert E["n_negative_min"] == E["n_negative_max"]
        put("q2.gam.nneg", E["n_negative_min"])
        put("q2.gam.mineig", num(E["min_eig_mean"], 2))
        out = [
            "\\begin{table}[H]\\centering\\small",
            "\\caption{收缩强度 $\\gamma$ 的敏感性：被遮单元格的留出重构 $R^2$（正态分数空间；5 个外层折，相关结构只用训练酒估计）。“发散”表示 $R^2<0$。}\\label{tab:q2gamma}",
            "\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}{lrrrrrrr}\\toprule",
            "缺失率 & $\\gamma=0.05$ & 0.10 & 0.20 & 0.30 & 0.40 & 0.50 & 0.60\\\\\\midrule",
        ]
        for rate in (0.3, 0.5, 0.7):
            out.append(
                " & ".join(
                    [f"{int(rate * 100)}\\%"]
                    + [("发散" if rec(g, rate) < 0 else r(rec(g, rate), 3)) for g in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60)]
                )
                + "\\\\"
            )
        out += ["\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}"]
        open("paper/tables/tab_q2_gamma.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
    if os.path.exists("q2_fixed010/main_summary.csv"):
        G10 = pd.read_csv("q2_fixed010/main_summary.csv").set_index("group")
        dump(G10, "q2g010")
        for g_ in ("mcar00", "mcar30", "mcar50"):  # 正文：缺失 50% 及以下时固定 0.10 与选定值没有差别（差值远小于重复间标准差）
            assert abs(G10.loc[g_, "r2_t40"] - S.loc[g_, "r2_t40"]) < 0.002 and abs(G10.loc[g_, "acc"] - S.loc[g_, "acc"]) < 0.01
        assert G10.loc["mcar70", "r2_t40"] > S.loc["mcar70", "r2_t40"] and G10.loc["mcar70", "acc"] > S.loc["mcar70", "acc"]  # 正文：70% 时固定 0.10 略好
    # ---- 正文中“不超过/之间/最高”一类的表述：由结果算出范围，并核对文字里点名的对象
    four = ["mcar00", "mcar30", "mcar50", "mcar70"]
    blk = ["blk_calibrated70", "blk_routine23", "blk_no_hops", "blk_no_yeast", "blk_no_hops_spices"]
    put("q2.covmin.all4", r(100 * S.loc[four, "cover_min_attr"].min(), 1))
    put("q2.cover.all4.min", r(100 * S.loc[four, "cover_t40"].min(), 1))
    put("q2.cover.all4.max", r(100 * S.loc[four, "cover_t40"].max(), 1))
    put("q2.cover.blk.min", r(100 * S.loc[blk, "cover_t40"].min(), 1))
    put("q2.cover.blk.max", r(100 * S.loc[blk, "cover_t40"].max(), 1))
    put("q2.cover.all9.min", r(100 * S.loc[four + blk, "cover_t40"].min(), 1))
    put("q2.cover.all9.max", r(100 * S.loc[four + blk, "cover_t40"].max(), 1))
    put("q2.setcov.min", r(100 * S.loc[four, "set_cover"].min(), 1))
    put("q2.setcov.max", r(100 * S.loc[four, "set_cover"].max(), 1))
    three = ["blk_no_hops", "blk_no_yeast", "blk_no_hops_spices"]
    put("q2.blk3.d.r2.max", num(100 * S.loc[three, "degr_r2_t40"].max(), 1))
    put("q2.blk3.d.acc.max", num(100 * S.loc[three, "degr_acc"].max(), 1))
    put("q2.rout23.keep", r(100 * (1 - S.loc["blk_routine23", "degr_r2_t40"]), 0))
    assert S.loc["blk_calibrated70", "r2_t40"] > S.loc["mcar00", "r2_t40"]                          # 正文：只测定标表 70 项时 R² 略高于全测
    assert S.loc["blk_calibrated70", "info"] < S.loc["mcar70", "info"]                              # 正文：其信息保留率却低于随机缺失 70%
    top4 = set(a0.r2.sort_values(ascending=False).index[:4])
    assert top4 == {"acidity", "lactic", "bitternes", "acetic"}, top4                               # 正文点名的四项
    put("q2.attr.top4min", r(a0.r2[list(top4)].min(), 2))
    low = ["F_esters_flower", "A_esters_flower", "A_esters_fruity", "F_malt_grain", "A_malt_grain"]   # 正文点名的“接近于零”的子项
    assert set(low) <= set(a0.r2.sort_values().index[:6])
    put("q2.attr.lowmax", r(a0.r2[low].max(), 2))
    est = [a for a in a0.index if "esters" in a and not a.endswith("_all")]
    put("q2.attr.estsub.max", r(a0.r2[est].max(), 2))
    put("q2.attr.estsub.n", len(est))
    # ---- 主结果表
    rows = [
        ("m00", "完整（0\\%）"),
        ("m30", "随机缺失 30\\%"),
        ("m50", "随机缺失 50\\%"),
        ("m70", "随机缺失 70\\%"),
        ("cal70", "只测定标表 70 项"),
        ("rout23", "只测 23 项常规指标"),
        ("nohops", "未测酒花香气物"),
        ("noyeast", "未测酵母代谢物"),
        ("nohs", "未测酒花与香料"),
    ]
    f3 = lambda g, c: r(S.loc[GRP[g], c], 3)
    dg = lambda g, c: ("--" if g == "m00" else num(100 * S.loc[GRP[g], c], 1))
    out = [
        "\\begin{table}[!htbp]\\centering\\small\\setlength{\\tabcolsep}{3.6pt}",
        "\\caption{四档随机缺失与五种整块缺失下的留出表现（3 次重复 $\\times$ 5 折，250 款酒；缺失只施加于测试批次）。退化率为相对完整输入的性能损失比例（\\%），负值表示略有改善。}\\label{tab:q2main}",
        "\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}{lrr|rrr|rrr|rr|rr}\\toprule",
        " & & & \\multicolumn{3}{c|}{感官评分（40 项）} & \\multicolumn{3}{c|}{风格判定} & \\multicolumn{2}{c|}{缺陷风险} & \\multicolumn{2}{c}{区间与预测集}\\\\",
        "情景 & 缺失\\% & $\\iota$ & $R^2$ & RMSE & 退化 & 准确率 & 前三 & 退化 & AUC & 退化 & 覆盖率 & 集合大小\\\\\\midrule",
    ]
    for g, lab in rows:
        out.append(
            " & ".join(
                [
                    lab,
                    r(100 * S.loc[GRP[g], "miss_rate"], 0),
                    r(S.loc[GRP[g], "info"], 2),
                    f3(g, "r2_t40"),
                    f3(g, "rmse_t40"),
                    dg(g, "degr_r2_t40"),
                    f3(g, "acc"),
                    f3(g, "top3"),
                    dg(g, "degr_acc"),
                    f3(g, "fault_auc"),
                    dg(g, "degr_fault_auc"),
                    f3(g, "cover_t40"),
                    r(S.loc[GRP[g], "set_size"], 2),
                ]
            )
            + "\\\\"
            + ("\\midrule" if g == "m70" else "")
        )
    out += ["\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}"]
    os.makedirs("paper/tables", exist_ok=True)
    open("paper/tables/tab_q2_main.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
    # ---- 方法对照表（tag="imp"：每档缺失率一次抽样，各处理共用同一批缺失掩码）
    I = pd.read_csv(f"{res}/imp_summary.csv").set_index("group")
    I1 = pd.read_csv(f"{res}/main1_summary.csv").set_index("group")
    for q in (0, 30, 50, 70):  # 本文方法在这批掩码上的结果与结构消融的参照配置（main1）是同一组数
        g = "mcar00" if q == 0 else f"mcar{q}"
        assert abs(I.loc[g, "r2_t40"] - I1.loc[g, "r2_t40"]) < 1e-9 and abs(I.loc[g, "acc"] - I1.loc[g, "acc"]) < 1e-9
    meth = [
        ("@d0", "相关结构补全（本文）"),
        ("@knn_z", "K 近邻，正态分数空间"),
        ("@iter_z", "迭代回归，正态分数空间"),
        ("@knn", "K 近邻，附件 1 原值"),
        ("@iter", "迭代回归，附件 1 原值"),
        ("@median", "中位数"),
    ]
    d70 = {suf: I.loc[f"mcar70{suf}", "degr_r2_t40"] for suf, _ in meth}
    assert min(d70, key=d70.get) == "@d0" and sorted(d70, key=d70.get)[1] == "@knn_z" and max(d70, key=d70.get) == "@median"  # 摘要：对照中最好的是正态分数空间的 K 近邻
    for q in (30, 50, 70):
        assert all(I.loc[f"mcar{q}@d0", c] < I.loc[f"mcar{q}{suf}", c] for suf, _ in meth[1:] for c in ("degr_r2_t40", "degr_acc"))  # 正文：各档缺失率下本文的 R² 与准确率退化都最小
    put("q2imp.m70.ratio.lo", r(d70["@knn_z"] / d70["@d0"], 1))
    put("q2imp.m70.ratio.hi", r(d70["@iter_z"] / d70["@d0"], 1))
    da = [100 * I.loc[f"mcar70{suf}", "degr_acc"] for suf, _ in meth[1:]]
    put("q2imp.m70.dacc.lo", r(min(da), 1))
    put("q2imp.m70.dacc.hi", r(max(da), 1))
    spread = max(max(I.loc[f"mcar{q}{suf}", "fault_auc"] for suf, _ in meth) - min(I.loc[f"mcar{q}{suf}", "fault_auc"] for suf, _ in meth) for q in (30, 50, 70))
    put("q2imp.auc.spread", r(np.ceil(spread * 100) / 100, 2))  # 正文写“不超过”，向上取整
    put("q2imp.m70.covmin.gain", r(100 * (I.loc["mcar70@d0", "cover_min_attr"] - I.loc["mcar70@unmatched", "cover_min_attr"]), 1))
    assert I.loc["mcar70@d0", "cover_min_attr"] > I.loc["mcar70@unmatched", "cover_min_attr"] and abs(I.loc["mcar70@d0", "cover_t40"] - I.loc["mcar70@unmatched", "cover_t40"]) < 0.005
    best_auc = [max(meth, key=lambda m: I.loc[f"mcar{q}{m[0]}", "fault_auc"])[0] for q in (30, 50, 70)]
    assert len(set(best_auc)) > 1 or best_auc[0] != "@d0"  # 正文：缺陷 AUC 上各处理没有一致的次序
    out = [
        "\\begin{table}[!htbp]\\centering\\small",
        "\\caption{缺失项处理方式的对照：同一批模型、同一批缺失掩码（每档缺失率抽样一次），只改变测试批次缺失项的处理方式；对照填补之后沿用常规校准。退化率为相对完整输入的损失比例（\\%）；后四列为 70\\% 缺失时的指标，最低覆盖率指 40 项属性中覆盖率最低者。}\\label{tab:q2abl}",
        "\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}{lrrrrrrrrrr}\\toprule",
        " & \\multicolumn{3}{c}{$R^2$ 退化率} & \\multicolumn{3}{c}{风格准确率退化率} & \\multicolumn{4}{c}{70\\% 缺失}\\\\",
        "处理方式 & 30\\% & 50\\% & 70\\% & 30\\% & 50\\% & 70\\% & $R^2$ & 缺陷 AUC & 平均覆盖率 & 最低覆盖率\\\\\\midrule",
    ]
    for suf, lab in meth:
        row = [lab]
        row += [num(100 * I.loc[f"mcar{q}{suf}", "degr_r2_t40"], 1) for q in (30, 50, 70)]
        row += [num(100 * I.loc[f"mcar{q}{suf}", "degr_acc"], 1) for q in (30, 50, 70)]
        g = f"mcar70{suf}"
        row += [r(I.loc[g, "r2_t40"], 3), r(I.loc[g, "fault_auc"], 3), r(I.loc[g, "cover_t40"], 3), r(I.loc[g, "cover_min_attr"], 3)]
        out.append(" & ".join(row) + "\\\\")
    out += ["\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}"]
    open("paper/tables/tab_q2_ablation.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
    # ---- 结构消融表（若已运行）：五行共用同一批缺失掩码（每档一次抽样），可逐次重复配对比较
    need = ("main1", "noaug", "plain", "leak", "leakn")
    if all(os.path.exists(f"{res}/{t}_summary.csv") for t in need):
        T = {
            "本文模型": "main1",
            "不做缺失增强": "noaug",
            "普通岭回归替代评分卡图基": "plain",
            "直接使用附件 2（250 款，含测试酒）": "leak",
            "等样本量对照（200 款，含测试酒）": "leakn",
        }
        out = [
            "\\begin{table}[!htbp]\\centering\\small",
            "\\caption{模型结构的消融与泄漏对照（3 次重复 $\\times$ 5 折；五行共用同一批缺失掩码，每档缺失率一次抽样）。图基岭一栏为该学习器单独的 $R^2$；退化率为 70\\% 缺失相对完整输入的 $R^2$ 损失比例。}\\label{tab:q2struct}",
            "\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}{lrrrrrrr}\\toprule",
            " & \\multicolumn{2}{c}{融合 $R^2$} & \\multicolumn{2}{c}{图基岭 $R^2$} & \\multicolumn{2}{c}{风格准确率} & 退化率\\\\",
            "配置 & 0\\% & 70\\% & 0\\% & 70\\% & 0\\% & 70\\% & （\\%）\\\\\\midrule",
        ]
        for lab, t in T.items():
            q = pd.read_csv(f"{res}/{t}_summary.csv").set_index("group")
            out.append(
                " & ".join(
                    [
                        lab,
                        r(q.loc["mcar00", "r2_t40"], 3),
                        r(q.loc["mcar70", "r2_t40"], 3),
                        r(q.loc["mcar00", "r2_t40_card"], 3),
                        r(q.loc["mcar70", "r2_t40_card"], 3),
                        r(q.loc["mcar00", "acc"], 3),
                        r(q.loc["mcar70", "acc"], 3),
                        num(100 * q.loc["mcar70", "degr_r2_t40"], 1),
                    ]
                )
                + "\\\\"
                + ("\\midrule" if t == "plain" else "")
            )
        out += ["\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}"]
        open("paper/tables/tab_q2_struct.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
    # ---- 新批次演示的计时（若已运行 predict_batch --demo）
    p = f"{res}/demo/batch_summary.csv"
    if os.path.exists(p):
        tj = json.load(open(f"{res}/demo/timing.json"))
        put("q2.time.train", r(tj["train_s"], 0))
        put("q2.time.batch", r(tj["predict_s_total"] / tj["n_batches"], 1))
        put("q2.demo.gamma", r(tj["gamma"], 1))
        put("q2.style.inset.christmas", r(100 * s0.in_set["Christmas"], 0))
        put("q2.style.inset.min", r(100 * s0.in_set.min(), 0))
        assert s0.in_set.idxmin() == "Christmas"
        put("q2.style.inset.small", r(100 * s0.in_set[s0.n <= 9].mean(), 0))
        put("q2.style.inset.big", r(100 * s0.in_set[s0.n >= 10].mean(), 0))
        put("q2.style.nle9", int((s0.n <= 9).sum()))
