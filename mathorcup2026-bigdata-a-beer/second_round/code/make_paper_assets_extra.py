"""论文数值宏与表格的补充部分（由 make_paper_assets.py 调用）：问题一稳健性、附录全表、复现核对。"""

import os, json
import numpy as np, pandas as pd
import fs_common as fc

GREEK = {
    "Î±": "$\\alpha$",
    "Î²": "$\\beta$",
    "Î³": "$\\gamma$",
    "Î´": "$\\delta$",
    "α": "$\\alpha$",
    "β": "$\\beta$",
    "γ": "$\\gamma$",
    "δ": "$\\delta$",
}
GRP_CN = {"malt": "麦芽", "hops": "酒花", "esters": "酯"}
SUB_CN = {
    "all": "总体",
    "grain": "谷物",
    "bread": "面包",
    "cara": "焦糖",
    "burn": "焦烤",
    "citrus": "柑橘",
    "tropical": "热带水果",
    "noble": "贵族酒花",
    "woody": "木质",
    "ethac": "乙酸乙酯",
    "isoaa": "乙酸异戊酯",
    "flower": "花香",
    "fruity": "果香",
}
PLAIN_CN = {
    "body": "酒体",
    "bitternes": "苦味",
    "co2": "杀口感",
    "aftertaste": "余味",
    "alcohol": "酒精感",
    "sweetness": "甜味",
    "acidity": "酸味",
    "dms": "DMS",
    "metallic": "金属味",
    "X4vg": "4VG",
    "t2n": "反-2-壬烯醛",
    "diacetyl": "双乙酰",
    "stale_hops": "陈酒花",
    "orange": "橙皮",
    "coriander": "芫荽",
    "clove": "丁香",
    "lactic": "乳酸味",
    "acetic": "乙酸味",
    "barnyard": "马厩味",
    "overall": "综合评价",
}


def tex(s):
    s = str(s)
    for a, b in GREEK.items():
        s = s.replace(a, b)
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def attr_cn(a):
    if a in PLAIN_CN:
        return PLAIN_CN[a]
    p = a.split("_")
    return ("香气·" if p[0] == "A" else "口味·") + GRP_CN[p[1]] + "·" + SUB_CN[p[2]]


DESIGN = ["winsor4", "sour150", "sour1000", "lam0.1", "lam1", "seed2", "phys"]  # 设计变体；"native"（保留附件 1 原尺度）是数据口径的对照，单独报告


def core_sets(res="q1_robust", main="q1"):
    """在主设计与全部设计变体下都通过判据的系统性偏移与稳健感官缺陷"""
    R = pd.read_csv(f"{res}/summary.csv").set_index("variant")
    assert set(R.index) == set(DESIGN) | {"native"}, list(R.index)
    t0 = pd.read_csv(f"{main}/shift_table.csv", index_col=0)
    s0 = pd.read_csv(f"{main}/sensory_gap.csv", index_col=0)
    core = set(t0.index[t0.systematic])
    score = set(s0.index[s0.robust])
    nvar = {c: 0 for c in core}
    for v in DESIGN:
        t = pd.read_csv(f"{res}/{v}/shift_table.csv", index_col=0)
        sv = set(t.index[t.systematic])
        core &= sv
        for c in nvar:
            nvar[c] += int(c in sv)
        s = pd.read_csv(f"{res}/{v}/sensory_gap.csv", index_col=0)
        score &= set(s.index[s.robust])
    return R, t0, s0, core, score, nvar


def q1_robust(put, r, num, res="q1_robust", main="q1"):
    R, t0, s0, core, score, nvar = core_sets(res, main)
    info = json.load(open(f"{main}/shift_info.json", encoding="utf-8"))
    J = json.load(open(f"{res}/jackknife_info.json", encoding="utf-8"))
    Rd = R.loc[DESIGN]
    sys0 = set(t0.index[t0.systematic])
    floor2 = lambda x: f"{np.floor(x * 100 + 1e-9) / 100:.2f}"
    put("rb.ncore", len(core))
    put("rb.nvar", len(DESIGN))
    put("rb.ndrop", len(sys0) - len(core))
    put("rb.sens.ncore", len(score))
    put("rb.corr.min", floor2(Rd.corr_gap_all.min()))  # 正文写“不低于”，向下取整
    assert (Rd.sign_agree_main36 == 1.0).all()  # 正文：主设计的系统性偏移在各变体下方向无一改变
    put("rb.ncommon.min", int(Rd.n_common.min()))
    put("rb.ncommon.max", int(Rd.n_common.max()))
    put("rb.nsys.min", int(Rd.n_systematic.min()))
    put("rb.nsys.max", int(Rd.n_systematic.max()))
    put("rb.jk.all8", J["n_sys_all8_q05"])
    put("rb.jk.rest", J["n_systematic_main"] - J["n_sys_all8_q05"])
    put("rb.jk.min", J["n_sys_min_q05"])
    put("rb.jk.sens", J["n_robust_all8_q05"])
    assert J["n_robust_all8_q05"] == J["n_robust_main"]  # 正文：稳健感官缺陷在 8 次刀切中全部显著
    put("rb.sour150.nclean", int(R.n_clean["sour150"]))
    put("rb.sour1000.nclean", int(R.n_clean["sour1000"]))
    assert set(s0.index[s0.robust]) - score == {"F_malt_cara"}, set(s0.index[s0.robust]) - score  # 正文：唯一在个别变体中落选的稳健感官缺陷是焦糖麦芽味
    v_drop = [v for v in DESIGN if "F_malt_cara" not in set(pd.read_csv(f"{res}/{v}/sensory_gap.csv", index_col=0).query("robust").index)]
    put("rb.cara.ndrop", len(v_drop))
    drop = sorted(sys0 - core)
    named_drop = ["isopentyl_acetate", "GFS", "pH", "MeSH", "X2.furanmethanol", "CO2.PSI."]  # 正文点名的落选化合物
    assert all(c in drop for c in named_drop), [c for c in named_drop if c not in drop]
    # 落选者里，均值偏移在每个设计变体中仍显著（q<0.05）的个数 —— 它们是因“至少 7 款同号”或 Blond+Pils 对比一条落选
    stillsig = [c for c in drop if all(pd.read_csv(f"{res}/{v}/shift_table.csv", index_col=0).loc[c, "q_placebo"] < 0.05 for v in DESIGN)]
    put("rb.ndrop.sig", len(stillsig))
    put("rb.ndrop.nsig", len(drop) - len(stillsig))
    assert all(c in stillsig for c in ("isopentyl_acetate", "MeSH", "X2.furanmethanol")) and all(c in drop and c not in stillsig for c in ("GFS", "pH", "CO2.PSI."))  # 正文点名的两类落选化合物
    for c in stillsig:  # 这一类在各设计变体中只因“至少 7 款同号”一条落选
        for v in DESIGN:
            t = pd.read_csv(f"{res}/{v}/shift_table.csv", index_col=0).loc[c]
            assert bool(t.systematic) or (t.q_blond_pils < 0.05 and t.n_same_sign == 6), (c, v)
    ip = json.load(open(f"{res}/phys/shift_info.json", encoding="utf-8"))
    put("rb.phys.rmse", r(ip["scheme_summary"]["C_仅基质与苦味"]["placebo_rmse_chem"], 2))
    assert ip["scheme_summary"]["C_仅基质与苦味"]["placebo_rmse_chem"] > info["scheme_summary"]["C_仅基质与苦味"]["placebo_rmse_chem"] and ip["lambda_chosen"] == 0.0
    need = [
        "ethanol..v.v.",
        "ethyl_acetate",
        "ethyl_hexanoate",
        "ethyl_octanoate",
        "ethyl.butyrate",
        "isoamyl_alcohol",
        "isobutanol",
        "glycerol",
        "lactic_acid.mg.L.",
        "acetaldehyde",
        "DMS",
        "X.E..2.nonenal",
        "X3.methylbutanal",
        "citronellol",
    ]
    assert all(c in core for c in need), [c for c in need if c not in core]  # 正文点名“都在其中”的化合物
    D = fc.load()
    gfs = pd.Series(10 ** D["X"]["GFS"].values).groupby(D["style"]).median()
    put("rb.gfs.q1000", r(pd.read_csv(f"{res}/sour1000/shift_table.csv", index_col=0).loc["GFS", "q_placebo"], 2))
    put("rb.gfs.fruit", r(gfs["Fruitbeer"], 0))
    assert "Fruitbeer" not in R.sour_styles["sour1000"].split(";") and all(
        x in R.sour_styles["sour150"].split(";") for x in ("Brut", "Strong ale", "Tripel")
    )
    # 数据口径的对照：不做尺度统一（保留附件 1 的混合尺度）
    tn = pd.read_csv(f"{res}/native/shift_table.csv", index_col=0)
    sysn = set(tn.index[tn.systematic])
    put("rb.native.nsys", len(sysn))
    put("rb.native.lost", len(sys0 - sysn))
    rescaled = set(D["scale"].index[D["scale"] == "raw_to_log10"])
    assert sysn <= sys0 and (sys0 - sysn) - rescaled == {"CO2.PSI."}  # 正文：落选的恰是尺度被改动的字段与二氧化碳
    put("rb.native.lost.rescaled", len((sys0 - sysn) & rescaled))
    lostr = sorted((sys0 - sysn) & rescaled)
    put("rb.native.maxz", r(np.ceil(tn.loc[lostr, "gap_z"].abs().max() * 10) / 10, 1))  # 正文写“不到”，向上取整到一位小数
    from scipy.stats import skew

    sk = [float(skew(D["X"][c].dropna().values)) for c in rescaled]
    put("d.raw.skew.lo", r(min(sk), 0))
    put("d.raw.skew.hi", r(max(sk), 0))
    sn = pd.read_csv(f"{res}/native/sensory_gap.csv", index_col=0)
    assert set(sn.index[sn.robust]) == set(s0.index[s0.robust])
    lab = {
        "winsor4": "匹配特征在 $\\pm4$ 个标准差处截尾",
        "sour150": "酸啤界限收紧为 150 mg/L",
        "sour1000": "酸啤界限放宽为 1000 mg/L",
        "lam0.1": "惩罚强度 $\\lambda=0.1$",
        "lam1": "惩罚强度 $\\lambda=1$",
        "seed2": "更换置换抽样的随机种子",
        "phys": "匹配特征改用物理量尺度",
        "native": "不做尺度统一（附件 1 原尺度）",
    }
    out = [
        "\\begin{table}[H]\\centering\\small",
        "\\caption{问题一的稳健性复算：主设计的每一项选择各改动一次。匹配误差为六项匹配特征在对数尺度上的均方根误差（物理量尺度匹配一行因此偏大）；重合数指与主设计的系统性偏移清单共有的化合物数；偏移相关指 230 个化合物的平均偏移向量与主设计的相关系数；末列为稳健感官缺陷数及其中与主设计重合的个数。}\\label{tab:q1robust}",
        "\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}{lrrrrrr}\\toprule",
        "设定 & 对照酒数 & 匹配误差 & 系统性偏移数 & 重合数 & 偏移相关 & 稳健感官缺陷\\\\\\midrule",
        " & ".join(
            ["主设计", str(info["n_clean_donors"]), r(info["fit_rmse_lna"], 2), str(info["n_systematic"]), "--", "--", str(int(s0.robust.sum()))]
        )
        + "\\\\",
    ]
    for v, l in lab.items():
        t = R.loc[v]
        out.append(
            " & ".join(
                [
                    l,
                    str(int(t.n_clean)),
                    r(t.fit_rmse_lna, 2),
                    str(int(t.n_systematic)),
                    str(int(t.n_common)),
                    r(t.corr_gap_all, 3),
                    f"{int(t.n_sens_robust)}（{int(t.n_sens_common)}）",
                ]
            )
            + "\\\\"
        )
    out += ["\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}"]
    open("paper/tables/tab_q1_robust.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
    return core, nvar


def appendix(put, r, num, core, nvar, main="q1", res2="q2", tag="main"):
    # ---- 附表：全部系统性偏移
    t0 = pd.read_csv(f"{main}/shift_table.csv", index_col=0)
    S = t0[t0.systematic].sort_values("gap_z")
    nv = max(nvar.values()) if nvar else 0
    out = [
        "{\\footnotesize\\setlength{\\tabcolsep}{4pt}\\begin{longtable}{>{\\raggedright\\arraybackslash}p{5.6cm}lrrrrcc}",
        "\\caption{全部 "
        + str(len(S))
        + " 个系统性偏移化合物。偏移为低/无醇减孪生（全醇啤酒标准差）；$q$ 为安慰剂置换检验经 BH 校正的值；$g$ 为相对 Blond+Pils/Lager 的 Hedges $g$；浓度比仅定标字段可得；同号为 8 款酒中偏移方向与均值一致的款数；末列为第~\\ref{sec:checks} 节 "
        + str(nv)
        + " 个变体中仍通过全部判据的个数。}\\label{tab:app36}\\\\",
        "\\toprule 化合物 & 功能组 & 偏移 & $q$ & $g$ & 浓度比 & 同号 & 变体\\\\\\midrule\\endfirsthead",
        "\\toprule 化合物 & 功能组 & 偏移 & $q$ & $g$ & 浓度比 & 同号 & 变体\\\\\\midrule\\endhead",
        "\\bottomrule\\endfoot",
    ]
    for f, t in S.iterrows():
        rt = "--" if not np.isfinite(t.ratio_phys) else (r(t.ratio_phys, 3) if t.ratio_phys < 0.1 else r(t.ratio_phys, 2))
        cn = fc.CHEM_CN.get(f)
        nm = tex(t["name"]) if cn is None or cn == t["name"] else cn + "（" + tex(t["name"]) + "）"
        out.append(
            " & ".join(
                [
                    nm,
                    t.group.replace("pH", " pH").replace("CO2", "二氧化碳"),
                    num(t.gap_z, 2, sign=True),
                    "<0.001" if t.q_placebo < 0.001 else r(t.q_placebo, 3),
                    num(t.g_blond_pils, 2, sign=True),
                    rt,
                    f"{int(t.n_same_sign)}/8",
                    f"{nvar.get(f, 0)}/{nv}",
                ]
            )
            + "\\\\"
        )
    out += ["\\end{longtable}}"]
    open("paper/tables/tab_app_shift.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
    # ---- 附表：50 项感官属性的逐项结果
    A = pd.read_csv(f"{res2}/{tag}_detail_attr.csv")
    a0 = A[A.group == "mcar00"].set_index("attribute")
    a7 = A[A.group == "mcar70"].set_index("attribute")
    D = fc.load()
    out = [
        "{\\footnotesize\\setlength{\\tabcolsep}{4pt}\\begin{longtable}{llcrrrrr}",
        "\\caption{50 项感官属性的逐项留出结果（3 次重复平均）。“主集合”标出 40 项主评价集合；下标为缺失率；覆盖为 90\\% 区间的实测覆盖率（\\%）；宽度为区间平均宽度（附件 4 标准化单位）。}\\label{tab:appattr}\\\\",
        "\\toprule 属性 & 字段名 & 主集合 & $R^2_{0\\%}$ & $R^2_{70\\%}$ & 覆盖$_{0\\%}$ & 覆盖$_{70\\%}$ & 宽度\\\\\\midrule\\endfirsthead",
        "\\toprule 属性 & 字段名 & 主集合 & $R^2_{0\\%}$ & $R^2_{70\\%}$ & 覆盖$_{0\\%}$ & 覆盖$_{70\\%}$ & 宽度\\\\\\midrule\\endhead",
        "\\bottomrule\\endfoot",
    ]
    for a in D["sens"]:
        out.append(
            " & ".join(
                [
                    attr_cn(a),
                    "\\texttt{" + tex(a) + "}",
                    "是" if bool(a0.in_40[a]) else "",
                    num(a0.r2[a], 3),
                    num(a7.r2[a], 3),
                    r(100 * a0.cover[a], 1),
                    r(100 * a7.cover[a], 1),
                    r(a0.width[a], 2),
                ]
            )
            + "\\\\"
        )
    out += ["\\end{longtable}}"]
    open("paper/tables/tab_app_attr.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
    # ---- 附表：22 个风格的逐类结果
    St = pd.read_csv(f"{res2}/{tag}_detail_style.csv")
    s0 = St[St.group == "mcar00"].set_index("style")
    s7 = St[St.group == "mcar70"].set_index("style")
    out = [
        "\\begin{table}[H]\\centering\\small",
        "\\caption{22 个风格的逐类留出结果（3 次重复平均）。召回率为该风格被判对的比例；入集率为真实风格落入 90\\% 预测集的比例。}\\label{tab:appstyle}",
        "\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}{lrrrrrr}\\toprule",
        "风格 & 款数 & 召回率（0\\%） & 召回率（70\\%） & 入集率（0\\%） & 入集率（70\\%） & 集合大小（0\\%）\\\\\\midrule",
    ]
    for st in s0.sort_values("n", ascending=False).index:
        out.append(
            " & ".join(
                [
                    tex(st),
                    str(int(s0.n[st])),
                    r(s0.recall[st], 2),
                    r(s7.recall[st], 2),
                    r(s0.in_set[st], 2),
                    r(s7.in_set[st], 2),
                    r(s0.set_size[st], 1),
                ]
            )
            + "\\\\"
        )
    out += ["\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}"]
    open("paper/tables/tab_app_style.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
    import q2_eval as qe

    P = qe.prepare()
    wq = (np.quantile(P["Y"], 0.95, 0) - np.quantile(P["Y"], 0.05, 0))[P["t40"]].mean()  # 不看化合物时各属性的 90% 分位区间宽度
    Sm = pd.read_csv(f"{res2}/{tag}_summary.csv").set_index("group")
    put("q2.uncond.width", r(wq, 2))
    put("q2.uncond.ratio", r(100 * Sm.loc["mcar00", "width_t40"] / wq, 0))
    put("q2.uncond.narrow", r(100 * (1 - Sm.loc["mcar00", "width_t40"] / wq), 0))
    put("q2.style.n_small", int((s0.n <= 5).sum()))
    put("q2.style.rec_small", r(s0.recall[s0.n <= 5].mean(), 2))
    put("q2.style.rec_big", r(s0.recall[s0.n >= 17].mean(), 2))
    put("q2.style.n_big", int((s0.n >= 17).sum()))


def repro(put, r, path="repro/report.json"):
    if not os.path.exists(path):
        return
    J = json.load(open(path, encoding="utf-8"))

    def sci(x):
        if x == 0:
            return "0"
        m, e = f"{x:.0e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"

    put("rp.q1.nfiles", J["q1"]["n_files"])
    put("rp.q1.maxdiff", sci(J["q1"]["max_abs_diff"]))
    put("rp.q1.ncells", J["q1"]["n_numeric_cells"])
    assert J["q1"]["all_text_equal"] and J["q1"]["nan_mismatch"] == 0 and J["q1"]["max_abs_diff"] < 1e-9 and J["q2"]["max_abs_diff"] < 1e-6
    put("rp.q2.narrays", J["q2"]["n_arrays"])
    put("rp.q2.maxdiff", sci(J["q2"]["max_abs_diff"]))
    put("rp.q2.nident", J["q2"]["n_identical"])
    na, ni = J["q2"]["n_arrays"], J["q2"]["n_identical"]
    put("rp.q2.text", f"{na} 个预测数组全部逐位相同" if ni == na else f"{na} 个预测数组中 {ni} 个逐位相同，其余的最大绝对差为 {sci(J['q2']['max_abs_diff'])}，属于单精度存储的舍入")
    put("rp.time.q1", r(J["q1"]["seconds"] / 60, 1))
    put("rp.time.q2", r(J["q2"]["seconds"] / 60, 1))
