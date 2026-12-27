"""从结果文件生成论文用的数值宏（paper/numbers.tex）与表格（paper/tables/*.tex）。正文不手抄数字：每个 \\v{键} 都在这里由结果文件算出。"""

import os, sys, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc

V = {}
MINUS = "\\ensuremath{-}"


def r(x, nd=2):
    """四舍五入到 nd 位小数（避免二进制舍入把 0.125 变成 0.12）"""
    return f"{float(x) + (1e-12 if x >= 0 else -1e-12):.{nd}f}"


def num(x, nd=2, sign=False):
    s = r(abs(x), nd)
    neg = float(x) < 0 and float(s) != 0
    return (MINUS if neg else ("+" if sign and float(s) != 0 else "")) + s


def ratio(x):
    if not np.isfinite(x):
        return "--"
    return r(x, 3) if x < 0.1 else r(x, 2) if x < 10 else r(x, 0)


def phys(x):
    """物理浓度的显示：>=100 取整，>=10 一位小数，>=1 两位小数，其余两位有效数字"""
    if not np.isfinite(x):
        return "--"
    if x >= 100:
        return r(x, 0)
    if x >= 10:
        return r(x, 1)
    if x >= 1:
        return r(x, 2)
    return f"{float(f'{x:.2g}'):g}"


def pval(p):
    return "<0.001" if p < 0.001 else "=" + (r(p, 3) if p < 0.01 else r(p, 2))


def put(k, v):
    V[k] = str(v)


def q1(res="q1"):
    D = fc.load()
    X = D["X"]
    chem = D["chem"]
    style = D["style"]
    lna = style == "Low/No alcohol"
    T = pd.read_csv(f"{res}/shift_table.csv", index_col=0)
    info = json.load(open(f"{res}/shift_info.json", encoding="utf-8"))
    grid = info["scheme_summary"]
    put("d.nan", r(100 * np.isnan(X[chem].values).mean(), 2))
    au = D["audit"]  # 附件 1 与附件 8 定标表的逐格比对（fs_common.unified_log）
    assert info["scale"] == "log" and info["match"] == "log" and info["data_audit"] == au
    put("d.nan.n", au["n_nan_file"])
    put("d.nan.q1", r(100 * au["n_nan_unified"] / au["n_cells"], 2))
    put("d.nan.q1.n", au["n_nan_unified"])
    put("d.nlog", au["n_log10"])
    put("d.nraw", au["n_raw"])
    put("d.nabund", au["n_abundance"])
    put("d.zero.floor", au["log_zero_to_floor"])
    put("d.unmeas.floor", au["log_unmeasured_to_floor"])
    put("d.unmeas.co2", int(D["XL"]["CO2.PSI."].isna().sum()))
    put("d.raw.zero", au["raw_zero_to_nan"])
    put("d.raw.mismatch", au["raw_unmeasured_to_value"] + au["raw_other"])
    put("d.raw.cens", au["raw_censored"])
    put("d.raw.floorcells", au["raw_censored"] + au["raw_zero_to_nan"])
    put("d.raw.ncolcens", au["raw_cols_censored"])
    put("d.floor.depth", r(au["log_max_floor_depth"], 1))
    assert au["log_other"] == 0 and au["log_negative_to_floor"] == 3 and au["log_max_floor_depth"] < 3.0
    assert au["n_log10"] + au["n_raw"] == 70 and au["n_abundance"] == 161 and au["n_nan_file"] == au["raw_zero_to_nan"] + 13
    assert int((D["meta"]["transform"] == "derived_index_scale_unverified").sum()) == 4  # 161 个无定标值的字段 = 157 个半定量丰度 + 4 个派生总量
    put("q1.nclean", info["n_clean_donors"])
    put("q1.nunmatched", info["n_unmatched"])
    put("q1.nq05", info["n_q05_placebo_unmatched"])
    put("q1.nsys", info["n_systematic"])
    put("q1.nsysdown", info["n_sys_down"])
    put("q1.nsysup", info["n_sys_up"])
    put("q1.fit.lna", r(info["fit_rmse_lna"], 2))
    put("q1.fit.plc", r(info["fit_rmse_placebo"], 2))
    for k, v in grid.items():
        put(f"q1.rmse.{k[0]}", r(v["placebo_rmse_chem"], 2))
    W = pd.read_csv(f"{res}/twin_weights_by_style.csv", index_col=0)
    wm = W.drop(columns=["n_eff_donors", "abv"]).mean()
    for a, f in (
        ("diac", "X2.3.butanedione"),
        ("ttn", "X.E..2.nonenal"),
        ("mba", "X3.methylbutanal"),
        ("co2", "CO2.PSI."),
        ("so2", "SO2.mg.L."),
        ("hmf", "hydroxy.methyl.furfural"),
        ("furf", "X2.furanmethanol"),
    ):
        put(f"ns.{a}.z", num(T.gap_z[f], 2, sign=True))
        put(f"ns.{a}.abs", r(abs(T.gap_z[f]), 2))
        put(f"ns.{a}.q", r(T.q_placebo[f], 2))
    for a, s in (("hoppy", "Hoppy"), ("tripel", "Tripel"), ("brut", "Brut"), ("pils", "Pils/Lager")):
        put(f"tw.w.{a}", r(wm[s], 2))
    put("tw.neff.min", r(W.n_eff_donors.min(), 1))
    put("tw.neff.max", r(W.n_eff_donors.max(), 1))
    al = {
        "eth": "ethanol..v.v.",
        "etac": "ethyl_acetate",
        "ethex": "ethyl_hexanoate",
        "etoct": "ethyl_octanoate",
        "iaac": "isopentyl_acetate",
        "iaoh": "isoamyl_alcohol",
        "gly": "glycerol",
        "lact": "lactic_acid.mg.L.",
        "ph": "pH",
        "gfs": "GFS",
        "acald": "acetaldehyde",
        "dms": "DMS",
        "ttn": "X.E..2.nonenal",
        "mba": "X3.methylbutanal",
        "diac": "X2.3.butanedione",
        "co2": "CO2.PSI.",
        "so2": "SO2.mg.L.",
        "etbu": "ethyl.butyrate",
        "iba": "isobutyl_acetate",
        "iboh": "isobutanol",
        "cit": "citronellol",
        "ner": "Z.nerolidol",
        "lin": "linalool",
        "ger": "geraniol",
        "furl": "furfural",
        "mfur": "X5.methylfurfural",
    }
    nd = {"eth": 2, "etac": 2, "gly": 2, "lact": 0, "ph": 2, "gfs": 2, "acald": 2}
    for a, f in al.items():
        t = T.loc[f]
        put(f"sh.{a}.lna", phys(t.lna_median_phys))
        put(f"sh.{a}.twin", phys(t.twin_median_phys))
        put(f"sh.{a}.ratio", ratio(t.ratio_phys))
        put(f"sh.{a}.z", num(t.gap_z, 2))
        put(f"sh.{a}.zfree", num(t.gap_alcfree, 1))
        put(f"sh.{a}.zlow", num(t.gap_lowalc, 1))
        put(f"sh.{a}.q", "<0.001" if t.q_placebo < 0.001 else r(t.q_placebo, 3 if t.q_placebo < 0.01 else 2))
    pct = lambda keys: (100 * T.ratio_phys[[al[k] for k in keys]].min(), 100 * T.ratio_phys[[al[k] for k in keys]].max())
    lo, hi = pct(["etac", "ethex", "etoct", "iaac", "iaoh"])  # 正文“酯与高级醇只有孪生水平的 x%–y%”
    put("sh.est5.lo", r(lo, 0))
    put("sh.est5.hi", r(hi, 0))
    assert T.systematic[[al[k] for k in ["etac", "ethex", "etoct", "iaac", "iaoh"]]].all()
    spiked = ["ethyl_acetate", "ethyl_hexanoate", "isopentyl_acetate", "ethyl.phenylacetate", "glycerol", "lactic_acid.mg.L."]  # 原研究回填实验的六种组分
    assert T.systematic[spiked].all()
    sp = T.ratio_phys[spiked].dropna()
    assert len(sp) == 5 and sp.idxmin() == "ethyl_acetate" and sp.idxmax() == "lactic_acid.mg.L."  # 正文以乙酸乙酯与乳酸的倍数作区间两端
    lo, hi = pct(["gly", "lact"])
    put("sh.glylact.lo", r(lo, 0))
    put("sh.glylact.hi", r(hi, 0))
    # 匹配特征在两种口径下的“该酒/孪生”之比（对数尺度的孪生 vs 供体酒勾兑后的物理量）
    mc = info["match_check"]
    b_ = mc["bitterness"]
    put("mc.bitter.geo", r(b_["lna_geo"], 2))
    put("mc.bitter.geo.min", r(b_["lna_geo_min"], 2))
    put("mc.bitter.geo.max", r(b_["lna_geo_max"], 2))
    put("mc.bitter.arith", r(b_["lna_arith"], 2))
    put("mc.bitter.arith.inv", r(1 / b_["lna_arith"], 1))
    put("mc.bitter.plc.arith", r(b_["placebo_arith"], 2))
    put("mc.arith.min", r(min(v["lna_arith"] for v in mc.values()), 2))
    put("mc.arith.max", r(max(v["lna_arith"] for v in mc.values()), 2))
    put("mc.plc.arith.min", r(min(v["placebo_arith"] for v in mc.values()), 2))
    put("mc.plc.arith.max", r(max(v["placebo_arith"] for v in mc.values()), 2))
    # 各功能组：成员数、相对孪生显著（q<0.05）的个数、系统性偏移的个数
    Tg = T[T.group != "内标"]
    for a, g in (("hop", "酒花香气物"), ("spice", "香料物"), ("est", "乙酯及其他酯"), ("acet", "乙酸酯"), ("hoh", "高级醇"), ("sul", "硫化物"), ("carb", "羰基与老化物"), ("heat", "热负荷标志物")):
        m = Tg.group == g
        put(f"grp.{a}.n", int(m.sum()))
        put(f"grp.{a}.nsig", int((m & (Tg.q_placebo < 0.05)).sum()))
        put(f"grp.{a}.nsigdown", int((m & (Tg.q_placebo < 0.05) & (Tg.gap_z < 0)).sum()))
        put(f"grp.{a}.nsys", int((m & Tg.systematic).sum()))
    # 不依赖孪生的苦味检验（q1_bitter.py）与物理量尺度匹配的变体
    B = json.load(open(f"{res}/bitter_check.json", encoding="utf-8"))
    put("bt.card", r(abs(B["card_main"]["mean_resid"]), 2))
    put("bt.p", pval(B["card_main"]["p"]))
    put("bt.nneg", B["card_main"]["n_negative"])
    put("bt.range.lo", r(min(abs(x) for x in B["card_range"]), 2))
    put("bt.range.hi", r(max(abs(x) for x in B["card_range"]), 2))
    put("bt.rho", r(B["spearman_clean"], 2))
    put("bt.ibu.lna", r(B["median_bitterness_value"]["lna"], 1))
    put("bt.ibu.clean", r(B["median_bitterness_value"]["clean"], 1))
    put("bt.ibu.bp", r(B["median_bitterness_value"]["blond_pils"], 1))
    assert all(v["mean_resid"] < 0 and v["n_negative"] == 8 and v["p"] < 0.01 for k, v in B["specs"].items() if k.startswith("card_"))
    DM = {"glycerol_log_ratio": "gly", "abv": "abv", "ester_retention_z": "est", "sugar_log_ratio": "sug", "ethanol_log_ratio": "eth", "higher_alcohol_retention_z": "hoh", "hop_retention_log_ratio": "hop"}
    bw = B["within"]  # 8 款酒内部：不依赖孪生的苦味残差对各工艺驱动量（精确置换检验）
    for k_, v_ in bw.items():
        put(f"bt.w.{DM[k_]}.rho", num(v_["rho"], 2, sign=True))
        put(f"bt.w.{DM[k_]}.p", r(v_["p"], 3))
    put("bt.w.ntests", len(bw))
    assert max(bw, key=lambda k: bw[k]["rho"]) == "ester_retention_z" and bw["ester_retention_z"]["p"] < 0.05  # 正文：残差随酯保留程度缩小
    assert bw["sugar_log_ratio"]["rho"] > 0 and bw["sugar_log_ratio"]["p"] > 0.2 and abs(bw["abv"]["rho"]) < 0.3  # 正文：与残糖方向相反且不显著，与酒精度几乎无关
    assert B["median_bitterness_value"]["lna"] > 0.85 * B["median_bitterness_value"]["blond_pils"]  # 正文：苦味值本身并不低
    Sp = pd.read_csv("q1_robust/phys/sensory_gap.csv", index_col=0)
    ip = json.load(open("q1_robust/phys/shift_info.json", encoding="utf-8"))
    for a_ in ("alcohol", "aftertaste", "body", "bitternes", "overall", "A_hops_all", "co2"):
        put(f"ph.{a_}.gapraw", r(abs(Sp.gap_raw06[a_]), 2))
        assert Sp.q_placebo[a_] < 0.05 and Sp.gap_raw06[a_] < 0
    put("ph.bitter.arith", r(ip["match_check"]["bitterness"]["lna_arith"], 2))
    S_ = pd.read_csv(f"{res}/sensory_gap.csv", index_col=0)
    rob_ = S_.index[S_.robust]
    assert all(abs(Sp.gap_raw06[a_]) < abs(S_.gap_raw06[a_]) for a_ in ("alcohol", "aftertaste", "body"))  # 摘要与结论：区间两端依次为物理量尺度与对数尺度匹配
    both_ = rob_[Sp.robust[rob_].values]  # 两种匹配尺度下都稳健的属性
    assert len(both_) == 8 and (Sp.gap_raw06[both_] / S_.gap_raw06[both_]).idxmin() == "bitternes"  # 正文：这 8 项中苦味差距缩小得最多
    assert T.gap_z["X2.furanmethanol"] > 0 and T.systematic["hydroxy.methyl.furfural"] and T.gap_z["hydroxy.methyl.furfural"] < 0
    assert T.q_placebo["furfural"] > 0.05 and T.q_placebo["X5.methylfurfural"] > 0.05
    put("ph.eth.twin", r(float(pd.read_csv("q1_robust/phys/shift_table.csv", index_col=0).loc["ethanol..v.v.", "twin_median_phys"]), 1))
    gm = T[T.group != "内标"].groupby("group").gap_z.median()
    for a, g in (
        ("E", "乙醇与热量"),
        ("gly", "甘油"),
        ("sul", "硫化物"),
        ("acid", "酸与pH"),
        ("est", "乙酯及其他酯"),
        ("acet", "乙酸酯"),
        ("hop", "酒花香气物"),
        ("spice", "香料物"),
        ("malt", "麦芽基质"),
        ("sug", "糖与浸出物"),
        ("hoh", "高级醇"),
    ):
        put(f"grp.{a}.med", num(gm[g], 2, sign=True))
    S = pd.read_csv(f"{res}/sensory_gap.csv", index_col=0)
    raw_ref = D["raw_mean"][np.isin(style, ["Blond", "Pils/Lager"])].mean()
    put("q1.nsens.q05", int((S.q_placebo < 0.05).sum()))
    put("q1.nsens.robust", int(S.robust.sum()))
    for a in S.index:
        put(f"sg.{a}.lna", r(S.lna_raw06[a], 2))
        put(f"sg.{a}.twin", r(S.twin_raw06[a], 2))
        put(f"sg.{a}.bp", r(raw_ref[a], 2))
        put(f"sg.{a}.gap", num(S.gap_std[a], 2))
        put(f"sg.{a}.gapraw", r(abs(S.gap_raw06[a]), 2))
    C = pd.read_csv(f"{res}/consumer_gap.csv", index_col=0)
    for a, k in (("cardboard", "aroma_cardboard"), ("fruity", "taste_fruity"), ("metallic", "taste_metallic"), ("grainy", "aroma_grainy")):
        put(f"cg.{a}.lna", r(100 * C.lna_share_nonzero[k], 1))
        put(f"cg.{a}.clean", r(100 * C.clean_share_nonzero[k], 1))
        put(f"cg.{a}.q", r(C.q_fisher[k], 3))
    chk = json.load(open(f"{res}/extrapolation_check.json"))
    put("chk.rmse.lna", r(chk["log"]["rmse_lna"], 2))
    put("chk.rmse.full", r(chk["log"]["rmse_full_leave_style_out"], 2))
    put("chk.corr", r(chk["log"]["corr_pred_obs_gain"], 2))
    put("chk.slope.log", r(chk["log"]["slope"], 2))
    put("chk.slope.phys", r(chk["phys"]["slope"], 2))
    put("chk.slope.et", r(chk["et"]["slope"], 2))
    put("q1.ethgap.log", r(chk["log"]["ethanol_gap_z"], 1))
    put("q1.ethgap.phys", r(chk["phys"]["ethanol_gap_z"], 1))
    DT = pd.read_csv(f"{res}/decomp_summary_twin.csv").set_index("attribute")
    DB = pd.read_csv(f"{res}/decomp_summary_blondpils.csv").set_index("attribute")
    for a in DT.index:
        t = DT.loc[a]
        for k, c in (
            ("obs", "observed_gap"),
            ("exp", "explained_log"),
            ("explo", "explained_log_lo"),
            ("exphi", "explained_log_hi"),
            ("expphys", "explained_phys"),
            ("E", "E_log"),
            ("Emin", "E_min"),
            ("Emax", "E_max"),
            ("F", "F_log"),
            ("Flo", "F_log_lo"),
            ("Fhi", "F_log_hi"),
            ("Flast", "F_last_phys"),
            ("Flastlo", "F_last_phys_lo"),
            ("Flasthi", "F_last_phys_hi"),
            ("FafterE", "F_after_E_first_phys"),
            ("un", "unexplained_log"),
            ("unphys", "unexplained_phys"),
            ("R", "R_log"),
        ):
            put(f"dc.{a}.{k}", num(t[c], 2))
        put(f"dc.{a}.pun", pval(t.p_unexplained_log))
        put(f"dc.{a}.punphys", pval(t.p_unexplained_phys))
        put(f"dc.{a}.share", r(100 * t.explained_log / t.observed_gap, 0))
        put(f"dc.{a}.sharephys", r(100 * t.explained_phys / t.observed_gap, 0))
        b = DB.loc[a]
        put(f"bp.{a}.obs", num(b.observed_gap, 2))
        put(f"bp.{a}.exp", num(b.explained_log, 2))
    F = pd.read_csv(f"{res}/process_fingerprint.csv")
    for _, f in F.iterrows():
        b = int(f.beer)
        put(f"fp.{b}.gly", r(f.glycerol_ratio, 2))
        put(f"fp.{b}.gfs", ratio(f.sugars_GFS_ratio))
        put(f"fp.{b}.overall", num(f.overall_gap, 2, sign=True))
    assert abs(np.exp(np.log(F.bitterness_ratio).mean()) - b_["lna_geo"]) < 2e-3  # 指纹表与匹配检查用的是同一口径
    assert list(F.beer[F.CO2_ratio.isna()]) == [10]  # 酒 10 的二氧化碳未检测，图中留空
    assert sorted(F.overall_gap.abs().nsmallest(3).index) == sorted(F.index[F.beer.isin([10, 141, 223])])  # 正文：综合评价差距最小的三款
    put("fp.hi.overall", num(F.overall_gap[F.glycerol_ratio >= 0.4].mean(), 2))
    put("fp.lo.overall", num(F.overall_gap[F.glycerol_ratio < 0.4].mean(), 2))
    assert (F.glycerol_ratio >= 0.4).sum() == 4
    A = pd.read_csv(f"{res}/within_lna_association.csv")
    for _, a in A.iterrows():
        d = {
            "glycerol_log_ratio": "gly",
            "abv": "abv",
            "ester_retention_z": "est",
            "sugar_log_ratio": "sug",
            "ethanol_log_ratio": "eth",
            "higher_alcohol_retention_z": "hoh",
            "hop_retention_log_ratio": "hop",
        }[a.driver]
        put(f"wl.{a.attribute}.{d}.rho", num(a.spearman, 2, sign=True))
        put(f"wl.{a.attribute}.{d}.p", r(a.p_exact, 3))
    put("wl.ntests", len(A))
    Aw = A.set_index(["attribute", "driver"])
    assert Aw.loc[("body", "sugar_log_ratio"), "spearman"] > 0.7 and Aw.loc[("body", "sugar_log_ratio"), "p_exact"] < 0.05  # 正文：残糖越多酒体差距越小
    assert Aw.loc[("sweetness", "sugar_log_ratio"), "spearman"] > 0.7 and Aw.loc[("sweetness", "sugar_log_ratio"), "p_exact"] < 0.05  # 正文：残糖越多甜味越高
    assert Aw.loc[("bitternes", "ester_retention_z"), "spearman"] > 0.7 and abs(Aw.loc[("bitternes", "sugar_log_ratio"), "spearman"]) < 0.3  # 以孪生差距计，苦味同样随酯保留而缩小、与残糖无关
    cr = pd.read_csv(f"{res}/within_lna_driver_corr.csv", index_col=0)
    put("wl.gly.hop.rho", num(cr.loc["glycerol_log_ratio", "hop_retention_log_ratio"], 2, sign=True))
    put("wl.nhopcal", int(((T.group == "酒花香气物") & D["scale"].reindex(T.index).isin(["log10", "raw_to_log10"])).sum()))
    put("fp.acald.max", r(F.acetaldehyde_ratio.max(), 2))
    six = F[~F.beer.isin([40, 141])]
    assert int(six.loc[six.sugars_GFS_ratio.idxmin(), "beer"]) == 86 and int(six.loc[six.sugars_GFS_ratio.idxmax(), "beer"]) == 10  # 正文：其余六款残糖为孪生的 x 到 y 倍
    hi3 = F[F.beer.isin([10, 223, 155])]
    assert (hi3.glycerol_ratio >= 0.495).all() and int(hi3.loc[hi3.sugars_GFS_ratio.idxmin(), "beer"]) == 223  # 正文：甘油保留率五成到七成的三款，残糖 31–228 倍
    Tz = np.load(f"{res}/twins.npz")
    i10 = int(np.where(X.beer.values == 10)[0][0])
    for a_, c_ in (("lin", "linalool"), ("cit", "citronellol"), ("ger", "geraniol")):
        j_ = chem.index(c_)
        put(f"fp.10.{a_}", r(10 ** (Tz["Xc"][i10, j_] - Tz["W"][i10] @ Tz["Xc"][:, j_]), 1))
    # ---- 正文措辞的复核（不一致则报错）与逐酒的酒花香气物保留率
    sty = np.asarray(style)
    il_ = np.where(lna)[0]
    Wz, Xz = Tz["W"], Tz["Xc"]
    arith = {k: v["lna_arith"] for k, v in mc.items()}
    assert sorted(arith, key=arith.get)[:2] == ["betaglucan.mg.L.", "bitterness"]  # 正文：β-葡聚糖与苦味值差得最多
    calb = pd.to_numeric(D["s8"]["Calibrated chemical dataset"].assign(beer=lambda d: d.beer.astype(int)).set_index("beer").reindex(X.beer.values)["bitterness"], errors="coerce").values
    don = Wz[il_].max(0) > 0.1  # 在某款低/无醇啤酒的孪生中权重超过 0.1 的供体
    assert (don & (sty == "Hoppy") & (calb > 45)).any() and (don & (sty == "Brut") & (calb == 0)).any()  # 正文：供体里既有苦味值接近 50 的 Hoppy，也有苦味值为零的 Brut
    assert np.median(D["abv"][np.isin(sty, ["Blond", "Pils/Lager"])]) < float(T.twin_median_phys["ethanol..v.v."])  # 正文：孪生乙醇中位数高于 Blond 与 Pils/Lager
    assert T.systematic[["citronellol", "Z.nerolidol", "X.E..2.nonenal", "X3.methylbutanal"]].all()
    for c_ in ("linalool", "geraniol"):
        assert T.q_placebo[c_] < 0.05 and T.q_blond_pils[c_] >= 0.05 and not T.systematic[c_] and 0.08 < T.ratio_phys[c_] < 0.13
    assert T.gap_z["X2.3.butanedione"] < 0 and not T.systematic["X2.3.butanedione"] and T.q_placebo["SO2.mg.L."] > 0.5
    assert int((Tg.group == "硫化物").sum()) == 8 and int(((D["abv"][lna]) <= 0.5).sum()) == 5
    assert set(S.index[S.robust]) - set(Sp.index[Sp.robust]) == {"F_malt_cara"}  # 正文：物理量尺度匹配下除焦糖麦芽味外都保持稳健
    for a_ in ("alcohol", "body", "overall"):
        assert DT.loc[a_, "F_last_phys_lo"] > 0  # 正文：副产物块最后进入时对这三项的贡献仍为正
    tabattr = ["alcohol", "aftertaste", "bitternes", "body", "A_hops_all", "co2", "A_esters_all", "overall"]
    assert DT.loc[tabattr, "R_log"].idxmax() == "A_hops_all"  # 正文：原料与工艺块最大的一项落在酒花香上
    hopcal = ((T.group == "酒花香气物") & D["scale"].reindex(T.index).isin(["log10", "raw_to_log10"])).values
    hopret = 10 ** (Xz - Wz @ Xz)[il_][:, [chem.index(c) for c in T.index[hopcal]]].mean(1)
    rawv = D["raw_mean"].values.astype(float)
    jh = D["sens"].index("A_hops_all")
    hopgap = (rawv - Wz @ rawv)[il_, jh]
    bl = X.beer.values[il_]
    for b_, hr in zip(bl, hopret):
        put(f"fp.{int(b_)}.hop", r(hr, 2))
    top2 = set(bl[np.argsort(-hopret)[:2]])
    assert top2 == {10, 223} and (hopgap[np.isin(bl, [10, 223])] >= 0).all()  # 正文：酒花香气物保留率最高的两款 0.0%vol 酒，酒花香不低于孪生
    rest = hopgap[~np.isin(bl, [10, 223])]
    assert (rest < 0).all()
    put("fp.hop6.lo", r(abs(rest).min(), 1))
    put("fp.hop6.hi", r(abs(rest).max(), 1))
    put("fp.hop6.ret.lo", r(hopret[~np.isin(bl, [10, 223])].min(), 2))
    put("fp.hop6.ret.hi", r(hopret[~np.isin(bl, [10, 223])].max(), 2))
    put("fp.lo.etac.med", r(F.ethyl_acetate_ratio[F.glycerol_ratio < 0.4].median(), 2))
    put("fp.hi.etac.med", r(F.ethyl_acetate_ratio[F.glycerol_ratio >= 0.4].median(), 2))
    L = pd.read_csv(f"{res}/design_levers.csv").set_index("lever")
    g4 = L.loc[["酒花香气物", "高级醇", "甘油", "CO2"], "gain_joint_log"]
    assert g4.is_monotonic_decreasing and L.gain_joint_log[L.allowed.astype(bool)].drop("乙酯及其他酯").max() == g4.iloc[0]  # 正文：酯之后依次是酒花香气物、高级醇、甘油、二氧化碳
    assert (L.loc[["乙酯及其他酯", "酒花香气物", "高级醇", "甘油", "CO2"], "gain_lo"] > 0).all() and L.loc["乙酸酯", "gain_lo"] < 0 < L.loc["乙酸酯", "gain_hi"]
    for a, g in (("est", "乙酯及其他酯"), ("acet", "乙酸酯"), ("hoh", "高级醇"), ("gly", "甘油")):
        t = L.loc[g]
        put(f"lv.{a}.gain", r(100 * t.gain_joint_log, 0))
        put(f"lv.{a}.lo", num(100 * t.gain_lo, 0))
        put(f"lv.{a}.hi", r(100 * t.gain_hi, 0))
        put(f"lv.{a}.body", num(t.d_body, 2, sign=True))
        put(f"lv.{a}.bodylo", num(t.d_body_lo, 2, sign=True))
        put(f"lv.{a}.bodyhi", num(t.d_body_hi, 2, sign=True))
        put(f"lv.{a}.ester", num(t.d_A_esters_all, 2, sign=True))
        put(f"lv.{a}.esterlo", num(t.d_A_esters_all_lo, 2, sign=True))
        put(f"lv.{a}.esterhi", num(t.d_A_esters_all_hi, 2, sign=True))
    for a, g in (("hop", "酒花香气物"), ("co2", "CO2")):
        t = L.loc[g]
        put(f"lv.{a}.gain", r(100 * t.gain_joint_log, 0))
        put(f"lv.{a}.lo", num(100 * t.gain_lo, 0))
        put(f"lv.{a}.hi", r(100 * t.gain_hi, 0))
        put(f"lv.{a}.n", int(t.n_members))
    put("lv.hop.hops", num(L.loc["酒花香气物"].d_A_hops_all, 2, sign=True))
    put("lv.hop.hopslo", num(L.loc["酒花香气物"].d_A_hops_all_lo, 2, sign=True))
    put("lv.hop.hopshi", num(L.loc["酒花香气物"].d_A_hops_all_hi, 2, sign=True))
    put("lv.co2.co2", num(L.loc["CO2"].d_co2, 2, sign=True))
    put("lv.co2.co2lo", num(L.loc["CO2"].d_co2_lo, 2, sign=True))
    put("lv.co2.co2hi", num(L.loc["CO2"].d_co2_hi, 2, sign=True))
    put("lv.est.n", int(L.loc["乙酯及其他酯"].n_members))
    excl0 = sorted(L.index[(L.gain_lo > 0) & L.allowed.astype(bool)])  # 收益的 95% 区间不含零的抓手
    put("lv.nexcl0", len(excl0))
    V["_lv.excl0"] = "；".join(excl0)
    put("dc.B", int(chk.get("n_boot", 0)))
    PL = pd.read_csv(f"{res}/design_plans.csv")
    PF = PL[PL.feasible].sort_values("gain_joint_log", ascending=False)
    b = PF.iloc[0]
    core3 = {"乙酯及其他酯", "高级醇", "酒花香气物"}
    b3 = PF[PF.n == 3].iloc[0]
    assert set(b3.levers.split(" + ")) == core3, b3.levers  # 正文：三个抓手的最优组合
    assert core3 <= set(b.levers.split(" + ")), b.levers  # 正文：四个抓手的最优组合是在这三者上再加一个
    V["_pl.best.levers"] = b.levers
    put("pl.best.gain", r(100 * b.gain_joint_log, 0))
    put("pl.best.lo", r(100 * b.gain_lo, 0))
    put("pl.best.hi", r(100 * b.gain_hi, 0))
    put("pl.best.overall", num(b.d_overall, 2))
    put("pl.core3.gain", r(100 * b3.gain_joint_log, 0))
    put("pl.core3.lo", r(100 * b3.gain_lo, 0))
    put("pl.core3.hi", r(100 * b3.gain_hi, 0))
    put("pl.core3.overall", num(b3.d_overall, 2))
    put("pl.add4", r(100 * (b.gain_joint_log - b3.gain_joint_log), 0))
    # ---- 缺陷事件口径
    raw = D["raw_mean"].values
    Y = D["Y"][D["sens"]].values
    fj = [D["sens"].index(f) for f in fc.FAULTS]
    E = raw[:, fj] >= 1.5
    E2 = Y[:, fj] > 1.0
    put("ev.n", int(E.any(1).sum()))
    put("ev.rate", r(100 * E.any(1).mean(), 1))
    put("ev.rate.std", r(100 * E2.any(1).mean(), 1))
    put("ev.agree", r(100 * (E.any(1) == E2.any(1)).mean(), 1))
    put("ev.rate.ge10", r(100 * (raw[:, fj] >= 1.0).any(1).mean(), 1))
    put("ev.rate.ge20", r(100 * (raw[:, fj] >= 2.0).any(1).mean(), 1))
    for q, f in enumerate(fc.FAULTS):
        put(f"ev.n.{f}", int(E[:, q].sum()))
    # ---- 正文中直接写出的常数在这里复核（不一致则报错）
    Z = np.load(f"{res}/twins.npz")["Z"]
    put("d.nz6", int(((np.abs(Z[~lna]) > 6).sum(0) > 0).sum()))  # 全醇啤酒中出现 |z|>6 单元格的字段数（下限值造成的极端负值）
    lact = pd.Series(10 ** X["lactic_acid.mg.L."].values).groupby(style).median().round(0)
    sour = info["sour_styles"]
    assert lact[sour].min() == 571 and lact[sour].max() == 2356 and lact.drop(sour).max() == 160, lact.to_dict()
    cal = D["s8"]["Calibrated chemical dataset"]
    assert r(100 * (cal["DMS"] > 19).mean(), 1) == "62.4" and r(100 * (cal["X2.3.butanedione"] > 0.09).mean(), 1) == "68.8"
    R = pd.read_csv(fc.PUBLIC + "/Raw sensory data anonymized.csv", encoding="latin-1")
    cnt = R.groupby("beer_name").size()
    assert (len(R), cnt.min(), cnt.max(), cnt.median()) == (2197, 3, 31, 8.0)
    assert int(lna.sum()) == 8 and sum(np.isin(style, ["Blond", "Pils/Lager"])) == 42 and len(sour) == 6 and int(np.isin(style, sour).sum()) == 44
    # ---- 表：代表性化合物
    rows = [
        ("ethanol..v.v.", "乙醇"),
        ("ethyl_acetate", "乙酸乙酯"),
        ("ethyl_hexanoate", "己酸乙酯"),
        ("ethyl_octanoate", "辛酸乙酯"),
        ("isopentyl_acetate", "乙酸异戊酯"),
        ("isoamyl_alcohol", "异戊醇"),
        ("isobutanol", "异丁醇"),
        ("glycerol", "甘油"),
        ("lactic_acid.mg.L.", "乳酸"),
        ("pH", "pH"),
        ("GFS", "残糖（葡萄糖+果糖+蔗糖）"),
        ("CO2.PSI.", "二氧化碳"),
        ("acetaldehyde", "乙醛"),
        ("X3.methylbutanal", "3-甲基丁醛"),
        ("X.E..2.nonenal", "反-2-壬烯醛"),
        ("X2.3.butanedione", "双乙酰"),
        ("DMS", "二甲基硫"),
        ("citronellol", "香茅醇"),
        ("linalool", "芳樟醇"),
        ("X2.furanmethanol", "糠醇"),
        ("hydroxy.methyl.furfural", "5-羟甲基糠醛"),
    ]
    unit = {"v/v": "\\%vol", "mg/L": "mg/L", "ug/L": "$\\mu$g/L", "g/L": "g/L", "pH": "", "kcal%": "kcal", "PSI": "PSI", "A.U.": "任意单位"}
    out = [
        "\\begin{table}[!htbp]\\centering\\small",
        "\\caption{代表性化合物的偏移。浓度为 8 款酒的中位数，孪生的浓度为供体酒浓度的加权几何平均；浓度比为 8 款酒各自与其孪生之比的几何平均；偏移为低/无醇减孪生，单位是全醇啤酒在对数尺度上的标准差；$q$ 为安慰剂置换检验经 BH 校正的值；$g$ 为相对 Blond+Pils/Lager 的 Hedges $g$。糠醇与 5-羟甲基糠醛不在定标表内，没有物理浓度；3-甲基丁醛的定标值为任意单位。}\\label{tab:compounds}",
        "\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}{llrrlrrrrc}\\toprule",
        "化合物 & 功能组 & 低/无醇 & 孪生 & 单位 & 浓度比 & 偏移 & $q$ & $g$ & 系统性\\\\\\midrule",
    ]
    for f, cn in rows:
        t = T.loc[f]
        ph = np.isfinite(t.lna_median_phys)
        out.append(
            " & ".join(
                [
                    cn,
                    t.group.replace("pH", " pH").replace("CO2", "二氧化碳"),
                    phys(t.lna_median_phys),
                    phys(t.twin_median_phys),
                    unit.get(str(t.unit), "") if ph else "",
                    ratio(t.ratio_phys),
                    num(t.gap_z, 2, sign=True),
                    "<0.001" if t.q_placebo < 0.001 else r(t.q_placebo, 3),
                    num(t.g_blond_pils, 2, sign=True),
                    "是" if bool(t.systematic) else "否",
                ]
            )
            + "\\\\"
        )
    out += ["\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}"]
    os.makedirs("paper/tables", exist_ok=True)
    open("paper/tables/tab_q1_compounds.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
    # ---- 表：分解
    cn = {
        "alcohol": "酒精感",
        "aftertaste": "余味",
        "bitternes": "苦味",
        "body": "酒体",
        "A_hops_all": "酒花香",
        "co2": "杀口感",
        "A_esters_all": "酯香",
        "overall": "综合评价",
    }
    out = [
        "\\begin{table}[!htbp]\\centering\\small",
        "\\caption{感官差距的分解（附件 4 标准化单位；方括号为 " + str(chk.get("n_boot", 0)) + " 次自助重抽样的 95\\% 区间，重抽样沿用全样本选定的正则强度；乙醇份额一栏为各口径下的最小值与最大值；未解释一栏括号内为安慰剂置换 $p$ 值）}\\label{tab:decomp}",
        "\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}{lrlrcll}\\toprule",
        "属性 & 实测差距 & 已解释（对数尺度） & 物理尺度 & 乙醇份额区间 & 发酵副产物 & 未解释\\\\\\midrule",
        "\\multicolumn{7}{l}{\\textit{参照：全醇孪生}}\\\\",
    ]
    for a, c in cn.items():
        t = DT.loc[a]
        out.append(
            f"{c} & {num(t.observed_gap)} & {num(t.explained_log)} [{num(t.explained_log_lo)}, {num(t.explained_log_hi)}] & {num(t.explained_phys)} & {num(t.E_min)} -- {num(t.E_max)} & {num(t.F_log)} [{num(t.F_log_lo)}, {num(t.F_log_hi)}] & {num(t.unexplained_log, sign=True)}（$p{pval(t.p_unexplained_log)}$）\\\\"
        )
    out.append("\\midrule\\multicolumn{7}{l}{\\textit{参照：Blond+Pils/Lager 均值}}\\\\")
    for a, c in cn.items():
        t = DB.loc[a]
        out.append(
            f"{c} & {num(t.observed_gap)} & {num(t.explained_log)} [{num(t.explained_log_lo)}, {num(t.explained_log_hi)}] & {num(t.explained_phys)} & {num(t.E_min)} -- {num(t.E_max)} & {num(t.F_log)} [{num(t.F_log_lo)}, {num(t.F_log_hi)}] & --\\\\"
        )
    out += ["\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}"]
    open("paper/tables/tab_q1_decomp.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")


def rework(res1="q1", res2="q2"):
    """图与正文重写后新增的数值，以及支撑新措辞的核对。"""
    import glob

    info = json.load(open(f"{res1}/shift_info.json"))
    mc = info["match_check"]
    put("mc.geo.min", r(min(v["lna_geo"] for v in mc.values()), 2))
    put("mc.geo.max", r(max(v["lna_geo"] for v in mc.values()), 2))
    T = pd.read_csv(f"{res1}/shift_table.csv", index_col=0)
    put("sh.eth.absz", r(abs(T.gap_z["ethanol..v.v."]), 1))
    E = pd.read_csv(f"{res1}/extrapolation_per_beer.csv")
    for a in ("aftertaste", "overall"):
        put(f"ex.{a}.nbelow", int((E[f"{a}_obs"] < E[f"{a}_pred_log"]).sum()))
        assert (E[f"{a}_obs"] < E[f"{a}_pred_log"]).sum() >= 6  # 正文：余味与综合评价的点多数落在对角线下方
    for a in ("alcohol", "body"):  # 正文：酒精感与酒体的点落在对角线两侧
        d = E[f"{a}_obs"] - E[f"{a}_pred_log"]
        assert abs(d.mean()) < 0.15 and 2 <= (d < 0).sum() <= 6
    S = pd.read_csv(f"{res1}/sensory_gap.csv", index_col=0)
    assert (S.q_placebo[["sweetness", "acidity"]] > 0.05).all()  # 正文：甜味与酸味没有显著差异
    Sp = pd.read_csv("q1_robust/phys/sensory_gap.csv", index_col=0)
    g3 = [-(S.gap_raw06[a]) for a in ("alcohol", "aftertaste", "body")] + [(Sp.twin_raw06 - Sp.lna_raw06)[a] for a in ("alcohol", "aftertaste", "body")]
    assert 1.0 <= min(g3) and max(g3) <= 3.0  # 摘要：酒精感、余味与酒体低 1--3 个卡面等级
    R = pd.read_csv(f"{res2}/main_detail_reliab.csv")
    r0 = R[R.group == "mcar00"].sort_values("bin")
    put("q2.rel.hip", r(100 * r0.event_rate.iloc[-1], 0))
    put("q2.rel.lop", r(100 * r0.event_rate.iloc[0], 0))
    assert (np.diff(r0.event_rate.values) > 0).all() and (np.abs(r0.p_mean - r0.event_rate) < 0.08).all()  # 正文：预测概率与实际发生率逐组吻合
    fs = sorted(glob.glob(f"{res2}/pred/main_r*f*.npz"))
    wf = np.mean([np.load(f)["w_flt"][0] for f in fs], 0)
    put("q2.w.flt.rt", r(100 * wf[2], 0))
    Sm = pd.read_csv(f"{res2}/main_summary.csv").set_index("group")
    rates = ("mcar00", "mcar30", "mcar50", "mcar70")
    cov = [Sm.loc[g, "cover_t40"] for g in rates]
    put("q2.cov.all4.min", r(100 * min(cov), 1))
    put("q2.cov.all4.max", r(100 * max(cov), 1))
    for g in rates:  # 正文：融合在各缺失档都高于任一单路
        assert Sm.loc[g, "r2_t40"] > max(Sm.loc[g, f"r2_t40_{k}"] for k in ("et", "krr", "card", "style"))
    assert Sm.loc["blk_calibrated70", "r2_t40"] >= Sm.loc["mcar00", "r2_t40"]  # 小结：只测定标表 70 项即可保住全部感官预测性能
    # 预警单示例（图）：与 figs_q2.DEMO_BATCH 一致的样本外批次
    import figs_q2

    b = figs_q2.DEMO_BATCH
    row = pd.read_csv(f"{res2}/demo/batch_summary.csv").set_index("batch").loc[b]
    tr = pd.read_csv(f"{res2}/demo/demo_truth.csv").set_index("batch").loc[b]
    sen = pd.read_csv(f"{res2}/demo/batch_sensory.csv")
    sen = sen[(sen.batch == b) & sen.in_40].set_index("attribute")
    D = fc.load_q1()
    beer = int(b.split("_")[1].replace("beer", ""))
    y = D["Y"].loc[D["X"].beer.values == beer].iloc[0]
    members = row.style_set_90.split("; ")
    put("dm.beer", beer)
    put("dm.nmiss", 231 - int(row.n_measured))
    put("dm.missp", r(100 * row.missing_rate, 0))
    put("dm.info", r(100 * row.info_retention, 0))
    put("dm.style", row.style_top1)
    put("dm.top1p", r(row.style_top1_prob, 2))
    put("dm.setn", len(members))
    put("dm.nin40", int(sum(sen.lo90[k] <= y[k] <= sen.hi90[k] for k in sen.index)))
    put("dm.pfault", r(100 * row.fault_prob, 0))
    # 正文：未测酒花来源物；首选判定与真实风格一致且在预测集内；缺陷概率低于总体发生率（绿色），评审团实测未出现缺陷
    assert b.endswith("blk_no_hops") and row.style_top1 == tr.true_style and tr.true_style in members
    assert row.fault_alarm == "绿" and int(tr.fault_event) == 0
    nxt = [fc.CHEM_CN.get(k, k) for k in str(row.measure_next).split("; ")]
    assert nxt[0] == "苦味值", nxt  # 正文：补测建议的第一项
    din = pd.read_csv(f"{res2}/demo/demo_input.csv").set_index("batch").loc[b]
    assert int(din.isna().sum()) == 231 - int(row.n_measured)
    assert all(pd.isna(din[k]) for k in str(row.measure_next).split("; "))  # 正文：补测建议都落在这一批次没测的酒花来源物上
    Stm = json.load(open(f"{res2}/style_map.json"))
    clm = dict(zip(Stm["styles"], Stm["clade"]))
    assert len({clm[m_] for m_ in members}) == 1 and clm[members[0]] == clm[Stm["leaf_order"][0]]  # 正文：三个候选同属分支 Ⅰ
    assert int(V["dm.nin40"]) == 39 and len(sen) == 40
    for t in ("tab_q1_compounds", "tab_q1_decomp", "tab_q2_ablation"):  # 放在附录的表不浮动
        pth = f"paper/tables/{t}.tex"
        txt = open(pth, encoding="utf-8").read().replace("\\begin{table}[!htbp]", "\\begin{table}[H]")
        open(pth, "w", encoding="utf-8").write(txt)


def bold(res1="q1", res2="q2"):
    """新版图（孪生几何、Circos 包络、抓手 UpSet、评审团信度上限、决策曲线、风格谱系、退化扇、覆盖率分层）在正文中引用的数值与核对。"""
    G = json.load(open(f"{res1}/geometry.json"))
    pre, fe = G["pre"], G["ferm"]
    put("geo.B", G["B"])
    put("geo.ndonor", G["n_donor"])
    put("geo.pre.n", pre["n_features"])
    put("geo.ferm.n", fe["n_features"])
    put("geo.pre.obs", r(pre["obs_rms"], 2))
    put("geo.pre.q95", r(pre["null_q95"], 2))
    put("geo.pre.p", r(pre["p"], 2))
    put("geo.ferm.obs", r(fe["obs_rms"], 2))
    put("geo.ferm.q95", r(fe["null_q95"], 2))
    put("geo.ferm.ratio", r(fe["obs_rms"] / fe["null_q95"], 1))
    assert pre["p"] > 0.05 and fe["p"] < 1e-4  # 正文：匹配特征上位移不显著，发酵产物上 p<10^{-4}
    ang = fe["angle_deg"]
    assert all(-150 < a < -30 for a in ang)  # 正文：8 条位移都朝第二主成分的负方向
    put("geo.ang.lo", num(min(ang), 0))
    put("geo.ang.hi", num(max(ang), 0))
    put("geo.ang.dev", r(max(abs(x + 90) for x in ang), 0))
    put("geo.ferm.cap", r(100 * fe["captured_2d"], 0))
    put("geo.pre.ev1", r(100 * pre["ev12"][0], 0))
    put("geo.pre.ev2", r(100 * pre["ev12"][1], 0))
    put("geo.ferm.ev1", r(100 * fe["ev12"][0], 0))
    put("geo.ferm.ev2", r(100 * fe["ev12"][1], 0))
    put("geo.nenv", G["n_beyond_env95"])
    assert G["per_compound_null_replayed"]

    L = pd.read_csv(f"{res1}/design_plans.csv")
    feas = L[L.feasible].sort_values("gain_joint_log", ascending=False)
    put("lv.ncomb", len(L))
    put("lv.nfeas", int(L.feasible.sum()))
    top = feas.head(18)
    assert top.levers.str.contains("乙酯及其他酯").all()  # 图与正文：前 18 个可行组合全含乙酯

    A = json.load(open(f"{res2}/attr_reliability.json"))
    put("rel.mean", r(A["reliability_mean"], 2))
    put("rel.min", r(A["reliability_min"], 2))
    put("rel.max", r(A["reliability_max"], 2))
    put("rel.share", r(100 * A["share_of_means"], 0))
    put("rel.share.med", r(100 * A["share_median"], 0))
    put("rel.nbeer", A["n_beers"])
    put("rel.nrep", A["n_rep"])
    assert A["n_r2_above_ceiling"] == 0  # 正文：没有一项属性的 R² 超过其信度
    Ra = pd.read_csv(f"{res2}/attr_reliability.csv", index_col=0)
    for a in ("lactic", "acidity", "bitternes", "acetic", "A_hops_woody", "F_esters_flower", "A_esters_flower"):
        put(f"rel.{a}.rel", r(Ra.reliability[a], 2))
        put(f"rel.{a}.share", r(100 * Ra.share_0[a], 0))
    top4 = Ra[Ra.reliability > 0.5].sort_values("share_0", ascending=False).index[:4].tolist()
    assert top4 == ["lactic", "acidity", "bitternes", "acetic"], top4  # 正文：信度较高的属性中这四项最接近上限
    low3 = Ra.sort_values("reliability").index[:3].tolist()
    assert low3 == ["A_hops_woody", "F_esters_flower", "A_esters_flower"], low3

    Dc = json.load(open(f"{res2}/decision_curve.json"))
    put("dcv.prev", r(100 * Dc["prevalence"], 1))
    for k, g in (("0", "mcar00"), ("70", "mcar70")):
        put(f"dcv.{k}.lo", r(Dc[g]["t_lo_005"], 2))
        put(f"dcv.{k}.hi", r(Dc[g]["t_hi_005"], 2))
        put(f"dcv.{k}.gain", r(100 * Dc[g]["nb_max_gain"], 1))
        put(f"dcv.{k}.t", r(Dc[g]["t_max_gain"], 2))
        assert Dc[g]["contiguous_005"]  # 正文：模型占优的阈值是一个连续区间

    St = json.load(open(f"{res2}/style_map.json"))
    put("sty.acc0", r(100 * St["acc0"], 0))
    put("sty.acc70", r(100 * St["acc70"], 0))
    put("sty.nstyle", len(St["styles"]))
    for k in ("1", "2", "3"):
        put(f"sty.near{k}", r(100 * St["near"][k]["observed"], 0))
        put(f"sty.rand{k}", r(100 * St["near"][k]["random"], 1))
    tc = [tuple(t[:2]) for t in St["top_confusions"][:4]]
    assert tc == [("Tripel", "Blond"), ("Blond", "Tripel"), ("Dubbel", "Brown"), ("Amber", "Blond")], tc  # 正文点名的四对混淆
    # 谱系的三个分支（按叶序自上而下记为 Ⅰ、Ⅱ、Ⅲ）与留在分支之内的错判
    cl = dict(zip(St["styles"], St["clade"]))
    branch = []
    for nm in St["leaf_order"]:
        if not branch or cl[nm] != cl[branch[-1][0]]:
            branch.append([])
        branch[-1].append(nm)
    assert len(branch) == 3 and [len(b_) for b_ in branch] == [10, 6, 6]
    sour = json.load(open(f"{res1}/shift_info.json"))["sour_styles"]
    assert sorted(branch[2]) == sorted(sour)  # 正文：分支 Ⅲ 正是问题一按乳酸断层排除的六个酸啤风格
    assert {"Blond", "Tripel", "Dubbel", "Strong ale", "Brown", "Amber"} <= set(branch[0])  # 正文举例
    assert {"Pils/Lager", "Wheat", "Saison", "Hoppy", "Low/No alcohol"} <= set(branch[1])
    order_ = St["leaf_order"]
    for a_, b_ in (("Blond", "Amber"), ("Amber", "Tripel"), ("Tripel", "Strong ale"), ("Brown", "Dubbel"), ("Low/No alcohol", "Pils/Lager")):
        assert abs(order_.index(a_) - order_.index(b_)) == 1, (a_, b_)  # 正文：这些风格在树上相邻
    put("sty.clade.in", r(100 * St["in_clade"]["observed"], 0))
    put("sty.clade.rand", r(100 * St["in_clade"]["random"], 0))
    put("sty.clade.n1", len(branch[0]))
    Sm_ = np.load(f"{res2}/style_map.npz")["M0"].copy()
    np.fill_diagonal(Sm_, 0)
    i_lna = St["styles"].index("Low/No alcohol")
    assert St["styles"][int(Sm_[i_lna].argmax())] == "Pils/Lager"  # 正文：低/无醇啤酒最常被判成 Pils/Lager
    cross = Sm_[np.array(St["clade"])[:, None] != np.array(St["clade"])[None, :]].max()
    assert cross < 0.5 * Sm_.max()  # 正文：跨分支的弧都比较细

    Ad = json.load(open(f"{res2}/imp_attr_r2.json"))
    for k in ("copula", "knn_z", "iter_z", "knn", "iter", "median"):
        put(f"ad.{k.replace('_', '')}.f70", r(100 * Ad["methods"][k]["70"]["frac_drop"], 0))
    put("ad.copula.q50", num(Ad["methods"]["copula"]["70"]["q50"], 2))
    put("ad.median.q50", num(Ad["methods"]["median"]["70"]["q50"], 2))
    fr = {k: v["70"]["frac_drop"] for k, v in Ad["methods"].items() if k != "unmatched"}
    assert min(fr, key=fr.get) == "copula" and max(fr, key=fr.get) == "median"

    Cv = json.load(open(f"{res2}/cover_strata.json"))
    put("cv.nattr", Cv["n_per_attr"])
    put("cv.band.lo", r(100 * Cv["band"][0], 1))
    put("cv.band.hi", r(100 * Cv["band"][1], 1))
    for k, sc in (("own", "mcar70_d0"), ("unm", "mcar70_d0@unmatched"), ("knnz", "mcar70_d0@knn_z"), ("med", "mcar70_d0@median")):
        put(f"cv.{k}.min", r(100 * Cv["attr"][sc]["min"], 1))
        put(f"cv.{k}.nb", Cv["attr"][sc]["n_below"])
    assert Cv["attr"]["mcar70_d0"]["n_below"] == 0 and Cv["attr"]["mcar70_d0"]["n_above"] == 0  # 正文：本文方案 40 项全部落在容许带内
    assert Cv["attr"]["mcar70_d0@unmatched"]["n_below"] == 0
    assert Cv["attr"]["mcar70_d0@median"]["worst"] == ["bitternes", "F_hops_all", "F_malt_all"]  # 正文点名的三项
    Ra2 = pd.read_csv(f"{res2}/attr_reliability.csv", index_col=0)
    put("cv.med.worst.r2min", r(Ra2.r2_0[["bitternes", "F_hops_all", "F_malt_all"]].min(), 2))
    assert Ra2.r2_0[["bitternes", "F_hops_all", "F_malt_all"]].min() >= 0.5
    put("cv.str.iv.lo", r(100 * Cv["strata_cover_iv"][0], 1))
    put("cv.str.iv.hi", r(100 * Cv["strata_cover_iv"][1], 1))
    put("cv.str.set.lo", r(100 * Cv["strata_cover_set"][0], 1))
    put("cv.str.set.hi", r(100 * Cv["strata_cover_set"][1], 1))
    Bi = pd.read_csv(f"{res2}/cover_by_info.csv")
    put("cv.r23.info", r(Bi.info_mean.iloc[0], 2))
    assert Bi.scenarios.iloc[0] == "blk_routine23:750"  # 正文：信息量最低的一层全部来自“只测常规 23 项”


def frame(res1="q1", res2="q2"):
    """正文“先总量、后单项”的叙述所需的汇总量：六项目标缺陷的平均解释份额、不动乙醇时的可调部分、
    逐步路径的收益、不经过孪生的组内剂量—反应、信度与 R² 的秩相关。"""
    from scipy.stats import spearmanr

    six = ["overall", "body", "aftertaste", "bitternes", "A_hops_all", "co2"]
    Dd = pd.read_csv(f"{res1}/decomp_summary_twin.csv").set_index("attribute").loc[six]
    sh = {k: float((Dd[c] / Dd.observed_gap).mean()) for k, c in (("exp", "explained_log"), ("E", "E_log"), ("F", "F_log"), ("R", "R_log"))}
    assert abs(sh["E"] + sh["F"] + sh["R"] - sh["exp"]) < 1e-3  # 结果文件保留四位小数
    for k, v in sh.items():
        put(f"six.{k}", r(100 * v, 0))
    fr = sh["F"] + sh["R"]
    put("six.FR", r(100 * fr, 0))
    assert int(r(100 * sh["F"], 0)) + int(r(100 * sh["R"], 0)) == int(r(100 * fr, 0))  # 正文把两项相加
    assert int(r(100 * sh["E"], 0)) + int(r(100 * fr, 0)) == int(r(100 * sh["exp"], 0))
    P = pd.read_csv(f"{res1}/design_plans.csv").set_index("levers")
    path = ["乙酯及其他酯", "乙酯及其他酯 + 酒花香气物", "乙酯及其他酯 + 高级醇 + 酒花香气物", "乙酯及其他酯 + 高级醇 + 甘油 + 酒花香气物"]
    g = [float(P.gain_joint_log[k]) for k in path]
    assert all(bool(P.feasible[k]) for k in path) and all(b > a for a, b in zip(g, g[1:]))
    assert all((g[i + 1] - g[i]) < (g[i] - g[i - 1]) for i in range(1, 3))  # 正文：边际收益递减
    for i, v in enumerate(g):
        put(f"pl.path{i + 1}.gain", r(100 * v, 0))
    put("lv.core3.addr", r(100 * g[2] / fr, 0))
    L = pd.read_csv(f"{res1}/design_levers.csv").set_index("lever")
    rest = L[L.allowed.astype(bool)].drop(index=["乙酯及其他酯", "高级醇", "酒花香气物"]).gain_joint_log
    assert rest.idxmax() == "甘油"  # 正文：三个抓手之外单项收益最高的是甘油
    keep = L.gain_Efirst_phys / L.gain_joint_log  # 正文建议四：三个主要抓手中，酒花香气物的收益受份额划分的影响最小
    assert keep["酒花香气物"] > max(keep["乙酯及其他酯"], keep["高级醇"])
    W = pd.read_csv(f"{res1}/within_lna_raw.csv").set_index(["attribute", "driver"])
    for d, k in (("glycerol_level", "gly"), ("abv", "abv")):
        put(f"wlr.overall.{k}.rho", num(W.spearman[("overall", d)], 2, sign=True))
        put(f"wlr.overall.{k}.p", r(W.p_exact[("overall", d)], 3))
    assert W.p_exact[("overall", "glycerol_level")] < 0.05 < W.p_exact[("overall", "abv")]
    Ra = pd.read_csv(f"{res2}/attr_reliability.csv", index_col=0)
    rho, pv = spearmanr(Ra.reliability, Ra.r2_0)
    put("rel.rho", r(rho, 2))
    top4 = [float(V[f"rel.{k}.share"]) for k in ("lactic", "acidity", "bitternes", "acetic")]
    assert max(top4) == top4[0] and min(top4) == top4[3]  # 结论：四项达到上限的 乙酸味%–乳酸味%
    assert pv < 1e-6
    # 缺陷：融合模型对比单一标志化合物（正文：DMS 与双乙酰上融合模型更高，4VG 的标志化合物本身判别力较强）
    assert float(V["q2.m00.aucdms"]) > float(V["q2.single.dms"]) and float(V["q2.m00.aucdiac"]) > float(V["q2.single.diacetyl"])
    assert float(V["q2.single.X4vg"]) > 0.75
    # 缺陷概率的分层（正文：实际发生率随预测概率逐组上升，最高组是最低组的三倍以上）
    Rb = pd.read_csv(f"{res2}/main_detail_reliab.csv")
    Rb = Rb[Rb.group == "mcar00"].sort_values("bin")
    assert Rb.event_rate.is_monotonic_increasing and Rb.p_mean.is_monotonic_increasing and Rb.event_rate.iloc[-1] > 3 * Rb.event_rate.iloc[0]
    # 结构消融：四档缺失率 × 三次重复逐组比较（正文：全部同向）
    idx = ["scenario", "rep"]
    A = pd.read_csv(f"{res2}/main1_metrics_by_rep.csv").set_index(idx)
    put("st.ncmp", len(A))
    for tag, cols in (("plain", (("fuse", "r2_t40"), ("card", "r2_t40_card"))), ("noaug", (("fuse", "r2_t40"),))):
        B = pd.read_csv(f"{res2}/{tag}_metrics_by_rep.csv").set_index(idx).loc[A.index]
        for k, c in cols:
            nwin = int((A[c] - B[c] > 0).sum())
            assert nwin == len(A), (tag, c, nwin)  # 正文写“全部下降”
            put(f"st.{tag}.{k}.nwin", nwin)
    put("q2.w.reg.cardp", r(100 * float(V["q2.w.reg.card"]), 0))


def pretrained(res2="q2"):
    """完整输入下与两种表格基础模型的对照（q2_pretrained_check.summary）：单独使用的精度与作为第四路并入后的增益。"""
    J = json.load(open(f"{res2}/pretrained_check.json"))
    assert J["n_rep"] == 3
    put("pt.fuse", r(J["fuse"], 3))
    assert V["pt.fuse"] == V["q2.m00.r2"]  # 同一批留出预测：与主评估的无缺失 R2 一致
    put("pt.three", r(J["three"], 3))
    for tag, k in (("tab", "pt"), ("icl", "pt.icl")):
        put(f"{k}.tab" if tag == "tab" else f"{k}.alone", r(J[tag], 3))
        put(f"{k}.four", r(J[f"four_{tag}"], 3))
        put(f"{k}.gain", r(J[f"gain_{tag}"], 3))
        put(f"{k}.gain.lo", r(J[f"gain_{tag}_lo"], 3))
        put(f"{k}.gain.hi", r(J[f"gain_{tag}_hi"], 3))
        put(f"{k}.nup.min", J[f"n_up_{tag}_min"])
        put(f"{k}.nup.max", J[f"n_up_{tag}_max"])
        put(f"{k}.w.tab" if tag == "tab" else f"{k}.w", r(100 * J[f"w_{tag}"], 0))
        put(f"{k}.diff", r(J[f"{tag}_minus_fuse"], 3))
        put(f"{k}.diff.lo", r(J[f"{tag}_minus_fuse_lo"], 3))
        put(f"{k}.diff.hi", r(J[f"{tag}_minus_fuse_hi"], 3))
        assert abs(J[f"{tag}_minus_fuse"]) < 0.01 and J[f"{tag}_minus_fuse_lo"] < 0 < J[f"{tag}_minus_fuse_hi"]  # 正文：单独使用时与三路融合的差距在 95% 区间之内
        assert J[f"gain_{tag}_lo"] > 0 and J[f"gain_{tag}"] < 0.03  # 正文：并入后有小幅而明确的提高
        assert J[tag] > max(J["et"], J["krr"], J["card"])  # 高于任一单路
    put("pt.nest", J["n_estimators"])
    return J


def foundation(res2="q2"):
    """表格基础模型在缺失输入下的对照（q2_pretrained_check.summary_missing）：数值宏与表 tab:q2fm。"""
    R = pd.read_csv(f"{res2}/pretrained_missing.csv").set_index(["task", "model", "mode"])
    J = json.load(open(f"{res2}/pretrained_missing.json"))
    assert J["n_rep"] == 3 and J["n_draw"] == 3  # 正文与表注：3 次重复、每档 3 次抽样
    put("fm.nest", J["n_estimators"])
    g = lambda t, m, k: R.loc[(t, m, k)]
    tags = {("r2", "tabpfn"): "fm.pfn", ("r2", "tabicl"): "fm.icl", ("acc", "tabicl"): "fm.sty.icl"}
    Q = (30, 50, 70)
    for (t, m), tag in tags.items():
        put(f"{tag}.c00", r(g(t, m, "nat").m0, 3))
        for mode in ("nat", "aug", "cmp"):
            for q in Q:
                put(f"{tag}.{mode}{q}", r(g(t, m, mode)[f"m{q}"], 3))
                put(f"{tag}.d{mode}{q}", r(g(t, m, mode)[f"d{q}"], 0))
    for t, tag in (("r2", "fm.our"), ("acc", "fm.sty.our")):
        x = g(t, "ours", "fusion")
        put(f"{tag}.m0", r(x.m0, 3))
        for q in Q:
            put(f"{tag}.m{q}", r(x[f"m{q}"], 3))
            put(f"{tag}.d{q}", r(x[f"d{q}"], 1))
    assert V["fm.our.m0"] == V["q2.m00.r2"] and all(V[f"fm.our.d{q}"] == V[f"q2.m{q}.d.r2"] for q in Q)  # 与表 tab:q2main 的本文一行相同
    assert V["fm.sty.our.m0"] == V["q2.m00.acc"] and all(V[f"fm.sty.our.d{q}"] == V[f"q2.m{q}.d.acc"] for q in Q)
    o = g("r2", "ours", "fusion")
    for m, tag in (("tabpfn", "fm.four"), ("tabicl", "fm.four.icl")):  # 基础模型（输入经本文补全）作为第四路并入
        x = g("r2", f"ours+{m}", "fusion")
        for q in (0,) + Q:
            put(f"{tag}.m{q}", r(x[f"m{q}"], 3))
            put(f"{tag}.gain{q}", r(x[f"m{q}"] - o[f"m{q}"], 3))
        assert x.m0 - o.m0 > 0.01 and 0 <= x.m70 - o.m70 < 0.005  # 正文：增益随缺失加重而缩小，70% 缺失时所剩无几
        assert x.m0 - o.m0 > x.m30 - o.m30 > x.m50 - o.m50 > x.m70 - o.m70
    # 正文的论断
    for (t, m), tag in tags.items():
        nat, au, cm = g(t, m, "nat"), g(t, m, "aug"), g(t, m, "cmp")
        assert nat.d30 < nat.d50 < nat.d70 and nat.d70 > 50  # 自带缺失处理：随缺失率迅速恶化，70% 时退化过半
        assert cm.d70 < 20 and nat.d70 > 2.5 * cm.d70  # 接本文补全：70% 时退化不到两成，远低于自带处理
        assert all(nat[f"d{q}"] > au[f"d{q}"] > cm[f"d{q}"] for q in (50, 70)) and au.d70 > 25  # 加入缺失副本：50% 与 70% 两档有改善，但不及接本文补全，70% 时仍退化四分之一以上
        assert all(nat[f"d{q}_lo"] > au[f"d{q}_hi"] and au[f"d{q}_lo"] > cm[f"d{q}_hi"] for q in (50, 70))  # 这一排序在三次重复中逐次成立
        assert all(cm[f"d{q}"] < min(nat[f"d{q}"], au[f"d{q}"]) for q in Q)  # 接本文补全在三档都是三种处理中最稳的
        if t == "r2":
            assert au.d30 > nat.d30 + 5  # 正文：轻度缺失时加入缺失副本反而更差
            assert o.m70 > cm.m70 and all(o[f"d{q}"] < cm[f"d{q}"] for q in Q)  # 本文的退化在三档都最小，70% 缺失时的 R2 也最高
    assert 0 < g("acc", "tabicl", "nat").m0 - g("acc", "ours", "fusion").m0 < 0.04  # 正文：TabICLv2 的风格准确率“略高于”本文
    put("fm.spread", int(np.ceil(max(R.loc[k, f"d{q}_hi"] - R.loc[k, f"d{q}_lo"] for k in R.index if k[1] in ("tabpfn", "tabicl") for q in Q))))  # 三次重复之间各格退化率的最大差距（百分点，向上取整）
    tri = lambda tag, mode: " / ".join(V[f"{tag}.d{mode}{q}"] + r"\%" for q in Q)
    our = lambda tag: " / ".join(V[f"{tag}.d{q}"] + r"\%" for q in Q)
    rows = [
        (r"TabPFN，感官 $R^2$", V["fm.pfn.c00"], tri("fm.pfn", "nat"), tri("fm.pfn", "aug"), tri("fm.pfn", "cmp")),
        (r"TabICLv2，感官 $R^2$", V["fm.icl.c00"], tri("fm.icl", "nat"), tri("fm.icl", "aug"), tri("fm.icl", "cmp")),
        (r"本文三路融合，感官 $R^2$", V["fm.our.m0"], "--", "--", our("fm.our")),
        (r"TabICLv2，风格准确率", V["fm.sty.icl.c00"], tri("fm.sty.icl", "nat"), tri("fm.sty.icl", "aug"), tri("fm.sty.icl", "cmp")),
        (r"本文，风格准确率", V["fm.sty.our.m0"], "--", "--", our("fm.sty.our")),
    ]
    body = "\n".join(" & ".join(x) + r"\\" + (r"\midrule" if i == 2 else "") for i, x in enumerate(rows))
    tex = "\n".join(
        [
            r"\begin{table}[!htb]\centering\small\setlength{\tabcolsep}{4pt}",
            r"\caption{表格基础模型在缺失输入下的退化率}\label{tab:q2fm}",
            r"\begin{tabular}{@{}lcccc@{}}\toprule",
            r" & & \multicolumn{2}{c}{模型自带的缺失处理} & \\\cmidrule(lr){3-4}",
            r"模型与指标 & 完整输入 & 直接输入 & 上下文含缺失副本 & 接本文的补全\\\midrule",
            body,
            r"\bottomrule\end{tabular}",
            r"\par\vspace{2pt}{\footnotesize\setlength{\parindent}{0pt}\raggedright 注：每格三个数依次为缺失率 30\%、50\%、70\% 下的退化率，相对各自的完整输入计算。口径与表~\ref{tab:q2main} 相同：3 次重复 × 5 个外层折，每档缺失率 3 次抽样，",
            r"缺失掩码与主评估逐行相同；两种基础模型都取 " + V["fm.nest"] + r" 个集成成员。“上下文含缺失副本”指在训练上下文中加入一份按同样缺失率随机遮挡的训练库副本。",
            r"三次重复之间，基础模型各格退化率的差距不超过 " + V["fm.spread"] + r" 个百分点。\par}",
            r"\end{table}",
            "",
        ]
    )
    open("paper/tables/tab_q2_fm.tex", "w", encoding="utf-8").write(tex)


def checks(res1="q1", rob="q1_robust"):
    """模型检验图（图 fig:checks）用到的计数：主设计的系统性偏移在 7 个设计变体与 8 次去一刀切下的方向与显著性。"""
    from figs_checks import robust_matrix

    sy, G, S, rows, nv = robust_matrix(res1, rob)
    main = sy.gap_z.values
    n, nr = len(main), len(G)
    assert n == int(V["q1.nsys"]) and nv == int(V["rb.nvar"])
    put("ck.nrun", nr)
    put("ck.njk", nr - nv)
    put("ck.ncell", n * nr)
    put("ck.nflip", int((np.sign(G) != np.sign(main)).sum()))
    put("ck.nkeep", int(S.sum()))
    put("ck.keepp", r(100 * S.mean(), 1))
    assert V["ck.nflip"] == "0"  # 摘要、正文与图：方向无一改变
    assert S[:, :8].all() and {"ethanol..v.v.", "ethyl_acetate", "glycerol"} <= set(sy.index[:8])  # 正文：偏移最深的酯、甘油与乙醇在每次复算中都达标
    hol = np.abs(main[~S.all(0)])
    assert np.median(hol) < np.median(np.abs(main[S.all(0)]))  # 正文：空心格落在偏移幅度较小的化合物上
    assert int(S[:nv].all(0).sum()) == int(V["rb.ncore"]) and int(S[nv:].all(0).sum()) == int(V["rb.jk.all8"])
    assert int(S[:nv].sum(1).min()) == int(V["rb.ncommon.min"]) and int(S[:nv].sum(1).max()) == int(V["rb.ncommon.max"])


def _split_caption(cap):
    """表题只留一句短标题，其余说明移到表下的“注”。"""
    cut = len(cap)
    for ch in ("。", "："):
        k = cap.find(ch)
        if k != -1:
            cut = min(cut, k)
    title, rest = cap[:cut].strip(), cap[cut + 1:].strip()
    if len(title) > 30 and "（" in title:
        k = title.find("（")
        paren = title[k:]
        title = title[:k].strip()
        if paren.startswith("（") and paren.endswith("）"):
            paren = paren[1:-1] + "。"
        rest = (paren + rest).strip()
    return title, rest


def short_table_captions(d="paper/tables"):
    import glob

    for f in sorted(glob.glob(f"{d}/*.tex")):
        s = open(f, encoding="utf-8").read()
        if s.startswith("% 短表题"):
            continue
        i = s.find("\\caption{")
        if i < 0:
            continue
        i += len("\\caption{")
        depth, j = 1, i
        while depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        title, note = _split_caption(s[i:j - 1])
        if not note:
            continue
        s = s[:i] + title + s[j - 1:]
        k = s.rfind("\\end{table}")
        s = s[:k] + "\\par\\vspace{2pt}{\\footnotesize\\setlength{\\parindent}{0pt}\\raggedright 注：" + note + "\\par}\n" + s[k:]
        open(f, "w", encoding="utf-8").write("% 短表题：长说明移至表下注\n" + s)


def write(path="paper/numbers.tex"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("% 由 code/make_paper_assets.py 生成，请勿手改\n")
        for k in sorted(V):
            if not k.startswith("_"):  # 以下划线开头的键只供核对正文措辞用，不写入宏文件
                f.write("\\setv{%s}{%s}\n" % (k, V[k]))


def main():
    os.chdir(fc.ROOT)
    V.clear()
    q1()
    import make_paper_assets_q2 as m2, make_paper_assets_extra as mx

    m2.q2(put, r, num, pval)
    core, nvar = mx.q1_robust(put, r, num)
    mx.appendix(put, r, num, core, nvar)
    mx.repro(put, r)
    rework()
    bold()
    frame()
    checks()
    pretrained()
    foundation()
    short_table_captions()
    write()
    return len(V)


if __name__ == "__main__":
    print(main(), "keys")
