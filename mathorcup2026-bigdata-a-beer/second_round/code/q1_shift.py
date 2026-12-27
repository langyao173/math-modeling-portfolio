"""问题一·第一步：为每款低/无醇啤酒构造"全醇孪生"（带局部惩罚的合成对照），以留风格安慰剂做置换推断。
供体池与安慰剂单元只取洁净发酵的全醇风格：风格内乳酸中位数超过 sour_cut 的酸啤风格（自然/混合发酵）不进入供体池，
因为它们的酸与酯谱来自另一套微生物学，而不是来自"是否含醇"；含酸啤供体的设计保留为稳健性对照。"""

import numpy as np, pandas as pd, os, sys, json
from scipy.optimize import nnls
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc


def synth_weights(target, donors, lam, eps=1e-3, M=1e3):
    """min ||donors'w - target||^2 + lam*sum_j w_j*||target-donor_j||^2,  w>=0, sum w=1  (Abadie & L'Hour 2021 的惩罚合成对照；NNLS增广求解)"""
    d = ((donors - target) ** 2).sum(1)
    n = len(donors)
    A = np.vstack([donors.T, M * np.ones((1, n)), np.sqrt(eps) * np.eye(n)])
    b = np.concatenate([target, [M], -(lam * d / 2) / np.sqrt(eps)])
    w, _ = nnls(A, b, maxiter=20 * n)
    return w / w.sum()


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def run(out="q1", B=20000, seed=20261204, sour_cut=500.0, winsor=None, lam_fix=None, match="log", scale="log"):
    os.makedirs(out, exist_ok=True)
    D = fc.load_q1(scale)  # scale="log": 全部字段统一到 log10 尺度(fs_common.unified_log); "native": 保留附件1的混合尺度(稳健性对照)
    X, Y, chem, sens, style, abv, meta = D["X"], D["Y"], D["chem"], D["sens"], D["style"], D["abv"], D["meta"]
    grp = fc.groups(chem, meta)
    lna = style == "Low/No alcohol"
    full = ~lna
    rng = np.random.default_rng(seed)
    lact = pd.Series(10 ** X["lactic_acid.mg.L."].values).groupby(style).median()  # 附件1为log10浓度
    sour_styles = sorted(s for s in lact.index if lact[s] > sour_cut and s != "Low/No alcohol")
    sour = np.isin(style, sour_styles)
    clean = full & ~sour  # 供体池与安慰剂单元
    Xv = X[chem].values.astype(float)
    Xc = fc.CopulaImputer(fc.copula_corr(D["C2"], list(meta.matrix2_name))).fit(Xv).transform(Xv)  # 仅补原生缺失(0.13%)
    mu, sd = Xc[full].mean(0), Xc[full].std(0, ddof=1)
    Z = (Xc - mu) / sd  # 以全醇总体为标尺
    Yv = Y[sens].values.astype(float)
    Rw = D["raw_mean"].values.astype(float)
    Zm = np.clip(Z, -winsor, winsor) if winsor else Z  # 稳健性选项: 匹配时把对数尺度的极端值截尾(偏移仍按未截尾的 Z 计算)
    if match == "phys":  # 稳健性选项: 匹配特征改用浓度(物理量)尺度, 此时孪生的匹配特征等于供体酒按权重勾兑后的浓度(偏移仍在对数尺度上计算)
        Pc = 10**Xc
        Zm = (Pc - Pc[full].mean(0)) / Pc[full].std(0, ddof=1)
    gv = grp.values
    idx_full = np.where(full)[0]
    idx_lna = np.where(lna)[0]
    idx_clean = np.where(clean)[0]

    def blockw(blocks):  # 各特征块等权, 总权重归一到特征数
        w = np.zeros(len(chem))
        for b in blocks:
            m = np.isin(gv, b)
            w[m] = 1.0 / m.sum()
        return w * (w > 0).sum() / w.sum()

    schemes = {
        "A_全部原料特征不加权": fc.signature_mask(chem, meta, grp).astype(float),
        "B_酒花香料基质三块等权": blockw([["酒花香气物"], ["香料物"], ["麦芽基质", "苦味物质"]]),
        "C_仅基质与苦味": blockw([["麦芽基质", "苦味物质"]]),
        "D_基质与香料两块等权": blockw([["香料物"], ["麦芽基质", "苦味物质"]]),
    }

    def twins(wt, lam, pool=None):
        pool = idx_clean if pool is None else pool
        cols = wt > 0
        sw = np.sqrt(wt[cols])
        W = np.zeros((len(X), len(X)))
        for i in range(len(X)):
            don = pool[style[pool] != style[i]]  # 安慰剂与低醇一样, 不得使用同风格供体
            W[i, don] = synth_weights(Zm[i, cols] * sw, Zm[don][:, cols] * sw, lam)
        return W

    # 匹配方案与惩罚强度: 只看全醇安慰剂, 以"从未用于匹配的特征"(发酵产物等)的孪生重构误差最小为准; 不使用低醇样本的任何结果
    never = ~np.isin(gv, ["酒花香气物", "香料物", "麦芽基质", "苦味物质", "内标"])
    grid = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
    crit = {}
    res = {}
    for name, wt in schemes.items():
        best = None
        for lam_ in grid:
            W_ = twins(wt, lam_)
            G_ = Z - W_ @ Z
            c = float(np.sqrt((G_[clean][:, never] ** 2).mean()))
            crit[f"{name}|{lam_}"] = round(c, 4)
            if best is None or c < best[0]:
                best = (c, lam_, W_, G_)
        c, lam_, W_, G_ = best
        cols = wt > 0
        res[name] = dict(
            W=W_,
            G=G_,
            Gy=Yv - W_ @ Yv,
            Gr=Rw - W_ @ Rw,
            lam=lam_,
            crit=c,
            crit_sens=float(np.sqrt(((Yv - W_ @ Yv)[clean] ** 2).mean())),
            fit_lna=float(np.sqrt((G_[lna][:, cols] ** 2).mean())),
            fit_pl=float(np.sqrt((G_[clean][:, cols] ** 2).mean())),
        )
    # 主方案取 C: 只用不受脱醇/限制发酵影响的"处理前"指标(色度、蛋白、β-葡聚糖、氨、铁、苦味值)匹配;
    # 酒花与香料挥发物会被脱醇工艺带走, 属"处理后"协变量, 用它们匹配会把孪生拉向低酒花风格, 故 A 仅作稳健性对照
    main_name = "C_仅基质与苦味"
    main = res[main_name]
    lam = main["lam"]
    sig_main = schemes[main_name] > 0
    if lam_fix is not None:  # 稳健性选项: 不用安慰剂选出的惩罚强度, 改用指定值
        lam = lam_fix
        W_ = twins(schemes[main_name], lam)
        G_ = Z - W_ @ Z
        main = dict(
            main,
            W=W_,
            G=G_,
            Gy=Yv - W_ @ Yv,
            Gr=Rw - W_ @ Rw,
            lam=lam,
            fit_lna=float(np.sqrt((G_[lna][:, sig_main] ** 2).mean())),
            fit_pl=float(np.sqrt((G_[clean][:, sig_main] ** 2).mean())),
        )
    W, G, Gy, Gr = main["W"], main["G"], main["Gy"], main["Gr"]
    W_all = twins(schemes[main_name], lam, idx_full)
    G_all = Z - W_all @ Z
    Gy_all = Yv - W_all @ Yv  # 对照设计: 供体池含酸啤风格

    def placebo_test(Gm):
        T = Gm[lna].mean(0)
        P = Gm[clean]
        null = np.empty((B, Gm.shape[1]))
        for b in range(B):
            null[b] = P[rng.choice(len(P), int(lna.sum()), replace=False)].mean(0)
        p = (1 + (np.abs(null) >= np.abs(T)).sum(0)) / (1 + B)
        s = P.std(0, ddof=1)
        tl = T * np.sqrt(lna.sum()) / s  # 风格层面的学生化统计量
        ts = np.array([P[style[clean] == st].mean(0) * np.sqrt((style[clean] == st).sum()) / s for st in np.unique(style[clean])])
        rank = 1 + (np.abs(ts) >= np.abs(tl)).sum(0)
        return T, p, rank, P.std(0, ddof=1)

    T, p, rank, sP = placebo_test(G)
    Ty, py, ranky, sPy = placebo_test(Gy)

    def pooled(a, b, V):
        g = []
        pv = []
        for j in range(V.shape[1]):
            x, y = V[a, j], V[b, j]
            sp = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
            g.append((x.mean() - y.mean()) / sp if sp > 0 else np.nan)
            pv.append(stats.mannwhitneyu(x, y).pvalue)
        return np.array(g), bh(np.array(pv))

    bp = np.isin(style, ["Blond", "Pils/Lager"])
    g0, q0 = pooled(lna, bp, Xc)
    g3, q3 = pooled(lna, full, Xc)
    keep = grp.values != "内标"
    q = np.full(len(chem), np.nan)
    q[keep] = bh(p[keep])
    tab = pd.DataFrame(
        dict(
            group=grp.values,
            origin=meta.origin_paper.values,
            name=meta.chemical_name_short.values,
            gap_z=T,
            placebo_sd=sP,
            p_placebo=p,
            q_placebo=q,
            style_rank=rank,
            n_same_sign=(np.sign(G[lna]) == np.sign(T)).sum(0),
            gap_z_allraw=res["A_全部原料特征不加权"]["G"][lna].mean(0),
            gap_z_with_sour=G_all[lna].mean(0),
            g_blond_pils=g0,
            q_blond_pils=q0,
            g_all_full=g3,
            q_all_full=q3,
            matched_on=sig_main,
            gap_alcfree=G[lna & (abv <= 0.5)].mean(0),
            gap_lowalc=G[lna & (abv > 0.5)].mean(0),
        ),
        index=chem,
    )
    same = (
        (np.sign(tab.gap_z) == np.sign(tab.g_blond_pils))
        & (np.sign(tab.gap_z) == np.sign(tab.g_all_full))
        & (np.sign(tab.gap_z) == np.sign(tab.gap_z_allraw))
        & (np.sign(tab.gap_z) == np.sign(tab.gap_z_with_sour))
    )
    tab["systematic"] = (~tab.matched_on) & (tab.q_placebo < 0.05) & (tab.q_blond_pils < 0.05) & same & (tab.n_same_sign >= 7)
    # 定标化合物的浓度比较, 与偏移同在 log10 尺度上: 孪生的浓度 = 供体酒浓度的加权几何平均(对数尺度上加权平均后还原);
    # 倍数 = 8 款酒各自"该酒/孪生"之比的几何平均 = 10^(平均对数偏移); 另给两组的中位浓度。半定量字段与派生指标不给倍数。
    calib = D["scale"].isin(["log10", "raw_to_log10"] if scale == "log" else ["log10"]).values
    Tw = W @ Xc
    tab["ratio_phys"] = np.where(calib, 10 ** (Xc - Tw)[lna].mean(0), np.nan)
    tab["lna_median_phys"] = np.where(calib, np.median(10 ** np.clip(Xc[lna], None, 300), 0), np.nan)
    tab["twin_median_phys"] = np.where(calib, np.median(10 ** np.clip(Tw[lna], None, 300), 0), np.nan)
    tab["unit"] = meta.unit.values
    tab.round(5).to_csv(f"{out}/shift_table.csv")
    qy = bh(py)
    g0y, q0y = pooled(lna, bp, Yv)
    g3y, q3y = pooled(lna, full, Yv)
    st = pd.DataFrame(
        dict(
            gap_std=Ty,
            p_placebo=py,
            q_placebo=qy,
            style_rank=ranky,
            n_same_sign=(np.sign(Gy[lna]) == np.sign(Ty)).sum(0),
            gap_std_with_sour=Gy_all[lna].mean(0),
            g_blond_pils=g0y,
            q_blond_pils=q0y,
            g_all_full=g3y,
            q_all_full=q3y,
            gap_raw06=Gr[lna].mean(0),
            lna_raw06=Rw[lna].mean(0),
            twin_raw06=(W[lna] @ Rw).mean(0),
        ),
        index=sens,
    )
    st["robust"] = (
        (st.q_placebo < 0.05)
        & (st.q_blond_pils < 0.05)
        & (np.sign(st.gap_std) == np.sign(st.g_blond_pils))
        & (np.sign(st.gap_std) == np.sign(st.gap_std_with_sour))
        & (st.n_same_sign >= 6)
    )
    st.round(5).to_csv(f"{out}/sensory_gap.csv")
    # 消费者语言(附件7的TF-IDF描述词)相对孪生的差距: 独立于评审团的第二信源
    D7 = D["D7"]
    dcols = [c for c in D7.columns if c not in ("beer_id", "tasting_category_fine") and pd.to_numeric(D7[c], errors="coerce").notna().any()]
    V7 = D7[dcols].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(float)
    sd7 = V7[clean].std(0, ddof=1)
    sd7[sd7 == 0] = 1
    V7 = V7 / sd7
    Tc, pc, rankc, _ = placebo_test(V7 - W @ V7)
    g0c, q0c = pooled(lna, bp, V7)
    cg = pd.DataFrame(
        dict(
            gap_sd=Tc,
            p_placebo=pc,
            q_placebo=bh(pc),
            style_rank=rankc,
            n_same_sign=(np.sign((V7 - W @ V7)[lna]) == np.sign(Tc)).sum(0),
            g_blond_pils=g0c,
            q_blond_pils=q0c,
            lna_share_nonzero=(V7[lna] > 0).mean(0),
            clean_share_nonzero=(V7[clean] > 0).mean(0),
        ),
        index=dcols,
    ).sort_values("p_placebo")
    # 描述词稀疏且重尾, 均值差易被单款酒带动; 另以"是否被提及"的Fisher精确检验为准
    a1 = (V7[lna] > 0).sum(0)
    a0 = (V7[clean] > 0).sum(0)
    pf = np.array([stats.fisher_exact([[a1[j], lna.sum() - a1[j]], [a0[j], clean.sum() - a0[j]]])[1] for j in range(len(dcols))])
    fz = pd.DataFrame(dict(p_fisher=pf, q_fisher=bh(pf)), index=dcols)
    cg = cg.join(fz)
    cg["robust"] = (cg.q_fisher < 0.05) & (cg.q_placebo < 0.05)
    cg.round(5).to_csv(f"{out}/consumer_gap.csv")
    ws = pd.DataFrame({b: pd.Series(W[i, full], index=style[full]).groupby(level=0).sum() for i, b in zip(idx_lna, X.beer.values[lna])}).T.fillna(0)
    ws["n_eff_donors"] = [1 / (W[i] ** 2).sum() for i in idx_lna]
    ws["abv"] = abv[lna]
    ws.round(4).to_csv(f"{out}/twin_weights_by_style.csv")
    json.dump(crit, open(f"{out}/scheme_grid.json", "w"), ensure_ascii=False, indent=1)
    np.savez_compressed(f"{out}/twins.npz", W=W, G=G, Gy=Gy, Gr=Gr, Z=Z, mu=mu, sd=sd, Xc=Xc, clean=clean)
    gs = (
        tab[tab.group != "内标"]
        .groupby("group")
        .agg(
            n=("gap_z", "size"),
            n_down=("systematic", lambda s: int((s & (tab.loc[s.index, "gap_z"] < 0)).sum())),
            n_up=("systematic", lambda s: int((s & (tab.loc[s.index, "gap_z"] > 0)).sum())),
            median_gap_z=("gap_z", "median"),
        )
        .sort_values("median_gap_z")
    )
    gs.round(3).to_csv(f"{out}/group_summary.csv")
    info = dict(
        sour_styles=sour_styles,
        sour_cut_mgL=sour_cut,
        n_clean_donors=int(clean.sum()),
        n_placebo_styles=int(len(np.unique(style[clean]))),
        n_sensory_robust=int(st.robust.sum()),
        scheme_chosen=main_name,
        scheme_summary={
            k: dict(
                lam=v["lam"],
                placebo_rmse_chem=round(v["crit"], 4),
                placebo_rmse_sens=round(v["crit_sens"], 4),
                fit_lna=round(v["fit_lna"], 3),
                fit_placebo=round(v["fit_pl"], 3),
            )
            for k, v in res.items()
        },
        lambda_chosen=lam,
        fit_rmse_lna=main["fit_lna"],
        fit_rmse_placebo=main["fit_pl"],
        n_systematic=int(tab.systematic.sum()),
        n_sys_down=int((tab.systematic & (tab.gap_z < 0)).sum()),
        n_sys_up=int((tab.systematic & (tab.gap_z > 0)).sum()),
        n_q05_placebo_unmatched=int(((tab.q_placebo < 0.05) & ~tab.matched_on).sum()),
        n_unmatched=int((~tab.matched_on & keep).sum()),
        B=B,
    )
    # 匹配质量的两种读法: 孪生的匹配特征按对数尺度取值(供体酒的加权几何平均, 即匹配所在的尺度), 或按供体酒勾兑后的物理量取值(加权算术平均);
    # 后者恒不低于前者(Jensen 不等式), 供体酒在该特征上越分散差得越多。记录"该酒/孪生"之比的几何平均, 低/无醇与安慰剂分别给出。
    Pm = 10**Xc
    mc = {}
    for j in np.where(sig_main)[0]:
        geo = Xc[:, j] - W @ Xc[:, j]
        ari = np.log10(Pm[:, j] / (W @ Pm[:, j]))
        mc[chem[j]] = dict(
            lna_geo=float(10 ** geo[lna].mean()),
            lna_geo_min=float(10 ** geo[lna].min()),
            lna_geo_max=float(10 ** geo[lna].max()),
            lna_arith=float(10 ** ari[lna].mean()),
            lna_arith_min=float(10 ** ari[lna].min()),
            lna_arith_max=float(10 ** ari[lna].max()),
            placebo_geo=float(10 ** geo[clean].mean()),
            placebo_arith=float(10 ** ari[clean].mean()),
        )
    info.update(match=match, scale=scale, match_check=mc, data_audit=D["audit"])
    json.dump(info, open(f"{out}/shift_info.json", "w"), ensure_ascii=False, indent=1)
    return tab, st, ws, gs, info, cg


if __name__ == "__main__":
    tab, st, ws, gs, info, cg = run()
    print(json.dumps(info, ensure_ascii=False))
