"""问题一·第三步：把低/无醇啤酒相对全醇孪生的感官差距分解到化合物功能组。
主模型：只用全醇啤酒训练的多输出岭回归（从未见过低/无醇样本），在"全醇定价"下做Oaxaca-Blinder禀赋分解。
三个块：E=乙醇与热量；F=其余发酵副产物（酯、高级醇、甘油、硫化物、羰基、酸、CO2、残糖）；R=原料与工艺特征。
识别区间：块的进入次序（先进入拿走全部共线部分，后进入只拿独有部分）给出份额上下界；
尺度敏感性：乙醇块取对数（附件1原尺度）或物理浓度（% v/v）；未解释部分：留一风格预测残差的安慰剂检验；
非线性对照：极端随机树的组Shapley（树模型不能外推，仅作对照）；逐酒工艺指纹：不挥发发酵标志物相对孪生的比值。"""

import numpy as np, pandas as pd, os, sys, json
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc

KEY = ["alcohol", "aftertaste", "body", "bitternes", "overall", "A_hops_all", "F_hops_all", "A_esters_all", "co2", "acidity", "sweetness", "orange"]
ALPH = np.logspace(-1, 4, 16)
EGRP = "乙醇与热量"
FERM = ["甘油", "乙酸酯", "乙酯及其他酯", "高级醇", "硫化物", "羰基与老化物", "酸与pH", "CO2", "糖与浸出物"]
VARIANTS = ["joint_log", "joint_phys", "Efirst_phys", "Elast_log", "Elast_phys", "Flast_log", "Flast_phys"]


def ridge(Z, Y, alpha=None):
    """alpha=None：正则强度逐属性按留一误差选取；给定 alpha（逐属性）时直接采用。
    自助重抽样必须沿用全样本选定的强度：重抽样样本里有重复行，留一误差被重复行“泄题”，会系统性地选出过小的正则强度。"""
    if alpha is None:
        return RidgeCV(alphas=ALPH, alpha_per_target=True).fit(Z, Y)
    return Ridge(alpha=np.asarray(alpha)).fit(Z, Y)


def alpha_of(m):
    return np.asarray(m.alpha_ if hasattr(m, "alpha_") else m.alpha, float)


def coef_seq(Z, Y, first, second, alpha=None):
    a1, a2 = (None, None) if alpha is None else alpha
    m1 = ridge(Z[:, first], Y, a1)
    m2 = ridge(Z[:, second], Y - m1.predict(Z[:, first]), a2)
    B = np.zeros((Y.shape[1], Z.shape[1]))
    B[:, first] = m1.coef_
    B[:, second] = m2.coef_
    return B, (alpha_of(m1), alpha_of(m2))


def contrib(B, dz, gidx):
    return np.stack([B[:, g] @ dz[g] for g in gidx])  # (组, 属性)


def shapley_groups(predict, x, xt, gidx, M, rng):
    G = len(gidx)
    rows = np.repeat(x[None, :], M * (G + 1), 0)
    order = np.empty((M, G), int)
    for m in range(M):
        perm = rng.permutation(G)
        order[m] = perm
        for s, g in enumerate(perm):
            rows[m * (G + 1) + s + 1 : (m + 1) * (G + 1), gidx[g]] = xt[gidx[g]]
    P = predict(rows).reshape(M, G + 1, -1)
    phi = np.zeros((G, P.shape[2]))
    for m in range(M):
        phi[order[m]] += np.diff(P[m], axis=0)
    return phi / M


def run(out="q1", B=500, Bperm=20000, M=128, seed=20261204):
    D = fc.load_q1()  # 化合物矩阵为统一 log10 尺度（fs_common.unified_log）
    chem, sens, style, meta = D["chem"], D["sens"], D["style"], D["meta"]
    grp = fc.groups(chem, meta)
    X1 = D["X"][chem].values.astype(float)
    T = np.load(f"{out}/twins.npz")
    Z, W, Xc = T["Z"], T["W"], T["Xc"]  # Xc: 统一 log10 尺度、未检测项已补全的化合物矩阵
    Y = D["Y"][sens].values.astype(float)
    Rw = D["raw_mean"].values.astype(float)
    lna = style == "Low/No alcohol"
    full = ~lna
    il = np.where(lna)[0]
    fi = np.where(full)[0]
    pi = np.where(T["clean"])[0]
    rng = np.random.default_rng(seed)  # pi: 安慰剂单元
    names = [g for g in pd.unique(grp.values) if g != "内标"]
    gidx = [np.where(grp.values == g)[0] for g in names]
    ie = names.index(EGRP)
    fm = [names.index(g) for g in FERM]
    E = gidx[ie]
    F = np.concatenate([gidx[i] for i in fm])
    allc = np.concatenate(gidx)
    notE = np.setdiff1d(allc, E)
    notF = np.setdiff1d(allc, F)
    Zp = Z.copy()  # 乙醇块改用物理浓度
    for j in E:
        v = 10 ** Xc[:, j]
        Zp[:, j] = (v - v[full].mean()) / v[full].std()
    ZS = {"log": Z, "phys": Zp}
    bp = np.isin(style, ["Blond", "Pils/Lager"])
    Wbp = np.zeros_like(W)
    Wbp[:, bp] = 1.0 / bp.sum()
    REF = {"twin": W, "blondpils": Wbp}  # 两个参照系: 合成孪生(主) 与 Blond+Pils/Lager 均值(题面点名)
    V = {v: i for i, v in enumerate(VARIANTS)}
    blk = lambda a, ids: a[..., ids, :].sum(-2)
    ci = lambda a: (np.percentile(a, 2.5, 0), np.percentile(a, 97.5, 0))
    # (1) 外推检验与"未解释部分"的安慰剂检验(孪生参照): 留一风格岭回归, 两种乙醇尺度
    chk = {}
    unex = {}
    pun = {}
    per_beer = pd.DataFrame({"beer": D["X"].beer.values[il], "abv": D["abv"][il]})
    Yt = W @ Y
    obs_tw = (Yt - Y)[lna].mean(0)
    for sc, z in ZS.items():
        P = np.zeros_like(Y)
        Pt = np.zeros_like(Y)
        zt = W @ z
        for s in pd.unique(style):
            te = style == s
            tr = full & ~te
            m = ridge(z[tr], Y[tr])
            P[te] = m.predict(z[te])
            Pt[te] = m.predict(zt[te])
        u = (Yt - Y) - (Pt - P)
        unex[sc] = u[lna].mean(0)
        sub = np.array([rng.choice(pi, lna.sum(), replace=False) for _ in range(Bperm)])
        pun[sc] = (1 + (np.abs(u[sub].mean(1)) >= np.abs(unex[sc])).sum(0)) / (Bperm + 1)
        g = (Pt - P)[lna].mean(0)
        chk[sc] = dict(
            rmse_lna=float(np.sqrt(((P[lna] - Y[lna]) ** 2).mean())),
            rmse_full_leave_style_out=float(np.sqrt(((P[full] - Y[full]) ** 2).mean())),
            corr_pred_obs_gain=float(np.corrcoef(g, obs_tw)[0, 1]),
            slope=float(np.polyfit(obs_tw, g, 1)[0]),
            ethanol_gap_z=float(((W @ z) - z)[lna].mean(0)[chem.index("ethanol..v.v.")]),
        )
        for k in ["alcohol", "body", "aftertaste", "overall"]:
            j = sens.index(k)
            per_beer[f"{k}_obs"] = Y[il, j]
            per_beer[f"{k}_twin"] = Yt[il, j]
            per_beer[f"{k}_pred_{sc}"] = P[il, j]
    m_et = ExtraTreesRegressor(300, min_samples_leaf=2, max_features=0.5, n_jobs=2, random_state=0).fit(Z[full], Y[full])
    ge = (m_et.predict((W @ Z)[lna]) - m_et.predict(Z[lna])).mean(0)
    chk["et"] = dict(corr_pred_obs_gain=float(np.corrcoef(ge, obs_tw)[0, 1]), slope=float(np.polyfit(obs_tw, ge, 1)[0]))

    # (2) 系数的点估计与自助重抽样(对全醇训练样本重抽样; 参照系固定), 两个参照系共用同一批系数
    def coefs(idx, alphas=None):
        """各口径的系数；alphas=None 时逐属性选正则强度并一并返回，否则沿用给定的强度"""
        r, al = [], []
        for k, v in enumerate(VARIANTS):
            kind, sc = v.split("_")
            z = ZS[sc][idx]
            y = Y[idx]
            a = None if alphas is None else alphas[k]
            if kind == "joint":
                m = ridge(z, y, a)
                c, a_ = m.coef_, alpha_of(m)
            elif kind == "Efirst":
                c, a_ = coef_seq(z, y, E, notE, a)
            elif kind == "Elast":
                c, a_ = coef_seq(z, y, notE, E, a)
            else:
                c, a_ = coef_seq(z, y, notF, F, a)
            r.append(c)
            al.append(a_)
        return r, al

    C0, AL = coefs(fi)
    CB = [coefs(rng.choice(fi, len(fi), replace=True), AL)[0] for _ in range(B)]  # 重抽样沿用全样本选定的正则强度
    np.savez_compressed(
        f"{out}/ridge_coefs.npz",
        est=np.array(C0),
        boot=np.array(CB).astype(np.float32),
        variants=np.array(VARIANTS),
        sens=np.array(sens),
        chem=np.array(chem),
    )
    outS = {}
    for ref, Wr in REF.items():
        DZ = {k: ((Wr @ z) - z)[lna].mean(0) for k, z in ZS.items()}
        obs = ((Wr @ Y) - Y)[lna].mean(0)
        obs_raw = np.c_[Rw[lna].mean(0), (Wr @ Rw)[lna].mean(0)]
        cc = lambda Cs: np.stack([contrib(Cs[V[v]], DZ[v.split("_")[1]], gidx) for v in VARIANTS])
        est = cc(C0)
        boot = np.array([cc(c) for c in CB])
        lo, hi = ci(boot)
        S = pd.DataFrame({"attribute": sens, "observed_gap": obs, "lna_raw": obs_raw[:, 0], "ref_raw": obs_raw[:, 1]})
        for sc in ["log", "phys"]:
            j = V[f"joint_{sc}"]
            tot = est[j].sum(0)
            S[f"explained_{sc}"] = tot
            S[f"explained_{sc}_lo"], S[f"explained_{sc}_hi"] = ci(boot[:, j].sum(1))
            S[f"E_{sc}"] = est[j, ie]
            S[f"E_{sc}_lo"], S[f"E_{sc}_hi"] = ci(boot[:, j, ie])
            S[f"F_{sc}"] = blk(est[j], fm)
            S[f"F_{sc}_lo"], S[f"F_{sc}_hi"] = ci(blk(boot[:, j], fm))
            S[f"R_{sc}"] = tot - S[f"E_{sc}"] - S[f"F_{sc}"]
            S[f"E_last_{sc}"] = est[V[f"Elast_{sc}"], ie]
            S[f"F_last_{sc}"] = blk(est[V[f"Flast_{sc}"]], fm)
            S[f"F_last_{sc}_lo"], S[f"F_last_{sc}_hi"] = ci(blk(boot[:, V[f"Flast_{sc}"]], fm))
            if ref == "twin":
                S[f"unexplained_{sc}"] = unex[sc]
                S[f"p_unexplained_{sc}"] = pun[sc]
        S["E_first_phys"] = est[V["Efirst_phys"], ie]
        S["E_first_phys_lo"], S["E_first_phys_hi"] = ci(boot[:, V["Efirst_phys"], ie])
        S["F_after_E_first_phys"] = blk(est[V["Efirst_phys"]], fm)
        ec = ["E_last_log", "E_last_phys", "E_log", "E_phys", "E_first_phys"]
        S["E_min"] = S[ec].min(1)
        S["E_max"] = S[ec].max(1)
        j = V["joint_log"]
        S["top_non_ethanol"] = [
            "; ".join(f"{names[i]} {est[j, i, t]:+.2f}" for i in np.argsort(-np.abs(est[j, :, t])) if i != ie and abs(est[j, i, t]) >= 0.03)[:120]
            for t in range(len(sens))
        ]
        S.round(4).to_csv(f"{out}/decomp_summary_{ref}.csv", index=False)
        outS[ref] = S
        pd.DataFrame(
            [(g, a) + tuple(est[:, i, t]) + (lo[0, i, t], hi[0, i, t]) for i, g in enumerate(names) for t, a in enumerate(sens)],
            columns=["group", "attribute"] + VARIANTS + ["joint_log_lo", "joint_log_hi"],
        ).round(4).to_csv(f"{out}/decomp_groups_{ref}.csv", index=False)
    phi_et = np.stack([shapley_groups(m_et.predict, Z[i], (W @ Z)[i], gidx, M, rng) for i in il]).mean(0)
    pd.DataFrame(
        [(g, a, phi_et[i, j]) for i, g in enumerate(names) for j, a in enumerate(sens)], columns=["group", "attribute", "contribution"]
    ).round(4).to_csv(f"{out}/decomp_et.csv", index=False)
    # (3) 逐酒工艺指纹(与孪生构造同在 log10 尺度): 该酒的浓度 / 孪生的浓度, 孪生的浓度为供体酒浓度的加权几何平均; 该酒未检测的项记为缺失
    fp = pd.DataFrame({"beer": D["X"].beer.values[il], "abv": D["abv"][il]})
    for col, lab in [
        ("ethanol..v.v.", "ethanol"),
        ("glycerol", "glycerol"),
        ("lactic_acid.mg.L.", "lactate"),
        ("GFS", "sugars_GFS"),
        ("unfermentables", "unfermentables"),
        ("ethyl_acetate", "ethyl_acetate"),
        ("isoamyl_alcohol", "isoamyl_alcohol"),
        ("isopentyl_acetate", "isoamyl_acetate"),
        ("acetaldehyde", "acetaldehyde"),
        ("DMS", "DMS"),
        ("bitterness", "bitterness"),
        ("CO2.PSI.", "CO2"),
    ]:
        j = chem.index(col)
        fp[lab + "_ratio"] = np.where(np.isnan(X1[il, j]), np.nan, 10 ** (Xc[il, j] - (W @ Xc[:, j])[il]))
    j = chem.index("pH")
    fp["pH_diff"] = 10 ** Xc[il, j] - 10 ** (W @ Xc[:, j])[il]
    for k in ["overall", "body", "aftertaste", "alcohol", "sweetness"]:
        fp[k + "_gap"] = (Y - Yt)[il, sens.index(k)]
    fp.round(3).to_csv(f"{out}/process_fingerprint.csv", index=False)
    per_beer.round(3).to_csv(f"{out}/extrapolation_per_beer.csv", index=False)
    chk["n_boot"] = B
    json.dump(chk, open(f"{out}/extrapolation_check.json", "w"), ensure_ascii=False, indent=1)
    return chk, outS, fp, per_beer


if __name__ == "__main__":
    chk, S, fp, pb = run()
    print(json.dumps(chk, ensure_ascii=False))
    print(S["twin"][S["twin"].attribute.isin(KEY)].round(2).T.to_string())
    print(fp.round(2).to_string(index=False))
