# -*- coding: utf-8 -*-
"""问题二：选型评价指标体系、AHP-CRITIC 分层组合赋权、TOPSIS 排序与权重扰动灵敏度。"""
import numpy as np
import pandas as pd
from scipy.stats import chi2, kendalltau, spearmanr

from common import RES, SEED, save_json
from model_base import P, S, F, H, admit_matrix

A = admit_matrix()
D = S["任务量"].values
feas = (F.values >= 0)

# ---------- 1. 指标矩阵（17 项，5 个准则） ----------
X = pd.DataFrame(index=P.index)
X["自由度"] = P["自由度"]; X["负载"] = P["负载"]; X["速度"] = P["速度"]; X["续航"] = P["续航"]
X["定位精度"] = P["精度"]; X["智能泛化"] = P["泛化"]; X["日均产能"] = P["产能"]
X["单价"] = P["单价"]; X["年运维"] = P["年运维"]; X["质保"] = P["质保"]
X["可行站点占比"] = feas.mean(0)
X["需求加权适配分"] = (np.where(feas, F.values, 0) * D[:, None]).sum(0) / np.maximum((feas * D[:, None]).sum(0), 1e-9)
X["准入任务份额"] = (A.values * D[:, None]).sum(0) / D.sum()
X["防护等级"] = P["IP"].map({54: 1, 55: 2, 65: 3, 66: 4, 67: 5})      # IP 档位（附件3b 的五档下限）
X["防爆认证"] = P["Ex"]
# 合规可达危险等级：按附件3b 逐级核验 IP、防爆、TRL 三项，取能够全部满足的最高等级
reach = []
for r in P.index:
    lv = 0
    for hz in H.index:
        ok = (P.at[r, "IP"] >= H.at[hz, "IP下限"]) and (H.at[hz, "需防爆"] == 0 or P.at[r, "Ex"] == 1) \
             and (P.at[r, "TRL"] >= H.at[hz, "最低TRL"])
        if ok:
            lv = int(hz[1:])
    reach.append(lv)
X["合规可达等级"] = reach
X["TRL"] = P["TRL"]
CRIT = {"性能": ["自由度", "负载", "速度", "续航", "定位精度", "智能泛化", "日均产能"],
        "经济": ["单价", "年运维", "质保"],
        "适配性": ["可行站点占比", "需求加权适配分", "准入任务份额"],
        "安全合规": ["防护等级", "防爆认证", "合规可达等级"],
        "成熟度": ["TRL"]}
COST = {"定位精度", "单价", "年运维"}
cols = list(X.columns)
crit_of = {c: k for k, v in CRIT.items() for c in v}
X.round(4).to_csv(f"{RES}/q2_indicator_matrix.csv", encoding="utf-8-sig")

# 极差标准化（成本型取反向）
R = X.copy().astype(float)
for c in cols:
    lo, hi = X[c].min(), X[c].max()
    R[c] = (hi - X[c]) / (hi - lo) if c in COST else (X[c] - lo) / (hi - lo)

# ---------- 2. 指标层：CRITIC 客观信息量，在准则内归一化 ----------
def critic(M):
    """CRITIC 信息量：对比强度（标准差）x 冲突性（1-相关系数之和）。M 为已标准化的指标矩阵。"""
    sd = M.std(axis=0, ddof=1)
    info = sd * (1 - np.corrcoef(M, rowvar=False)).sum(1)
    return info / info.sum()


names = list(CRIT)
info_all = pd.Series(critic(R.values), index=cols)       # 17 项指标的全局信息量占比
inner = {}                                               # 准则内权重
Sc = pd.DataFrame(index=P.index)                         # 准则得分（0~1）
for cname in names:
    wi = info_all[CRIT[cname]].values
    wi = wi / wi.sum()
    inner[cname] = wi
    Sc[cname] = R[CRIT[cname]].values @ wi

# ---------- 3. 准则层：AHP 主观权重 + CRITIC 客观权重，按最小相对信息熵合成 ----------
# 判断矩阵次序：性能、经济、适配性、安全合规、成熟度
J = np.array([[1, 2, 1 / 2, 1, 3],
              [1 / 2, 1, 1 / 3, 1 / 2, 2],
              [2, 3, 1, 2, 4],
              [1, 2, 1 / 2, 1, 3],
              [1 / 3, 1 / 2, 1 / 4, 1 / 3, 1]], float)
ev, evec = np.linalg.eig(J)
k = np.argmax(ev.real)
w_ahp = np.abs(evec[:, k].real); w_ahp /= w_ahp.sum()
lam = ev[k].real
CI = (lam - 5) / 4; CR = CI / 1.12
w_cobj = critic(Sc.values)
w_crit = np.sqrt(w_ahp * w_cobj); w_crit /= w_crit.sum()

# ---------- 4. 全局指标权重 ----------
w = np.concatenate([w_crit[i] * inner[c] for i, c in enumerate(names)])
w_sub = np.concatenate([w_ahp[i] * inner[c] for i, c in enumerate(names)])
w_obj = np.concatenate([w_cobj[i] * inner[c] for i, c in enumerate(names)])
wt = pd.DataFrame({"准则": [crit_of[c] for c in cols], "准则内权重": np.concatenate([inner[c] for c in names]),
                   "仅AHP": w_sub, "仅CRITIC": w_obj, "组合权重": w}, index=cols)
wt.round(6).to_csv(f"{RES}/q2_weights.csv", encoding="utf-8-sig")
crit_w = pd.DataFrame({"AHP": w_ahp, "CRITIC": w_cobj, "组合": w_crit}, index=names)
crit_w.round(6).to_csv(f"{RES}/q2_weights_criteria.csv", encoding="utf-8-sig")


# ---------- 5. 综合评价 ----------
def topsis(Rm, wv):
    V = Rm * wv
    dp = np.sqrt(((V - V.max(0)) ** 2).sum(1))
    dn = np.sqrt(((V - V.min(0)) ** 2).sum(1))
    return dn / (dp + dn)


def vikor(Rm, wv, v=0.5):
    gap = wv * (1 - Rm)                      # 已标准化到 [0,1]，理想值为 1
    Sg, Rg = gap.sum(1), gap.max(1)
    Q = v * (Sg - Sg.min()) / (Sg.max() - Sg.min()) + (1 - v) * (Rg - Rg.min()) / (Rg.max() - Rg.min())
    return -Q                                # 取负使其越大越优


def rank_of(score):
    return pd.Series(score).rank(ascending=False, method="min").astype(int).values


Rv = R.values
score = topsis(Rv, w)
rk = rank_of(score)
res = pd.DataFrame({"型号": P["型号"], "机型": P["机型"], "厂商": P["厂商"], "单价": P["单价"],
                    "综合得分": score, "排名": rk}, index=P.index)
for cname in names:
    idx = [cols.index(c) for c in CRIT[cname]]
    res[cname] = (Rv[:, idx] * w[idx]).sum(1) / w[idx].sum()      # 准则内加权得分（0~1）
res["加权和得分"] = Rv @ w
res["加权和排名"] = rank_of(res["加权和得分"].values)
res["VIKOR排名"] = rank_of(vikor(Rv, w))
res["仅CRITIC排名"] = rank_of(topsis(Rv, w_obj))
res["仅AHP排名"] = rank_of(topsis(Rv, w_sub))
res["准入站点数"] = A.values.sum(0)
res = res.sort_values("排名")
top15 = list(res.index[:15])

# ---------- 6. 权重扰动灵敏度 ----------
# (a) 单准则扰动：某一准则的权重整体乘 (1+d)，其余等比例回缩
crit_idx = {c: [cols.index(x) for x in CRIT[c]] for c in names}
oat = []
for cname in names:
    for d in [-0.5, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.5]:
        w2 = w.copy(); w2[crit_idx[cname]] *= (1 + d); w2 /= w2.sum()
        s2 = topsis(Rv, w2); r2 = rank_of(s2)
        new_top = set(P.index[np.argsort(-s2)[:15]])
        oat.append({"准则": cname, "扰动": d, "前15重合数": len(new_top & set(top15)),
                    "Spearman": spearmanr(score, s2)[0], "Kendall": kendalltau(score, s2)[0],
                    "最大名次变动": int(np.abs(r2 - rk).max()),
                    "前15内最大名次变动": int(np.abs(r2 - rk)[np.isin(P.index, top15)].max()),
                    "换入": ",".join(sorted(new_top - set(top15))), "换出": ",".join(sorted(set(top15) - new_top))})
oat = pd.DataFrame(oat)
oat.round(4).to_csv(f"{RES}/q2_sens_oat.csv", index=False, encoding="utf-8-sig")

# (b) 全局随机扰动：17 项权重各自乘以对数正态因子（标准差 sigma），归一化后重排
rng = np.random.default_rng(SEED)
N = 20000
mc = {}
rank_cnt = {}
for sigma in [0.1, 0.2, 0.3, 0.5]:
    Wr = w * np.exp(rng.normal(0, sigma, (N, len(w))))
    Wr /= Wr.sum(1, keepdims=True)
    ranks = np.empty((N, len(P)), dtype=int)
    for n in range(N):
        ranks[n] = rank_of(topsis(Rv, Wr[n]))
    mc[sigma] = pd.Series((ranks <= 15).mean(0), index=P.index)
    if sigma == 0.2:
        cnt = np.zeros((len(P), len(P)))
        for j in range(len(P)):
            cnt[j] = np.bincount(ranks[:, j] - 1, minlength=len(P)) / N
        rank_cnt = pd.DataFrame(cnt, index=P.index, columns=range(1, len(P) + 1))
        tau = [kendalltau(score, -ranks[n])[0] for n in range(0, N, 20)]
# (c) 无先验：权重在单纯形上均匀分布（SMAA 口径）
Wu = rng.dirichlet(np.ones(len(w)), N)
ranks_u = np.array([rank_of(topsis(Rv, Wu[n])) for n in range(N)])
mc["uniform"] = pd.Series((ranks_u <= 15).mean(0), index=P.index)
mcdf = pd.DataFrame(mc); mcdf.columns = [f"P前15_{c}" for c in mcdf.columns]
res = res.join(mcdf)
res.round(4).to_csv(f"{RES}/q2_ranking.csv", encoding="utf-8-sig")
rank_cnt.loc[res.index].round(4).to_csv(f"{RES}/q2_rank_distribution.csv", encoding="utf-8-sig")

# ---------- 7. 逆序检验：逐一剔除一款产品，标准化、CRITIC 权重、组合权重与 TOPSIS 全部重算 ----------
def full_score(Xs):
    """对给定的产品子集重做整套评价流程，返回综合得分。"""
    Rs = Xs.copy().astype(float)
    for c in cols:
        lo_, hi_ = Xs[c].min(), Xs[c].max()
        span = hi_ - lo_ if hi_ > lo_ else 1.0
        Rs[c] = (hi_ - Xs[c]) / span if c in COST else (Xs[c] - lo_) / span
    info = pd.Series(critic(Rs.values), index=cols)
    inner_s, Sc_s = {}, pd.DataFrame(index=Xs.index)
    for cname in names:
        wi = info[CRIT[cname]].values; wi = wi / wi.sum()
        inner_s[cname] = wi; Sc_s[cname] = Rs[CRIT[cname]].values @ wi
    wc = np.sqrt(w_ahp * critic(Sc_s.values)); wc /= wc.sum()
    wv = np.concatenate([wc[i] * inner_s[c] for i, c in enumerate(names)])
    return pd.Series(topsis(Rs.values, wv), index=Xs.index)


assert np.allclose(full_score(X).values, score)
order0 = list(res.index)                                   # 全体 48 款的原始名次顺序
rev = []
for r in P.index:
    s2 = full_score(X.drop(index=r))
    new_order = list(s2.sort_values(ascending=False).index)
    keep = [p for p in order0 if p != r]                   # 原顺序中去掉被剔除者
    top_old = keep[:15]; top_new = new_order[:15]
    pos = {p: i for i, p in enumerate(new_order)}
    inv = sum(1 for i in range(15) for j in range(i + 1, 15) if pos[top_old[i]] > pos[top_old[j]])   # 原前 15 名内部的逆序对
    rev.append({"剔除产品": r, "原名次": order0.index(r) + 1, "前15集合重合数": len(set(top_old) & set(top_new)),
                "前15内部逆序对数": inv, "全体Kendall": kendalltau([keep.index(p) for p in keep], [pos[p] for p in keep])[0],
                "最大名次变动": int(max(abs(keep.index(p) - pos[p]) for p in keep))})
rev = pd.DataFrame(rev)
rev.round(4).to_csv(f"{RES}/q2_rank_reversal.csv", index=False, encoding="utf-8-sig")

# ---------- 8. 三种综合方法名次的 Kendall 协和系数 ----------
Rk = res[["排名", "加权和排名", "VIKOR排名"]].rank(axis=0).values            # n 款产品 x m 种方法
n_, m_ = Rk.shape
Ssum = ((Rk.sum(1) - m_ * (n_ + 1) / 2) ** 2).sum()
W_kendall = 12 * Ssum / (m_ ** 2 * (n_ ** 3 - n_))
chi_stat = m_ * (n_ - 1) * W_kendall
p_kendall = float(chi2.sf(chi_stat, n_ - 1))

save_json({
    "AHP判断矩阵": J.tolist(), "AHP权重": dict(zip(names, np.round(w_ahp, 4))), "lambda_max": round(lam, 4),
    "CI": round(CI, 4), "CR": round(CR, 4),
    "准则层权重": crit_w.round(4).to_dict(),
    "前15": top15,
    "前15机型构成": P.loc[top15, "机型"].value_counts().to_dict(),
    "前15含准入产品数": int(sum(A.loc[:, top15].values.any(0))), "准入产品总数": int(A.values.any(0).sum()),
    "未入前15的准入产品": [r for r in A.columns[A.values.any(0)] if r not in top15],
    "方法一致性": {"TOPSIS-加权和 Spearman": round(float(spearmanr(res["排名"], res["加权和排名"])[0]), 4),
              "TOPSIS-VIKOR Spearman": round(float(spearmanr(res["排名"], res["VIKOR排名"])[0]), 4),
              "前15重合_加权和": int(len(set(top15) & set(res.sort_values("加权和排名").index[:15]))),
              "前15重合_VIKOR": int(len(set(top15) & set(res.sort_values("VIKOR排名").index[:15]))),
              "前15重合_仅CRITIC": int(len(set(top15) & set(res.sort_values("仅CRITIC排名").index[:15]))),
              "前15重合_仅AHP": int(len(set(top15) & set(res.sort_values("仅AHP排名").index[:15])))},
    "随机扰动_sigma0.2_Kendall均值": round(float(np.mean(tau)), 4),
    "随机扰动_前15入围概率>=0.95的产品数": {str(k): int((v >= 0.95).sum()) for k, v in mc.items()},
    "单准则扰动_前15重合数最小值": int(oat["前15重合数"].min()),
    "单准则扰动_±20%内前15重合数最小值": int(oat[oat["扰动"].abs() <= 0.2]["前15重合数"].min()),
    "逆序检验": {"剔除次数": int(len(rev)), "前15集合不变的次数": int((rev["前15集合重合数"] == 15).sum()),
             "前15内部无逆序的次数": int((rev["前15内部逆序对数"] == 0).sum()),
             "前15内部逆序对数最大值": int(rev["前15内部逆序对数"].max()),
             "前15集合重合数最小值": int(rev["前15集合重合数"].min()),
             "全体Kendall最小值": round(float(rev["全体Kendall"].min()), 4),
             "出现逆序的剔除产品": rev[rev["前15内部逆序对数"] > 0][["剔除产品", "原名次", "前15内部逆序对数"]].values.tolist(),
             "前15集合改变的剔除产品": rev[rev["前15集合重合数"] < 15][["剔除产品", "原名次", "前15集合重合数"]].values.tolist()},
    "Kendall协和系数": {"W": round(float(W_kendall), 4), "卡方": round(float(chi_stat), 2), "自由度": int(n_ - 1), "p": p_kendall},
}, "q2_summary.json")

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 100)
print("AHP", dict(zip(names, np.round(w_ahp, 3))), "CR", round(CR, 4))
print(wt.round(3).to_string()); print(crit_w.round(3).to_string())
print(res[["型号", "机型", "单价", "综合得分", "排名", "性能", "经济", "适配性", "安全合规", "成熟度", "加权和排名", "VIKOR排名", "准入站点数", "P前15_0.2", "P前15_0.5", "P前15_uniform"]].round(3).head(26).to_string())
print(oat.round(3).to_string(index=False))
