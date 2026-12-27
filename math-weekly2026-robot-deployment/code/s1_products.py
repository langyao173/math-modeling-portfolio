# -*- coding: utf-8 -*-
"""问题一（上）：产品库描述统计、方差分解、三类市场定位聚类、价格—性能分层。"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_samples,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

from common import RES, SEED, TYPES, load, save_json

P, S, F, H, par = load()
X = P.copy()
for c in ["单价", "年运维", "负载", "精度"]:
    X["ln" + c] = np.log(X[c])
tier = P["质保"].map({2: "入门", 3: "中端", 5: "高端"})
TIERS = ["入门", "中端", "高端"]

# ---------- 1. 描述统计（按机型） ----------
num = ["自由度", "负载", "速度", "续航", "精度", "泛化", "单价", "年运维", "质保", "TRL", "产能"]
desc = P.groupby("机型")[num].agg(["mean", "min", "max"]).loc[TYPES]
desc.columns = [f"{a}_{b}" for a, b in desc.columns]
desc.insert(0, "款数", P.groupby("机型").size().loc[TYPES])
desc.round(2).to_csv(f"{RES}/q1_desc_by_type.csv", encoding="utf-8-sig")
allstat = P[num].describe().T[["mean", "std", "min", "50%", "max"]]
allstat["cv"] = allstat["std"] / allstat["mean"]
allstat.round(3).to_csv(f"{RES}/q1_desc_all.csv", encoding="utf-8-sig")


# ---------- 2. 机型—档位双因素方差分解 ----------
def eta2(y, g):
    y = np.asarray(y, float)
    sst = ((y - y.mean()) ** 2).sum()
    ssb = sum(len(v) * (v.mean() - y.mean()) ** 2 for _, v in pd.Series(y).groupby(np.asarray(g)))
    return ssb / sst


dec = []
D = pd.get_dummies(pd.DataFrame({"a": P["机型"].values, "b": tier.values}), drop_first=True, dtype=float)
A = np.column_stack([np.ones(len(P)), D.values])
for c, lab in [("自由度", "自由度"), ("ln精度", "定位精度"), ("续航", "续航"), ("ln单价", "单价"), ("ln负载", "负载"),
               ("速度", "速度"), ("产能", "日均产能"), ("IP", "防护等级"), ("TRL", "TRL"), ("泛化", "智能泛化"),
               ("质保", "质保"), ("感知档", "感知配置")]:
    y = X[c].astype(float).values
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    r2 = 1 - ((y - A @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    dec.append({"指标": lab, "机型解释": eta2(y, P["机型"]), "档位解释": eta2(y, tier), "加性模型R2": r2})
dec = pd.DataFrame(dec)
dec.round(4).to_csv(f"{RES}/q1_variance_decomp.csv", index=False, encoding="utf-8-sig")

# ---------- 3. 聚类：档位 + 价格 + 防护 七个特征 ----------
feats = ["泛化", "感知档", "TRL", "质保", "ln单价", "IP", "Ex"]
Z = StandardScaler().fit_transform(X[feats].astype(float))
scan = []
for k in range(2, 8):
    km = KMeans(k, n_init=100, random_state=SEED).fit(Z)
    wd = AgglomerativeClustering(k, linkage="ward").fit(Z)
    scan.append({"k": k, "轮廓系数": silhouette_score(Z, km.labels_), "CH指数": calinski_harabasz_score(Z, km.labels_),
                 "DB指数": davies_bouldin_score(Z, km.labels_), "SSE": km.inertia_,
                 "KMeans与Ward一致性ARI": adjusted_rand_score(km.labels_, wd.labels_)})
scan = pd.DataFrame(scan)
scan.round(4).to_csv(f"{RES}/q1_k_scan.csv", index=False, encoding="utf-8-sig")

km = KMeans(3, n_init=100, random_state=SEED).fit(Z)
wd = AgglomerativeClustering(3, linkage="ward").fit(Z)
lab = pd.Series(km.labels_, index=P.index)
# 按簇特征命名：含防爆认证 -> 特种专用；其余两簇按泛化均值高低 -> 旗舰型 / 性价比主力
ex_share = P["Ex"].groupby(lab).mean()
special = ex_share.idxmax()
rest = [c for c in range(3) if c != special]
flag = max(rest, key=lambda c: P.loc[lab == c, "泛化"].mean())
main = [c for c in rest if c != flag][0]
name = {special: "特种专用", flag: "旗舰型", main: "性价比主力"}
cluster = lab.map(name)

# 稳健性：七个特征逐一剔除后重新聚类，与全特征分簇比较；另与平均连接层次聚类比较
drop_ari = {}
for f in feats:
    idx = [k for k, g in enumerate(feats) if g != f]
    drop_ari[f] = adjusted_rand_score(km.labels_, KMeans(3, n_init=100, random_state=SEED).fit(Z[:, idx]).labels_)
avg_ari = adjusted_rand_score(km.labels_, AgglomerativeClustering(3, linkage="average").fit(Z).labels_)
sil = pd.Series(silhouette_samples(Z, km.labels_), index=P.index)

# ---------- 4. 能力指数与价格—性能分层 ----------
# 组内标准化的六项作业性能 + 四项档位指标 -> 第一主成分，线性拉伸到 0~100
W = pd.DataFrame(index=P.index)
for c in ["自由度", "负载", "速度", "续航", "产能"]:
    W[c] = X.groupby("机型")[c].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
W["精度"] = -X.groupby("机型")["ln精度"].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
for c in ["泛化", "感知档", "TRL", "质保"]:
    W[c] = (X[c] - X[c].mean()) / X[c].std(ddof=0)
pca = PCA().fit(W.values)
pc1 = pca.transform(W.values)[:, 0]
if np.corrcoef(pc1, P["泛化"])[0, 1] < 0:
    pc1 = -pc1
ability = 100 * (pc1 - pc1.min()) / (pc1.max() - pc1.min())

# 特征价格回归：ln 单价 = 机型固定效应 + 档位效应
Dm = pd.get_dummies(P["机型"], dtype=float)[TYPES]
Dt = pd.get_dummies(tier, dtype=float)[["中端", "高端"]]
Ah = np.column_stack([Dm.values, Dt.values])
bh = np.linalg.lstsq(Ah, X["ln单价"].values, rcond=None)[0]
fit = Ah @ bh
r2h = 1 - ((X["ln单价"] - fit) ** 2).sum() / ((X["ln单价"] - X["ln单价"].mean()) ** 2).sum()
# 能力弹性：ln 单价 = 机型固定效应 + b * 能力指数
Ae = np.column_stack([Dm.values, ability])
be = np.linalg.lstsq(Ae, X["ln单价"].values, rcond=None)[0]
r2e = 1 - ((X["ln单价"] - Ae @ be) ** 2).sum() / ((X["ln单价"] - X["ln单价"].mean()) ** 2).sum()

out = pd.DataFrame({"型号": P["型号"], "机型": P["机型"], "厂商": P["厂商"], "档位": tier, "聚类": cluster,
                    "轮廓值": sil.round(3), "能力指数": np.round(ability, 1), "单价": P["单价"],
                    "年运维": P["年运维"], "产能": P["产能"], "泛化": P["泛化"], "TRL": P["TRL"],
                    "万元产能": (P["产能"] / P["单价"]).round(3),
                    "价格残差": (X["ln单价"] - fit).round(4)})
out.to_csv(f"{RES}/q1_cluster.csv", encoding="utf-8-sig")

prof = P.assign(聚类=cluster, 能力指数=ability, 万元产能=P["产能"] / P["单价"]).groupby("聚类")[
    ["单价", "年运维", "泛化", "TRL", "质保", "IP", "Ex", "产能", "负载", "能力指数", "万元产能"]].mean()
prof.insert(0, "款数", cluster.value_counts())
prof = prof.loc[["旗舰型", "性价比主力", "特种专用"]]
prof.round(2).to_csv(f"{RES}/q1_cluster_profile.csv", encoding="utf-8-sig")
ladder = P.assign(档位=tier).pivot_table(index="机型", columns="档位", values="单价", aggfunc="mean").loc[TYPES, TIERS]
ladder["高端/入门"] = ladder["高端"] / ladder["入门"]
cap_l = P.assign(档位=tier).pivot_table(index="机型", columns="档位", values="产能", aggfunc="mean").loc[TYPES, TIERS]
ladder["产能_高端/入门"] = cap_l["高端"] / cap_l["入门"]
ladder.round(3).to_csv(f"{RES}/q1_price_ladder.csv", encoding="utf-8-sig")

save_json({
    "聚类特征": feats,
    "簇规模": cluster.value_counts().to_dict(),
    "轮廓系数_k3": round(float(silhouette_score(Z, km.labels_)), 4),
    "CH指数_k3": round(float(calinski_harabasz_score(Z, km.labels_)), 2),
    "DB指数_k3": round(float(davies_bouldin_score(Z, km.labels_)), 4),
    "k扫描": scan.round(4).to_dict(orient="records"),
    "KMeans与Ward_ARI_k3": float(adjusted_rand_score(km.labels_, wd.labels_)),
    "KMeans与平均连接_ARI_k3": float(avg_ari),
    "逐一剔除特征后的ARI": {f: round(float(v), 4) for f, v in drop_ari.items()},
    "聚类与机型ARI": round(float(adjusted_rand_score(km.labels_, P["机型"])), 4),
    "簇内机型构成": pd.crosstab(cluster, P["机型"]).to_dict(),
    "簇内档位构成": pd.crosstab(cluster, tier).to_dict(),
    "能力指数_PC1解释率": round(float(pca.explained_variance_ratio_[0]), 4),
    "特征价格回归": {"R2": round(float(r2h), 4),
               "机型基准价_入门(万元)": {t: round(float(np.exp(b)), 2) for t, b in zip(TYPES, bh[:5])},
               "中端溢价": round(float(np.exp(bh[5]) - 1), 4), "高端溢价": round(float(np.exp(bh[6]) - 1), 4)},
    "能力弹性回归": {"R2": round(float(r2e), 4), "每10分能力指数的价格涨幅": round(float(np.exp(10 * be[5]) - 1), 4)},
    "万元产能_按档位": (P["产能"] / P["单价"]).groupby(tier).mean().round(3).to_dict(),
    "万元产能_按聚类": (P["产能"] / P["单价"]).groupby(cluster).mean().round(3).to_dict(),
}, "q1_cluster_summary.json")

print(scan.round(3).to_string(index=False))
print(prof.round(2).to_string())
print(ladder.round(2).to_string())
print(dec.round(3).to_string(index=False))
print(open(f"{RES}/q1_cluster_summary.json", encoding="utf-8").read())
