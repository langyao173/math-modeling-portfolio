# -*- coding: utf-8 -*-
"""问题一（下）：场景需求结构、准入漏斗与供给缺口清单。"""
import numpy as np
import pandas as pd

from common import RES, SCENES, TYPES, save_json
from model_base import GATES, P, S, F, admit_matrix, eff_capacity, gate_table

G = gate_table()
A = admit_matrix()
K = eff_capacity()                         # 单台有效日产能 36x48

# ---------- 1. 场景需求结构 ----------
dem = S.groupby("场景").agg(站点数=("任务量", "size"), 日均任务量=("任务量", "sum"), 可替代人力=("可替代人力", "sum"),
                          人工成本=("人工成本", "sum"), 平均危险级=("危险级", "mean"), 最高危险级=("危险级", "max"),
                          全天候站点=("时长", lambda s: int((s >= 24).sum())), 台数上限合计=("台数上限", "sum")).loc[SCENES]
dem["任务份额"] = dem["日均任务量"] / dem["日均任务量"].sum()
dem["人均人工成本"] = dem["人工成本"] / dem["可替代人力"]
dem["人均日任务"] = dem["日均任务量"] / dem["可替代人力"]
dem["单任务人工成本_元"] = dem["人工成本"] * 1e4 / (dem["日均任务量"] * 365)

# ---------- 2. 准入漏斗：逐关淘汰（按机型分解） ----------
alive = pd.Series(True, index=G.index)
fun = [{"关卡": "全部组合", **G.groupby("机型").size().reindex(TYPES).to_dict(), "合计": len(G)}]
for g in GATES:
    alive &= G[g]
    row = G[alive].groupby("机型").size().reindex(TYPES).fillna(0).astype(int).to_dict()
    fun.append({"关卡": g, **row, "合计": int(alive.sum())})
fun = pd.DataFrame(fun)
fun.to_csv(f"{RES}/q1_funnel.csv", index=False, encoding="utf-8-sig")
# 单独施加每道关卡时的否决率（在矩阵可行的 607 个组合内）
base = G[["机型接受", "防护等级", "防爆认证", "TRL"]].all(axis=1)
veto = G[base].groupby("机型")[GATES[4:]].agg(lambda s: 1 - s.mean()).reindex(TYPES)
veto.insert(0, "矩阵可行组合", G[base].groupby("机型").size().reindex(TYPES))
veto["最终准入组合"] = G[G["准入"]].groupby("机型").size().reindex(TYPES).fillna(0).astype(int)
veto.round(3).to_csv(f"{RES}/q1_veto_by_type.csv", encoding="utf-8-sig")

# ---------- 3. 站点层：准入机型数、可达产能与缺口 ----------
st = []
for s in S.index:
    a = A.loc[s].values.astype(bool)
    kmax = K[S.index.get_loc(s), a].max() if a.any() else 0.0
    reach = kmax * S.at[s, "台数上限"]
    d = S.at[s, "任务量"]
    st.append({"站点": s, "场景": S.at[s, "场景"], "站点名称": S.at[s, "站点名称"], "危险等级": S.at[s, "危险等级"],
               "任务量": d, "台数上限": S.at[s, "台数上限"], "时长": S.at[s, "时长"],
               "矩阵可行": int((F.loc[s] >= 0).sum()), "过适配阈值": int(G[(G["站点"] == s) & base & G["适配阈值"]].shape[0]),
               "准入": int(a.sum()), "准入厂商数": int(P.loc[A.columns[a], "厂商"].nunique()) if a.any() else 0,
               "单台最大有效产能": round(kmax, 1), "可达产能": round(reach, 1),
               "缺口量": round(max(0.0, d - reach), 1), "需求上浮20%缺口": round(max(0.0, 1.2 * d - reach), 1),
               "裕度": round(reach / d, 2)})
st = pd.DataFrame(st).set_index("站点")
st.to_csv(f"{RES}/q1_station_supply.csv", encoding="utf-8-sig")

# ---------- 4. 场景层缺口指标 ----------
gap = dem[["站点数", "日均任务量", "任务份额", "可替代人力", "人工成本"]].copy()
gap["矩阵可行机型"] = [int((F.loc[S.index[S["场景"] == g]].values >= 0).any(0).sum()) for g in SCENES]
gap["准入机型"] = [int(A.loc[S.index[S["场景"] == g]].values.any(0).sum()) for g in SCENES]
gap["准入厂商"] = [int(P.loc[A.columns[A.loc[S.index[S["场景"] == g]].values.any(0)], "厂商"].nunique()) for g in SCENES]
gap["名义缺口强度"] = gap["日均任务量"] / gap["矩阵可行机型"]        # 说明页口径
gap["有效缺口强度"] = gap["日均任务量"] / gap["准入机型"]            # 准入口径
gap["供给收缩率"] = 1 - gap["准入机型"] / gap["矩阵可行机型"]
gap["硬缺口任务"] = st.groupby("场景")["缺口量"].sum().reindex(SCENES)
gap["可达覆盖率上限"] = 1 - gap["硬缺口任务"] / gap["日均任务量"]
gap["需求上浮20%新增缺口"] = (st.groupby("场景")["需求上浮20%缺口"].sum().reindex(SCENES)
                         - 1.2 * gap["硬缺口任务"]).clip(lower=0)
gap.round(4).to_csv(f"{RES}/q1_gap_scene.csv", encoding="utf-8-sig")
dem.round(3).to_csv(f"{RES}/q1_scene_demand.csv", encoding="utf-8-sig")

# ---------- 5. 供给脆弱性：任一厂商退出后的可达覆盖率（N-1） ----------
Dv, Uv = S["任务量"].values, S["台数上限"].values
scene_of = S["场景"].values


def reach_cover(adm):
    """给定准入矩阵，各站按台数上限配置产能最大的准入机型时的可覆盖任务量。"""
    kmax = np.where(adm, K, 0.0).max(1)
    return np.minimum(Dv, kmax * Uv)


base_cov = reach_cover(A.values.astype(bool))
vend = []
for m in sorted(P.loc[A.columns[A.values.any(0)], "厂商"].unique()):
    adm = A.values.astype(bool) & (P["厂商"].values != m)[None, :]
    cov = reach_cover(adm)
    lost = [s for s, a0, a1 in zip(S.index, A.values.any(1), adm.any(1)) if a0 and not a1]
    row = {"退出厂商": m, "该厂商准入产品数": int((A.values.any(0) & (P["厂商"].values == m)).sum()),
           "失去的准入组合": int(A.values.sum() - adm.sum()), "失去全部准入机型的站点": "、".join(lost) if lost else "—",
           "全市可达覆盖率": cov.sum() / Dv.sum(), "可达覆盖率降幅": (base_cov.sum() - cov.sum()) / Dv.sum()}
    for g in SCENES:
        row[f"可达覆盖率_{g}"] = cov[scene_of == g].sum() / Dv[scene_of == g].sum()
    row["跌破85%下限的场景"] = "、".join(g for g in SCENES if row[f"可达覆盖率_{g}"] < 0.85 - 1e-9
                                    and base_cov[scene_of == g].sum() / Dv[scene_of == g].sum() >= 0.85 - 1e-9) or "—"
    vend.append(row)
vend = pd.DataFrame(vend)
vend.round(4).to_csv(f"{RES}/q1_vendor_exit.csv", index=False, encoding="utf-8-sig")

adm_products = list(A.columns[A.values.any(0)])
save_json({
    "组合总数": int(len(G)), "矩阵可行组合": int(base.sum()), "最终准入组合": int(G["准入"].sum()),
    "准入产品": adm_products, "准入产品数": len(adm_products),
    "准入产品机型": P.loc[adm_products, "机型"].value_counts().to_dict(),
    "零准入站点": list(st.index[st["准入"] == 0]),
    "零准入站点原因": {s: {g: int(G[(G["站点"] == s) & base][g].sum()) for g in GATES[4:]} for s in st.index[st["准入"] == 0]},
    "准入产品厂商": P.loc[adm_products, "厂商"].to_dict(),
    "总需求": int(S["任务量"].sum()), "硬缺口任务": float(st["缺口量"].sum()),
    "每站准入数分布": st["准入"].value_counts().sort_index().to_dict(),
    "基准全市可达覆盖率": float(base_cov.sum() / Dv.sum()),
    "厂商退出_全市可达覆盖率最低": {"厂商": str(vend.loc[vend["全市可达覆盖率"].idxmin(), "退出厂商"]),
                         "可达覆盖率": float(vend["全市可达覆盖率"].min())},
    "厂商退出_造成站点失去全部机型的厂商": vend[vend["失去全部准入机型的站点"] != "—"][["退出厂商", "失去全部准入机型的站点"]].values.tolist(),
    "准入厂商数不超过2家的站点": {s: int(n) for s, n in st["准入厂商数"].items() if 0 < n <= 2},
}, "q1_supply_summary.json")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(dem.round(2).to_string()); print(fun.to_string(index=False)); print(veto.round(3).to_string())
print(gap.round(3).to_string()); print(vend.round(3).to_string())
print(st[["场景", "任务量", "台数上限", "时长", "准入", "准入厂商数", "单台最大有效产能", "可达产能", "缺口量", "需求上浮20%缺口", "裕度"]].to_string())
