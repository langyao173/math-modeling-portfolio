# -*- coding: utf-8 -*-
"""数据审计：附件2表头与数据的核对、附件3不可行规则复现、口径与自洽性检查。"""
import itertools

import numpy as np
import pandas as pd

from common import DATA, SCENES, SITE_COLS, load, save_json

P, S, F, H, par = load()
out = {}
feas = F.values >= 0
D = S["任务量"].values
THRESH = ["最低负载", "最低自由度", "最低续航", "最高精度", "最低泛化", "适配阈值"]     # 字段字典中六项门槛的先后次序
PROD = {"最低负载": ("负载", 1), "最低自由度": ("自由度", 1), "最低续航": ("续航", 1),
        "最高精度": ("精度", -1), "最低泛化": ("泛化", 1)}                           # 门槛 -> (产品参数, 方向)

# ---------- 1. 附件2第 J—T 列：表头文字、取值域与核对后的含义 ----------
raw = pd.read_excel(DATA, sheet_name="02-附件2站点需求", header=1)
hdr = [str(c).replace("\n", "") for c in raw.columns]
LABEL = {"危险等级": "危险等级", "现有人工成本": "人工成本", "服务时段": "服务时段", "单站点采购台数上限": "台数上限",
         "最低负载": "最低负载", "最低自由度": "最低自由度", "最低续航": "最低续航", "最高定位精度": "最高精度",
         "最低智能泛化分": "最低泛化", "适配分阈值": "适配阈值", "可接受机型": "可接受机型"}


def field_of(text):
    """表头文字 -> 字段名。"""
    return next(v for k, v in LABEL.items() if text.startswith(k))


rows = []
for j in range(9, 20):
    col = raw.iloc[:, j]
    numeric = pd.api.types.is_numeric_dtype(col)
    rows.append({"列": chr(65 + j), "表头": hdr[j], "表头字段": field_of(hdr[j]), "核对后的含义": SITE_COLS[j],
                 "取值域": f"{col.min():g}~{col.max():g}" if numeric else "文本",
                 "合计": float(col.sum()) if numeric else None,
                 "表头相符": field_of(hdr[j]) == SITE_COLS[j]})
out["表头核对"] = rows
out["表头不符的列"] = [r["列"] for r in rows if not r["表头相符"]]
by_label = {r["表头字段"]: raw.iloc[:, 9 + k] for k, r in enumerate(rows)}          # 按表头字面取列

# 说明页与字段字典给出的可核对信息：三项合计、台数上限默认值 3 台
out["合计校验"] = {"任务量": int(S["任务量"].sum()), "可替代人力": int(S["可替代人力"].sum()),
               "人工成本": float(S["人工成本"].sum()), "说明页": [2467, 240, 2498],
               "表头标为人工成本的列合计": float(by_label["人工成本"].sum())}
out["台数上限核对"] = {"核对后取值分布": {int(k): int(v) for k, v in S["台数上限"].value_counts().sort_index().items()},
                 "表头标为台数上限的列取值域": f"{by_label['台数上限'].min():g}~{by_label['台数上限'].max():g}"}


def admit(th):
    """给定六项门槛（字段名 -> 36 维数组）时的准入矩阵。"""
    A = feas & (F.values >= th["适配阈值"][:, None])
    for name, (f, sgn) in PROD.items():
        A &= sgn * P[f].values[None, :] >= sgn * th[name][:, None]
    return A


def reach(A):
    """准入组合数、无准入产品的站点数、可达覆盖率上限（全市与分场景）。"""
    none = A.sum(1) == 0
    sc = {g: round(float(D[(S["场景"] == g).values & ~none].sum() / D[(S["场景"] == g).values].sum()), 4) for g in SCENES}
    return {"准入组合": int(A.sum()), "无准入产品的站点数": int(none.sum()),
            "全市可达覆盖率上限": round(float(D[~none].sum() / D.sum()), 4), "各场景可达覆盖率上限": sc,
            "低于场景覆盖率下限的场景数": int(sum(v < par["场景覆盖率下限"] for v in sc.values()))}


lit = {k: by_label[k].astype(float).values for k in THRESH}
out["按表头字面读取"] = reach(admit(lit))
out["按表头字面读取"]["最低负载高于全部产品最大负载的站点数"] = int((lit["最低负载"] > P["负载"].max()).sum())
out["按核对后的含义读取"] = reach(admit({k: S[k].values.astype(float) for k in THRESH}))

# 八个数值列与八个字段名的全部 8! 种对应方式，逐一按可核对条件筛选
V = {r["列"]: raw.iloc[:, 9 + k].astype(float).values for k, r in enumerate(rows) if r["合计"] is not None}
FIELDS = [r["核对后的含义"] for r in rows if r["合计"] is not None]


def effective(name, v):
    """门槛逐项有效：每个站点至少有一款产品能满足，且不是对全部产品都自动成立。"""
    f, sgn = PROD[name]
    M = sgn * P[f].values[None, :] >= sgn * v[:, None]
    return bool(M.any(1).all() and not M.all())


passed = []
for perm in itertools.permutations(V):
    m = dict(zip(FIELDS, perm))
    cap, th = V[m["台数上限"]], V[m["适配阈值"]]
    if V[m["人工成本"]].sum() != 2498:                                   # 说明页：人工成本合计 2498 万元/年
        continue
    if not (np.all(cap == np.round(cap)) and cap.max() <= 10 and (cap == 3).any()):   # 字段字典：默认值 3 台
        continue
    if not all(effective(k, V[m[k]]) for k in PROD):
        continue
    if th.min() < 0 or th.max() > 100 or ((F.values >= th[:, None]) | ~feas).all():   # 0—100 分制且起筛选作用
        continue
    passed.append(m)
ordered = [m for m in passed if [m[k] for k in THRESH] == sorted(m[k] for k in THRESH)]
gen_scene = S.groupby("场景")["最低泛化"].mean().sort_values(ascending=False)
out["对应方式枚举"] = {"总数": int(np.prod(range(1, len(V) + 1))), "通过核对条件": len(passed),
                 "通过方式中各字段的取列": {k: sorted({m[k] for m in passed}) for k in FIELDS},
                 "六项门槛保持字段字典次序的方式数": len(ordered),
                 "与本程序口径一致": bool(len(ordered) == 1 and
                                   ordered[0] == {r["核对后的含义"]: r["列"] for r in rows if r["合计"] is not None}),
                 "最低泛化分均值最高的三个场景": list(gen_scene.index[:3])}

# ---------- 2. 编号连续性、机型集合一致 ----------
out["编号连续"] = bool(list(P.index) == [f"R{i:03d}" for i in range(1, 49)]
                    and list(S.index) == [f"S{i:03d}" for i in range(1, 37)])
acc = S["可接受机型"].str.split(";")
out["机型集合一致"] = bool(set(sum(acc.tolist(), [])) <= set(P["机型"]))

# ---------- 3. 复现附件3的 -1：机型不接受 / 防护等级不足 / R5 无防爆 / TRL 不足 ----------
ip_min = H["IP下限"].to_dict()
trl_min = H["最低TRL"].to_dict()
ex_req = H["需防爆"].to_dict()
rule = np.zeros(F.shape, dtype=bool)          # True = 规则判定可行
why = np.zeros((4,), dtype=int)                # 四类不可行原因各自命中的单元格数
first = {k: 0 for k in ["机型不接受", "防护等级不足", "R5无防爆", "TRL不足"]}
for a, s in enumerate(F.index):
    hz = S.at[s, "危险等级"]
    for b, r in enumerate(F.columns):
        c1 = P.at[r, "机型"] in acc[s]
        c2 = P.at[r, "IP"] >= ip_min[hz]
        c3 = (not ex_req[hz]) or P.at[r, "Ex"] == 1
        c4 = P.at[r, "TRL"] >= trl_min[hz]
        rule[a, b] = c1 and c2 and c3 and c4
        for k, c in zip(first, [c1, c2, c3, c4]):   # 按顺序记录首个不满足的原因
            if not c:
                first[k] += 1
                break
out["规则复现"] = {"矩阵可行格": int(feas.sum()), "规则可行格": int(rule.sum()),
               "一致格数": int((feas == rule).sum()), "总格数": int(feas.size),
               "不可行占比": round(1 - feas.mean(), 4), "首因分解": first}

# ---------- 4. 运维/单价 8%~15%，年度额度合计 ----------
ratio = P["年运维"] / P["单价"]
out["运维比例"] = {"min": round(ratio.min(), 4), "max": round(ratio.max(), 4),
               "越界数": int(((ratio < 0.08) | (ratio > 0.15)).sum())}
out["额度合计"] = par["2027 年度额度"] + par["2028 年度额度"] + par["2029 年度额度"]

# ---------- 5. 每站可行产品数（矩阵口径）与各场景可行机型数 ----------
n_feas = pd.Series(feas.sum(1), index=F.index)
out["每站矩阵可行数_min"] = int(n_feas.min())
sc = {}
for g in SCENES:
    idx = S.index[S["场景"] == g]
    sc[g] = int((F.loc[idx].values >= 0).any(0).sum())
out["场景可行机型数"] = sc

# ---------- 6. 非负适配分能否由附件1、2字段解释（线性模型拟合优度） ----------
rows = []
for s in F.index:
    for r in F.columns:
        v = F.at[s, r]
        if v >= 0:
            rows.append({"分": v, "站点": s, "产品": r, "机型": P.at[r, "机型"], "场景": S.at[s, "场景"],
                         "泛化": P.at[r, "泛化"], "TRL": P.at[r, "TRL"], "单价": P.at[r, "单价"],
                         "质保": P.at[r, "质保"]})
D = pd.DataFrame(rows)
X = pd.get_dummies(D[["机型", "场景"]].astype(str).agg("|".join, axis=1), dtype=float)
X["泛化"] = D["泛化"].values
A = np.column_stack([X.values, np.ones(len(D))])
beta, *_ = np.linalg.lstsq(A, D["分"].values, rcond=None)
resid = D["分"].values - A @ beta
out["适配分可解释性"] = {"样本": int(len(D)), "R2": round(1 - resid.var() / D["分"].var(), 4),
                    "残差标准差": round(float(resid.std()), 3)}

# ---------- 7. 站点面积：字段说明要求面积小于 500 m² 的站点限制大型履带设备入场 ----------
small = S.index[S["面积"] < 500]
takes_ld = S["可接受机型"].str.contains("履带特种")
out["站点面积限制"] = {"面积小于500的站点": list(small), "其中接受履带特种的站点数": int(takes_ld[small].sum()),
                  "接受履带特种的站点数": int(takes_ld.sum()), "接受履带特种的站点的最小面积": float(S.loc[takes_ld, "面积"].min())}

save_json(out, "s0_audit.json")
for k, v in out.items():
    print(k, "=>", v)
