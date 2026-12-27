# -*- coding: utf-8 -*-
"""问题四（中）：购置时点分析、确定性滚动采购与对照策略、缺口与政策试算。"""
import numpy as np
import pandas as pd

import model_base as mb
from common import RES, SCENES, save_json
from opt_core import (ADMIT, NG, SCENE_ID, ConfigModel, P, S, build_instance, evaluate_x, reach_bound,
                      station_configs)
from roll_core import (D0, LAB, LF, QUOTA, SITES, T, X0, XB, base_inst, dsc, leq, realize, rolling, strategy,
                       to_cfg)

PATHS = {"需求下行": [1.0, 0.9, 0.8], "需求平稳": [1.0, 1.0, 1.0], "需求上行": [1.0, 1.1, 1.2]}
STRATS = ["滚动优化", "一次到位", "预留裕度", "等待降价", "按危险等级分三批"]
tab, plans = [], {}
for sn in STRATS:
    for pn, g in PATHS.items():
        p = strategy(sn, g); plans[(sn, pn)] = p
        r = realize(p, g)
        tab.append({"策略": sn, "需求路径": pn, "净现值": r["npv"], "2027台数": r["units"][0], "2028台数": r["units"][1],
                    "2029台数": r["units"][2], "2027覆盖率": r["cov"][0], "2028覆盖率": r["cov"][1], "2029覆盖率": r["cov"][2],
                    "2027支出": r["cash"][0].sum(), "2028支出": r["cash"][1].sum(), "2029支出": r["cash"][2].sum(),
                    "三年支出合计": r["cash"].sum()})
tab = pd.DataFrame(tab)
tab.round(3).to_csv(f"{RES}/q4_strategy_compare.csv", index=False, encoding="utf-8-sig")
piv = tab.pivot(index="策略", columns="需求路径", values="净现值").loc[STRATS, list(PATHS)]
piv["最坏情形"] = piv[list(PATHS)].min(axis=1); piv["三路径均值"] = piv[list(PATHS)].mean(axis=1)
piv.round(2).to_csv(f"{RES}/q4_strategy_npv.csv", encoding="utf-8-sig")

# ---------- 滚动方案的逐年采购清单 ----------
rows = []
for pn in PATHS:
    for s, p in zip(SITES, plans[("滚动优化", pn)]):
        prev = tuple([0] * len(s.js))
        for y in range(T):
            for k in range(len(s.js)):
                n = p[y][k] - prev[k]
                if n:
                    j = s.js[k]
                    rows.append({"需求路径": pn, "年份": mb.YEARS[y], "站点": S.index[s.i], "场景": S["场景"].iloc[s.i],
                                 "危险等级": S["危险等级"].iloc[s.i], "产品": P.index[j], "型号": P["型号"].iloc[j],
                                 "机型": P["机型"].iloc[j], "台数": int(n), "净购置": round(n * s.upv[k, y, 1], 2)})
            prev = p[y]
roll = pd.DataFrame(rows)
roll.to_csv(f"{RES}/q4_rolling_purchases.csv", index=False, encoding="utf-8-sig")
by_year = roll.groupby(["需求路径", "年份"])["台数"].sum().unstack(fill_value=0)

# 需求平稳路径下滚动方案的逐年逐场景覆盖率
pb = plans[("滚动优化", "需求平稳")]
cov_sc = np.zeros((T, NG))
for s, p in zip(SITES, pb):
    for y in range(T):
        cov_sc[y, SCENE_ID[s.i]] += s.serve(p[y], D0[s.i])[0]
cov_sc /= np.array([D0[SCENE_ID == g].sum() for g in range(NG)])[None, :]
pd.DataFrame(cov_sc, index=mb.YEARS, columns=SCENES).round(4).to_csv(f"{RES}/q4_rolling_scene_cov.csv", encoding="utf-8-sig")

# 对照：覆盖率下限从 2027 年起就考核时的滚动方案
strict = {}
for pn, g in PATHS.items():
    r = realize(rolling(g, floor_from=0), g)
    strict[pn] = {"净现值": round(float(r["npv"]), 2), "逐年累计台数": [int(u) for u in r["units"]],
                  "相对建设期口径的净现值变化": round(float(r["npv"] - piv.loc["滚动优化", pn]), 2)}

# ---------- 逐站“推迟一年”的得失（按推荐方案的站点配置） ----------
wait = []
for s in SITES:
    c = to_cfg(s, X0[s.i])
    if sum(c) == 0:
        continue
    z = tuple([0] * len(s.js))
    v = [s.path_value(tuple(c if y >= y0 else z for y in range(T)), [1, 1, 1])[0] for y0 in range(T)]
    save = s.buy(z, c, 0)[0] - s.buy(z, c, 1)[0]
    lost = LAB[s.i] * LF[0] * s.serve(c, D0[s.i])[1] / D0[s.i] * dsc(1)
    wait.append({"站点": S.index[s.i], "场景": S["场景"].iloc[s.i], "危险等级": S["危险等级"].iloc[s.i],
                 "2027购入净现值": v[0], "2028购入净现值": v[1], "2029购入净现值": v[2],
                 "推迟一年省下支出": save, "推迟一年损失节约": lost, "损失节省比": lost / save,
                 "最佳购入年": mb.YEARS[int(np.argmax(v))]})
wait = pd.DataFrame(wait)
wait.round(3).to_csv(f"{RES}/q4_wait_value.csv", index=False, encoding="utf-8-sig")

# ---------- 年度资金表（需求平稳路径的滚动方案） ----------
rb = realize(pb, [1, 1, 1])
carry, budget_rows = 0.0, []
for y in range(T):
    avail = QUOTA[y] + carry
    spend = rb["cash"][y].sum()
    budget_rows.append({"年份": mb.YEARS[y], "当年额度": QUOTA[y], "上年结转": carry, "可用额度": avail,
                        "净购置": rb["cash"][y, 0], "配套": rb["cash"][y, 1], "运维": rb["cash"][y, 2], "支出合计": spend,
                        "采购上限": mb.BUY_SHARE * avail, "采购占可用额度": rb["cash"][y, 0] / avail,
                        "累计台数": int(rb["units"][y]), "任务覆盖率": rb["cov"][y], "结余": avail - spend})
    carry = max(0.0, min(QUOTA[y], avail - spend))
budget = pd.DataFrame(budget_rows)
budget.round(3).to_csv(f"{RES}/q4_budget_by_year.csv", index=False, encoding="utf-8-sig")

# ---------- 两阶段：推荐方案之后补齐到效益最大方案 B 的年份比较 ----------
two = []
for y1 in range(T):
    paths = []
    for s, p in zip(SITES, pb):
        cB = to_cfg(s, XB[s.i])
        paths.append(tuple(cB if (y >= y1 and leq(p[y], cB)) else p[y] for y in range(T)))
    r = realize(paths, [1, 1, 1])
    two.append({"补齐年份": mb.YEARS[y1], "净现值": r["npv"], "2029台数": int(r["units"][2]), "2029覆盖率": r["cov"][2],
                "三年支出合计": r["cash"].sum(), "相对滚动方案净现值": r["npv"] - rb["npv"]})
two = pd.DataFrame(two)
two.round(3).to_csv(f"{RES}/q4_two_stage.csv", index=False, encoding="utf-8-sig")


# ---------- 缺口试算：单项门槛放宽后 S008 / S030 的可用产品与效益 ----------
G = mb.gate_table()
b0 = evaluate_x(base_inst, X0)


def relax_trial(site, label, skip, extra=None):
    adm = ADMIT.copy()
    i = list(S.index).index(site)
    g = G[G["站点"] == site].set_index("产品").loc[P.index]
    ok = np.ones(len(P), dtype=bool)
    for name in mb.GATES:
        if name not in skip:
            ok &= g[name].values
    if extra is not None:
        ok &= extra(g)
    adm[i] = ok
    res = {"站点": site, "放宽项": label, "新增准入产品": "、".join(P.index[ok]) if ok.any() else "无", "最优配置": "—",
           "新增全周期成本": 0.0, "新增年节约": 0.0, "新增净现值": 0.0, "任务覆盖率": b0["cov_all"]}
    if ok.any():
        inst = build_instance(admit=adm)
        m = ConfigModel(inst, station_configs(inst)); sol = m.solve(-m.c_npv)
        x = {P.index[j]: int(sol["X"][i, j]) for j in np.where(sol["X"][i] > 0)[0]}
        res.update({"最优配置": "＋".join(f"{P.at[r, '型号']}×{c}" for r, c in x.items()) or "—",
                    "新增全周期成本": sol["f2"] - b0["f2"], "新增年节约": sol["labor_saved"] - b0["labor_saved"],
                    "新增净现值": sol["npv"] - b0["npv"], "任务覆盖率": sol["cov_all"]})
    return res


trials = pd.DataFrame([
    relax_trial("S008", "定位精度上限 1.0→1.2 mm", ["精度"], lambda g: P["精度"].values <= 1.2),
    relax_trial("S030", "适配分阈值 76→70", ["适配阈值"], lambda g: g["适配分"].values >= 70),
    relax_trial("S030", "续航、精度门槛按人形机型现状放宽", ["续航", "精度"]),
    relax_trial("S030", "上述两项同时放宽", ["适配阈值", "续航", "精度"], lambda g: g["适配分"].values >= 70),
])
trials.round(2).to_csv(f"{RES}/q4_gap_relax.csv", index=False, encoding="utf-8-sig")

# ---------- 政策试算 ----------
pol = {}
uc = mb.unit_cost()
ld = (P["机型"] == "履带特种").values
new_sub = np.minimum(mb.SUB_R[2027] * P["单价"].values, 45.0)
pol["履带特种补贴上限25→45万元"] = {
    "财政多支出": float((X0 * np.where(ld, new_sub - uc["补贴"].values, 0.0)[None, :]).sum()),
    "涉及台数": int(X0[:, ld].sum()),
    "实际补贴率_现行": float((X0[:, ld] * uc["补贴"].values[ld]).sum() / (X0[:, ld] * uc["购置价"].values[ld]).sum()),
    "实际补贴率_调整后": float((X0[:, ld] * new_sub[ld]).sum() / (X0[:, ld] * uc["购置价"].values[ld]).sum()),
    "轮式双臂实际补贴率": float((X0[:, ~ld] * uc["补贴"].values[~ld]).sum() / (X0[:, ~ld] * uc["购置价"].values[~ld]).sum())}
cf0 = station_configs(base_inst)
sh0 = pd.Series(X0.sum(0), index=P.index).groupby(P["厂商"]).sum() / X0.sum()
pol["厂商份额上限"] = {}
for cap in [0.35, 0.30, 0.25]:
    m = ConfigModel(base_inst, cf0, maker_cap=cap); sol = m.solve(-m.c_npv)
    if sol is None:
        pol["厂商份额上限"][f"{cap:.0%}"] = "不可行"
        continue
    sh = pd.Series(sol["X"].sum(0), index=P.index).groupby(P["厂商"]).sum() / sol["units"]
    pol["厂商份额上限"][f"{cap:.0%}"] = {"净现值变化": sol["npv"] - b0["npv"], "全周期成本变化": sol["f2"] - b0["f2"],
                                   "最大厂商份额": float(sh.max()), "HHI": float((sh ** 2).sum())}
i35 = list(S.index).index("S035")
inst_hi = build_instance(demand_scale=1.2)
ub1, _, _ = reach_bound(inst_hi)
inst_hi2 = build_instance(demand_scale=1.2); inst_hi2["U"] = inst_hi2["U"].copy(); inst_hi2["U"][i35] += 1
ub2, _, _ = reach_bound(inst_hi2)
pol["S035台数上限2→3(需求+20%)"] = {"科普教育可达覆盖率_前": float(ub1[SCENES.index("科普教育")]),
                               "科普教育可达覆盖率_后": float(ub2[SCENES.index("科普教育")])}

save_json({
    "策略净现值": piv.round(2).to_dict(orient="index"),
    "滚动相对一次到位_净现值增益": {pn: float(piv.loc["滚动优化", pn] - piv.loc["一次到位", pn]) for pn in PATHS},
    "首年即考核覆盖下限的滚动方案": strict,
    "滚动方案逐年采购台数": {str(k): v for k, v in by_year.to_dict(orient="index").items()},
    "需求平稳_逐年": budget.round(3).to_dict(orient="records"),
    "三年支出合计": float(rb["cash"].sum()), "三年支出占专项资金": float(rb["cash"].sum() / mb.BUDGET),
    "推迟一年_合计": {"省下支出": float(wait["推迟一年省下支出"].sum()), "损失节约": float(wait["推迟一年损失节约"].sum()),
                "损失节省比": float(wait["推迟一年损失节约"].sum() / wait["推迟一年省下支出"].sum()),
                "损失节省比小于1的站点": wait.loc[wait["损失节省比"] < 1, "站点"].tolist(),
                "最佳购入年分布": wait["最佳购入年"].value_counts().to_dict()},
    "两阶段": two.round(3).to_dict(orient="records"),
    "政策试算": pol,
    "推荐方案厂商份额": sh0.round(4).to_dict(), "推荐方案HHI": float((sh0 ** 2).sum()),
}, "q4_roll_summary.json")

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
print(piv.round(1).to_string()); print(tab.round(2).to_string()); print(by_year.to_string())
print(roll[roll["年份"] > 2027].to_string())
print(roll[(roll["年份"] == 2027) & (roll["需求路径"] == "需求平稳")].groupby("型号")["台数"].sum().to_dict())
print(wait.round(2).to_string()); print(budget.round(2).to_string()); print(two.round(2).to_string())
print(pd.DataFrame(cov_sc, index=mb.YEARS, columns=SCENES).round(3).to_string())
print(trials.round(2).to_string()); print(pol)
