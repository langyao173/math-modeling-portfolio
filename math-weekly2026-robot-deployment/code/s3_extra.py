# -*- coding: utf-8 -*-
"""问题三的补充核算：短名单内求解、任一厂商退出后的重优化、资金占用上界、分场景汇总、替代效率折算形式的检验、
片区集中度。"""
import json
import math
import os

import numpy as np
import pandas as pd

import model_base as mb
import opt_core as oc
from common import RES, SCENES, save_json

P, S = oc.P, oc.S
pid = list(P.index)
inst = oc.build_instance()
cfgs = oc.station_configs(inst)
model = oc.ConfigModel(inst, cfgs)
best = model.solve(-model.c_npv)
X = np.load(os.path.join(RES, "q3_recommended_X.npy"))
assert np.array_equal(X, best["X"]), "推荐方案应等于净现值最优解"

# ---------- 1. 仅在评价前 15 名内选型 ----------
top15 = json.load(open(os.path.join(RES, "q2_summary.json"), encoding="utf-8"))["前15"]
in_top = np.array([p in top15 for p in pid])
used = {pid[j]: int(X[:, j].sum()) for j in range(len(pid)) if X[:, j].sum() > 0}
inst_s = oc.build_instance(admit=oc.ADMIT & in_top[None, :])
ms = oc.ConfigModel(inst_s, oc.station_configs(inst_s))
rs = ms.solve(-ms.c_npv)
short = {
    "推荐方案用到的产品": used,
    "推荐方案中短名单产品台数": int(sum(v for k, v in used.items() if k in top15)),
    "推荐方案总台数": int(sum(used.values())),
    "短名单内准入组合数": int((oc.ADMIT & in_top[None, :]).sum()),
    "短名单内求解_净现值": round(rs["npv"], 2), "短名单内求解_台数": rs["units"],
    "短名单内求解_全周期成本": round(rs["f2"], 2), "短名单内求解_覆盖率": round(rs["cov_all"], 4),
    "净现值损失": round(best["npv"] - rs["npv"], 2), "净现值损失占比": round((best["npv"] - rs["npv"]) / best["npv"], 5),
    "配置不同的站点数": int((np.abs(rs["X"] - X).sum(1) > 0).sum()),
}

# ---------- 2. 供应安全：任一厂商退出后重新求净现值最优方案 ----------
makers = P["厂商"].values
vend = []
for m in sorted(set(makers[oc.ADMIT.any(0)])):
    inst_m = oc.build_instance(admit=oc.ADMIT & (makers != m)[None, :])
    ub_m, floor_m, _ = oc.reach_bound(inst_m)
    mm = oc.ConfigModel(inst_m, oc.station_configs(inst_m))
    rm = mm.solve(-mm.c_npv)
    vend.append({"退出厂商": m, "推荐方案中该厂商台数": int(X[:, makers == m].sum()),
                 "重优化_净现值": rm["npv"], "净现值损失": best["npv"] - rm["npv"], "净现值损失占比": (best["npv"] - rm["npv"]) / best["npv"],
                 "重优化_台数": rm["units"], "重优化_全周期成本": rm["f2"], "重优化_覆盖率": rm["cov_all"],
                 "配置变化站点数": int((np.abs(rm["X"] - X).sum(1) > 0).sum()),
                 "重优化_最大厂商份额": float(max(rm["X"][:, makers == k].sum() for k in set(makers)) / rm["units"]),
                 "各场景下限仍可满足": bool((ub_m >= np.minimum(mb.COVER_MIN, oc.reach_bound(inst)[0]) - 1e-9).all())})
vend = pd.DataFrame(vend)
vend.round(4).to_csv(os.path.join(RES, "q3_vendor_exit.csv"), index=False, encoding="utf-8-sig")
supply = {"最大净现值损失": round(float(vend["净现值损失"].max()), 2),
          "最大损失对应厂商": str(vend.loc[vend["净现值损失"].idxmax(), "退出厂商"]),
          "最大净现值损失占比": round(float(vend["净现值损失占比"].max()), 5),
          "各厂商净现值损失": {r["退出厂商"]: round(float(r["净现值损失"]), 2) for _, r in vend.iterrows()},
          "任一厂商退出后各场景下限均可满足": bool(vend["各场景下限仍可满足"].all())}

# ---------- 3. 资金占用上界：每站按上限买最贵的准入机型 ----------
net, om1 = inst["net"], inst["om1"]
ub_net = sum(inst["U"][i] * net[inst["admit"][i]].max() for i in range(oc.NS) if inst["admit"][i].any())
ub_om1 = sum(inst["U"][i] * om1[inst["admit"][i]].max() for i in range(oc.NS) if inst["admit"][i].any())
ub_fix = sum(mb.SITE_COST + mb.PILE_COST * inst["U"][i] for i in range(oc.NS) if inst["admit"][i].any())
fund = {"净购置上界": round(float(ub_net), 1), "首年运维上界": round(float(ub_om1), 1), "配套上界": round(float(ub_fix), 1),
        "首年资金占用上界": round(float(ub_net + ub_om1 + ub_fix), 1),
        "占专项资金比例": round(float((ub_net + ub_om1 + ub_fix) / mb.BUDGET), 4),
        "净购置上界占采购上限比例": round(float(ub_net / (mb.BUY_SHARE * mb.BUDGET)), 4),
        "推荐方案_净购置": round(best["net"], 2), "推荐方案_首年运维": round(best["om1"], 2)}

# ---------- 4. 推荐方案分场景汇总 ----------
rows = []
ty = P["机型"].values
for g, name in enumerate(SCENES):
    m = oc.SCENE_ID == g
    Xg = X[m]
    save_g = float((inst["L"][m] * best["qcover"][m] / inst["D"][m]).sum())
    cost_g = float(best["cost_i"][m].sum())
    rows.append({"场景": name, "站点数": int(m.sum()), "部署站点": int((Xg.sum(1) > 0).sum()),
                 "轮式双臂": int(Xg[:, ty == "轮式双臂"].sum()), "履带特种": int(Xg[:, ty == "履带特种"].sum()),
                 "日均任务量": float(inst["D"][m].sum()), "覆盖任务量": float(best["cover"][m].sum()),
                 "覆盖率": float(best["cover"][m].sum() / inst["D"][m].sum()),
                 "有效替代人力": float((inst["Hm"][m] * best["qcover"][m] / inst["D"][m]).sum()),
                 "全周期成本": cost_g, "年节约人工成本": save_g, "净现值": save_g * oc.ANNUITY - cost_g,
                 "效益成本比": save_g * oc.ANNUITY / cost_g if cost_g > 0 else np.nan})
sc = pd.DataFrame(rows)
tot = {"场景": "合计", "站点数": int(sc["站点数"].sum()), "部署站点": int(sc["部署站点"].sum()), "轮式双臂": int(sc["轮式双臂"].sum()),
       "履带特种": int(sc["履带特种"].sum()), "日均任务量": sc["日均任务量"].sum(), "覆盖任务量": sc["覆盖任务量"].sum(),
       "覆盖率": sc["覆盖任务量"].sum() / sc["日均任务量"].sum(), "有效替代人力": sc["有效替代人力"].sum(),
       "全周期成本": sc["全周期成本"].sum(), "年节约人工成本": sc["年节约人工成本"].sum(), "净现值": sc["净现值"].sum(),
       "效益成本比": sc["年节约人工成本"].sum() * oc.ANNUITY / sc["全周期成本"].sum()}
sc = pd.concat([sc, pd.DataFrame([tot])], ignore_index=True)
sc.round(4).to_csv(os.path.join(RES, "q3_scene_summary.csv"), index=False, encoding="utf-8-sig")

# ---------- 5. 服务时段与班次折算系数的分布 ----------
hours = S["时长"].value_counts().sort_index()
shift = {f"{h:g} h": {"站点数": int(n), "折算系数": round(float(min(1.0, h / mb.SHIFT_REF)), 4)} for h, n in hours.items()}

# ---------- 6. 不计任何约束时的方案空间规模：每站在台数上限内任选 48 款产品（多重集） ----------
free_log10 = sum(math.log10(sum(math.comb(oc.NP + n - 1, n) for n in range(int(u) + 1))) for u in S["台数上限"])

# ---------- 7. 替代效率的折算形式：把 s/100 换成 (s/100)^gamma 后重新求净现值最优方案 ----------
# gamma=0 即“准入即等效替代”，gamma 越大对适配分的折扣越重；gamma=1 为本文口径
form = []
for gam in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
    ig = oc.build_instance()
    ig["eff"] = np.where(ig["admit"], (np.where(ig["admit"], oc.FIT.values, 100.0) / 100.0) ** gam, 0.0)
    mg = oc.ConfigModel(ig, oc.station_configs(ig))
    rg = mg.solve(-mg.c_npv)
    eN = oc.evaluate_x(ig, X)
    form.append({"gamma": gam, "折算效率下限": float(ig["eff"][ig["admit"]].min()), "最优台数": rg["units"],
                 "最优净现值": rg["npv"], "方案N净现值": eN["npv"], "后悔值": rg["npv"] - eN["npv"],
                 "后悔值占比": (rg["npv"] - eN["npv"]) / rg["npv"],
                 "台数不同的站点数": int((rg["X"].sum(1) != X.sum(1)).sum()),
                 "机型不同的站点数": int((np.abs(rg["X"] - X).sum(1) > 0).sum())})
form = pd.DataFrame(form)
form.round(4).to_csv(os.path.join(RES, "q3_eff_form.csv"), index=False, encoding="utf-8-sig")
eff_form = {"gamma取值": form["gamma"].tolist(), "最优台数": form["最优台数"].tolist(),
            "台数不同的站点数_最大": int(form["台数不同的站点数"].max()),
            "机型不同的站点数_最大": int(form["机型不同的站点数"].max()),
            "后悔值_最大": round(float(form["后悔值"].max()), 2), "后悔值占比_最大": round(float(form["后悔值占比"].max()), 5),
            "准入组合适配分范围": [float(oc.FIT.values[oc.ADMIT].min()), float(oc.FIT.values[oc.ADMIT].max())]}

# ---------- 8. 片区集中度：推荐方案的台数与全周期成本在八个片区之间的分布 ----------
evN = oc.evaluate_x(inst, X)
zone = pd.DataFrame({"片区": S["区域"].values, "站点数": 1, "台数": X.sum(1), "全周期成本": evN["cost_i"],
                     "任务量": inst["D"], "人工成本": inst["L"]}).groupby("片区").sum()
share = zone / zone.sum()
zone["成本份额"], zone["任务量份额"], zone["人工成本份额"] = share["全周期成本"], share["任务量"], share["人工成本"]
zone.round(4).to_csv(os.path.join(RES, "q3_zone_summary.csv"), encoding="utf-8-sig")
hhi = lambda v: float((v ** 2).sum())
zone_out = {"片区数": int(len(zone)), "成本份额_最小": [zone["成本份额"].idxmin(), round(float(zone["成本份额"].min()), 4)],
            "成本份额_最大": [zone["成本份额"].idxmax(), round(float(zone["成本份额"].max()), 4)],
            "成本份额HHI": round(hhi(zone["成本份额"]), 4), "均匀分布HHI": round(1 / len(zone), 4),
            "前三片区成本份额": round(float(zone["成本份额"].nlargest(3).sum()), 4),
            "成本份额与人工成本份额的相关系数": round(float(np.corrcoef(zone["成本份额"], zone["人工成本份额"])[0, 1]), 3)}

out = {"短名单检验": short, "供应安全": supply, "资金上界": fund, "服务时段分布": shift, "无约束方案空间_log10": round(free_log10, 2),
       "替代效率折算形式": eff_form, "片区集中度": zone_out}
save_json(out, "q3_extra.json")
print(json.dumps(out, ensure_ascii=False, indent=1))
print(sc.round(2).to_string()); print(vend.round(3).to_string()); print(form.round(3).to_string())
