# -*- coding: utf-8 -*-
"""问题四（上）：单价、技术降价、补贴退坡、任务量四类扰动下推荐方案的灵敏度与稳定域；
六个不确定参数的 Sobol 全局灵敏度指数；联合随机情景下沿用推荐方案的后悔值分布。"""
import math

import numpy as np
import pandas as pd
from scipy.stats import qmc, spearmanr

import model_base as mb
from common import RES, SEED, save_json
from opt_core import NS, SWAP, ConfigModel, P, S, build_instance, evaluate_x, station_configs

X0 = np.load(f"{RES}/q3_recommended_X.npy")          # 推荐方案 N
base_inst = build_instance()
base = evaluate_x(base_inst, X0)


def reopt(**kw):
    """在给定情景下重新求净现值最优方案（精确 0-1 规划）。"""
    inst = build_instance(**kw)
    cf = station_configs(inst)
    sol = ConfigModel(inst, cf).solve(-ConfigModel(inst, cf).c_npv)
    return inst, sol


def row(tag, level, **kw):
    inst, opt = reopt(**kw)
    fix = evaluate_x(inst, X0)                        # 原方案不动，放到新情景下
    changed = int((np.abs(opt["X"] - X0).sum(1) > 0).sum())
    return {"因素": tag, "水平": level,
            "重优化_台数": opt["units"], "重优化_全周期成本": opt["f2"], "重优化_净现值": opt["npv"],
            "重优化_覆盖率": opt["cov_all"], "重优化_有效替代人力": opt["f1"], "重优化_净购置": opt["net"],
            "配置变化站点数": changed, "配置不变站点占比": 1 - changed / 34,
            "原方案_全周期成本": fix["f2"], "原方案_净现值": fix["npv"], "原方案_覆盖率": fix["cov_all"],
            "原方案_有效替代人力": fix["f1"], "原方案_净购置": fix["net"],
            "后悔值": opt["npv"] - fix["npv"],
            "成本变化率": fix["f2"] / base["f2"] - 1, "净现值变化率": fix["npv"] / base["npv"] - 1}


rows = [row("基准", "—")]
for s in [0.85, 0.90, 0.95, 1.05, 1.10, 1.15]:
    rows.append(row("单价", f"{s - 1:+.0%}", price_scale=s))
for y in [2028, 2029]:
    rows.append(row("采购年份(降价与退坡叠加)", str(y), year=y))
for s, lab in [(0.88, "2028 系数 0.88"), (0.80, "2029 系数 0.80"), (0.75, "2030 系数 0.75")]:
    rows.append(row("技术降价(补贴保持 30%)", lab, price_scale=s))
for r in [0.25, 0.15, 0.0]:
    rows.append(row("补贴比例(单价不变)", f"{r:.0%}", sub_rate=r))
rows.append(row("补贴上限", "取消 25 万封顶", sub_cap=1e9))
for s in [0.80, 0.90, 1.10, 1.20]:
    rows.append(row("任务量", f"{s - 1:+.0%}", demand_scale=s))
rows.append(row("班次折算口径", "仅 24 h 站点按双班", shift_mode="binary"))
sens = pd.DataFrame(rows)
sens.round(4).to_csv(f"{RES}/q4_sensitivity.csv", index=False, encoding="utf-8-sig")

# ---------- 稳定域：单因素细扫，找出推荐方案保持最优的区间 ----------
def scan(kind, grid):
    out = []
    for v in grid:
        kw = {"price_scale": v} if kind == "price" else {"demand_scale": v}
        inst, opt = reopt(**kw)
        fix = evaluate_x(inst, X0)
        out.append({"因素": kind, "取值": v, "方案不变": bool(np.array_equal(opt["X"], X0)),
                    "变化站点数": int((np.abs(opt["X"] - X0).sum(1) > 0).sum()),
                    "重优化_台数": opt["units"], "重优化_净现值": opt["npv"], "重优化_全周期成本": opt["f2"],
                    "重优化_覆盖率": opt["cov_all"], "原方案_净现值": fix["npv"], "原方案_覆盖率": fix["cov_all"],
                    "原方案_全周期成本": fix["f2"]})
    return pd.DataFrame(out)


sp = scan("price", np.round(np.arange(0.60, 1.501, 0.01), 2))
sd = scan("demand", np.round(np.arange(0.60, 1.501, 0.01), 2))
pd.concat([sp, sd]).round(4).to_csv(f"{RES}/q4_scan.csv", index=False, encoding="utf-8-sig")


def stable_interval(df):
    ok = df[df["方案不变"]]["取值"].values
    # 取包含 1.00 的连续区间
    lo = hi = 1.0
    vals = set(np.round(ok, 2))
    while round(lo - 0.01, 2) in vals:
        lo = round(lo - 0.01, 2)
    while round(hi + 0.01, 2) in vals:
        hi = round(hi + 0.01, 2)
    return [lo, hi]


# ---------- 任务量 +20% 时逐站情况（原方案不动） ----------
inst_hi = build_instance(demand_scale=1.2)
fix_hi = evaluate_x(inst_hi, X0)
_, opt_hi = reopt(demand_scale=1.2)
st = pd.DataFrame({"站点": S.index, "场景": S["场景"].values, "任务量_基准": base_inst["D"], "任务量_+20%": inst_hi["D"],
                   "原方案产能": base["cap"], "原方案覆盖率_基准": base["cover"] / base_inst["D"],
                   "原方案覆盖率_+20%": fix_hi["cover"] / inst_hi["D"],
                   "重优化台数_+20%": opt_hi["X"].sum(1), "原方案台数": X0.sum(1),
                   "重优化覆盖率_+20%": opt_hi["cover"] / inst_hi["D"]})
st.round(4).to_csv(f"{RES}/q4_demand_up_station.csv", index=False, encoding="utf-8-sig")

# ---------- 逐产品逐年净购置价 ----------
adm = P.index[mb.admit_matrix().values.any(0)]
yr = pd.DataFrame({"型号": P.loc[adm, "型号"], "机型": P.loc[adm, "机型"], "单价": P.loc[adm, "单价"]})
for y in mb.YEARS:
    uc = mb.unit_cost(y)
    yr[f"{y}购置价"] = uc.loc[adm, "购置价"]; yr[f"{y}补贴"] = uc.loc[adm, "补贴"]; yr[f"{y}净购置"] = uc.loc[adm, "净购置"]
    yr[f"{y}实际补贴率"] = uc.loc[adm, "补贴"] / uc.loc[adm, "购置价"]
yr.round(3).to_csv(f"{RES}/q4_net_price_by_year.csv", encoding="utf-8-sig")

# ---------- Sobol 全局灵敏度：六个参数同时在各自区间内变动时，推荐方案净现值的方差分解 ----------
FACTORS = [("单价系数", 0.85, 1.15), ("任务量系数", 0.80, 1.20), ("补贴比例", 0.15, 0.30),
           ("产能折算系数", 0.83, 1.00), ("折现率", 0.03, 0.08), ("2029年后人力成本年增速", 0.0, 1.17 / 1.08 - 1)]
KF = len(FACTORS)
SITE = [(i, sorted(np.where(X0[i] > 0)[0], key=lambda j: -base_inst["eff"][i, j])) for i in range(NS) if X0[i].sum() > 0]
SF = base_inst["sf"]


def plan_npv(Z):
    """推荐方案在参数样本 Z(n, 6) 下的净现值、任务覆盖率与全周期成本（对样本向量化）。"""
    p, d, r, eta, disc, grow = Z.T
    n = len(Z)
    k = np.arange(1, mb.LIFE + 1)[:, None]
    dfac = 1.0 / (1.0 + disc[None, :]) ** k                                   # (6, n) 折现因子
    lab = np.vstack([np.full(n, 1.0), np.full(n, mb.LABOR_F[2028]), np.full(n, mb.LABOR_F[2029])] +
                    [mb.LABOR_F[2029] * (1 + grow) ** m for m in range(1, mb.LIFE - 2)])
    phi = (lab * dfac).sum(0)                                                 # 人工节约的年金现值系数
    saving, cover, cost = np.zeros(n), np.zeros(n), np.zeros(n)
    for i, js in SITE:
        Di = base_inst["D"][i] * d
        left = Di.copy(); q = np.zeros(n)
        n_reg = 0
        for j in js:
            x = int(X0[i, j])
            t = np.minimum(left, eta * SF[i] * P["产能"].values[j] * x)
            left -= t; q += t * base_inst["eff"][i, j]
            price = p * P["单价"].values[j]
            om = sum(P["年运维"].values[j] * mb.OM_GROW ** (y - 1) * ((1 - mb.WARR_CUT) if y <= P["质保"].values[j] else 1.0)
                     * dfac[y - 1] for y in range(1, mb.LIFE + 1))
            en = mb.KWH * SF[i] * 365 * mb.E_PRICE / 1e4 * dfac.sum(0)
            cost += x * (price - np.minimum(r * price, mb.SUB_CAP) + om - mb.RESID * price * dfac[-1] + en
                         + (mb.PILE_COST if SWAP[i, j] else 0.0))
            n_reg += 0 if SWAP[i, j] else x
        cost += mb.SITE_COST + mb.PILE_COST * math.ceil(n_reg / mb.PILE_RATIO)
        saving += base_inst["L"][i] * q / Di
        cover += Di - left
    return saving * phi - cost, cover / (base_inst["D"].sum() * d), cost


z0 = np.array([[1.0, 1.0, mb.SUB_R[2027], mb.ETA, mb.DISC, 0.0]])
assert abs(plan_npv(z0)[0][0] - base["npv"]) < 1e-6 and abs(plan_npv(z0)[2][0] - base["f2"]) < 1e-6
NB = 4096
u = qmc.Sobol(2 * KF, scramble=True, seed=SEED).random(NB)
lo_f, hi_f = np.array([f[1] for f in FACTORS]), np.array([f[2] for f in FACTORS])
ZA, ZB = lo_f + u[:, :KF] * (hi_f - lo_f), lo_f + u[:, KF:] * (hi_f - lo_f)
yA, yB = plan_npv(ZA)[0], plan_npv(ZB)[0]
yAB = []
for m in range(KF):
    Zm = ZA.copy(); Zm[:, m] = ZB[:, m]
    yAB.append(plan_npv(Zm)[0])
yAB = np.array(yAB)


def sobol_idx(rows):
    """一阶指数（Saltelli 2010 估计式）与全效应指数（Jansen 估计式）。输出先减去样本均值以降低估计方差。"""
    a, b, ab = yA[rows], yB[rows], yAB[:, rows]
    mu = np.r_[a, b].mean()
    a, b, ab = a - mu, b - mu, ab - mu
    var = np.var(np.r_[a, b], ddof=1)
    return (b[None, :] * (ab - a[None, :])).mean(1) / var, ((a[None, :] - ab) ** 2).mean(1) / (2 * var)


S1, ST = sobol_idx(np.arange(NB))
rng = np.random.default_rng(SEED)
boot = np.array([np.r_[sobol_idx(rng.integers(0, NB, NB))] for _ in range(500)])
sob = pd.DataFrame({"参数": [f[0] for f in FACTORS], "下限": lo_f, "上限": hi_f, "一阶指数": S1, "全效应指数": ST,
                    "一阶_2.5%": np.percentile(boot[:, :KF], 2.5, axis=0), "一阶_97.5%": np.percentile(boot[:, :KF], 97.5, axis=0),
                    "全效应_2.5%": np.percentile(boot[:, KF:], 2.5, axis=0), "全效应_97.5%": np.percentile(boot[:, KF:], 97.5, axis=0)})
sob.round(5).to_csv(f"{RES}/q4_sobol.csv", index=False, encoding="utf-8-sig")
y_all = np.r_[yA, yB]
cov_all = np.r_[plan_npv(ZA)[1], plan_npv(ZB)[1]]

# ---------- 联合随机情景：单价、任务量、补贴比例、产能折算系数同时变动，逐情景重新优化 ----------
NMC = 256
um = qmc.Sobol(4, scramble=True, seed=SEED + 1).random(NMC)
ZM = lo_f[:4] + um * (hi_f[:4] - lo_f[:4])
mc = []
for p_, d_, r_, e_ in ZM:
    kw = dict(price_scale=float(p_), demand_scale=float(d_), sub_rate=float(r_), eta=float(e_))
    inst, opt = reopt(**kw)
    fix = evaluate_x(inst, X0)
    mc.append({"单价系数": p_, "任务量系数": d_, "补贴比例": r_, "产能折算系数": e_, "重优化_台数": opt["units"],
               "重优化_净现值": opt["npv"], "原方案_净现值": fix["npv"], "原方案_覆盖率": fix["cov_all"],
               "后悔值": opt["npv"] - fix["npv"], "变化站点数": int((np.abs(opt["X"] - X0).sum(1) > 0).sum())})
mc = pd.DataFrame(mc)
mc["后悔值占比"] = mc["后悔值"] / mc["重优化_净现值"]
mc["有效需求比"] = mc["任务量系数"] / (mc["产能折算系数"] / mb.ETA)            # 任务量相对单台有效产能的松紧
mc.round(5).to_csv(f"{RES}/q4_mc_regret.csv", index=False, encoding="utf-8-sig")

g = lambda f, l: sens[(sens["因素"] == f) & (sens["水平"] == l)].iloc[0]
save_json({
    "基准": {k: base[k] for k in ("f1", "f2", "npv", "cov_all", "units", "net")},
    "单价稳定区间": stable_interval(sp), "任务量稳定区间": stable_interval(sd),
    "单价±15%_原方案成本变化率": [float(g("单价", "-15%")["成本变化率"]), float(g("单价", "+15%")["成本变化率"])],
    "单价±15%_原方案净现值变化率": [float(g("单价", "-15%")["净现值变化率"]), float(g("单价", "+15%")["净现值变化率"])],
    "任务量±20%_原方案覆盖率": [float(g("任务量", "-20%")["原方案_覆盖率"]), float(g("任务量", "+20%")["原方案_覆盖率"])],
    "任务量±20%_重优化台数": [int(g("任务量", "-20%")["重优化_台数"]), int(g("任务量", "+20%")["重优化_台数"])],
    "任务量±20%_后悔值": [float(g("任务量", "-20%")["后悔值"]), float(g("任务量", "+20%")["后悔值"])],
    "任务量+20%_原方案未满覆盖站点": st[st["原方案覆盖率_+20%"] < 1 - 1e-9][["站点", "原方案覆盖率_+20%"]].round(4).values.tolist(),
    "Sobol": {"基础样本数": NB, "模型求值次数": NB * (KF + 2),
              "一阶指数": dict(zip(sob["参数"], sob["一阶指数"].round(4))), "全效应指数": dict(zip(sob["参数"], sob["全效应指数"].round(4))),
              "一阶指数之和": float(S1.sum()),
              "净现值_均值": float(y_all.mean()), "净现值_标准差": float(y_all.std(ddof=1)),
              "净现值_5%分位": float(np.percentile(y_all, 5)), "净现值_95%分位": float(np.percentile(y_all, 95)),
              "净现值_最小": float(y_all.min()), "净现值_最大": float(y_all.max()),
              "覆盖率_5%分位": float(np.percentile(cov_all, 5)), "覆盖率_最小": float(cov_all.min())},
    "随机情景": {"情景数": NMC, "方案完全不变的比例": float((mc["变化站点数"] == 0).mean()),
             "变化站点不超过2个的比例": float((mc["变化站点数"] <= 2).mean()), "变化站点数_最大": int(mc["变化站点数"].max()),
             "后悔值_中位数": float(mc["后悔值"].median()), "后悔值_均值": float(mc["后悔值"].mean()),
             "后悔值_95%分位": float(mc["后悔值"].quantile(0.95)), "后悔值_最大": float(mc["后悔值"].max()),
             "后悔值占比_95%分位": float(mc["后悔值占比"].quantile(0.95)), "后悔值占比_最大": float(mc["后悔值占比"].max()),
             "重优化台数范围": [int(mc["重优化_台数"].min()), int(mc["重优化_台数"].max())],
             "后悔值与有效需求比偏离1的程度的Spearman相关": float(spearmanr((mc["有效需求比"] - 1).abs(), mc["后悔值"])[0]),
             "后悔值与单价系数偏离1的程度的Spearman相关": float(spearmanr((mc["单价系数"] - 1).abs(), mc["后悔值"])[0]),
             "变化站点数与有效需求比偏离1的程度的Spearman相关": float(spearmanr((mc["有效需求比"] - 1).abs(), mc["变化站点数"])[0])},
}, "q4_sens_summary.json")

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
print(sens[["因素", "水平", "重优化_台数", "重优化_全周期成本", "重优化_净现值", "重优化_覆盖率", "配置变化站点数",
            "原方案_全周期成本", "原方案_净现值", "原方案_覆盖率", "后悔值", "成本变化率", "净现值变化率"]].round(3).to_string())
print(open(f"{RES}/q4_sens_summary.json", encoding="utf-8").read())
print(yr.round(2).to_string())
print(st[st["原方案覆盖率_+20%"] < 0.999].round(3).to_string())
print(sob.round(4).to_string()); print(mc.describe().round(3).to_string())
