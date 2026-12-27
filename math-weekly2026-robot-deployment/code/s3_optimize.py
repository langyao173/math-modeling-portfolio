# -*- coding: utf-8 -*-
"""问题三：四目标整数规划的求解。
精确层：整数规划锚点（三种写法互证）、按场景分块的动态规划给出 (f1, f2, f4) 的精确 Pareto 前沿。
进化层：配置编码 NSGA-III 求四目标前沿；与四种环境选择机制对比并做消融。
认证层：对合并前沿的每个解做 Pareto 效率检验，给出最优性证书。
决策层：代表性折中方案与推荐方案（按偏好选方案见 s3_preference.py）。"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import mannwhitneyu

import model_base as mb
import nsga_core as nc
from common import RES, SCENES, SEED, save_json
from exact_core import Certifier, SceneTables
from opt_core import (ANNUITY, NG, NS, ConfigModel, ExactModel, P, S, build_instance, choice_to_x, evaluate_x,
                      reach_bound, station_configs)

t0 = time.time()
inst = build_instance()
cfgs = station_configs(inst)                     # 非支配配置
cfgs_all = station_configs(inst, keep_all=True)  # 全部配置
cfgs_sorted = [sorted(c, key=lambda v: v["cost"]) for c in cfgs_all]             # 全部配置按成本升序（消融用）
enc, enc_all = nc.Encoded(inst, cfgs), nc.Encoded(inst, cfgs_sorted)
C, CA, MX = ConfigModel(inst, cfgs), ConfigModel(inst, cfgs_all), ExactModel(inst)
ST = SceneTables(enc)
ub_g, floor_g, _ = reach_bound(inst)
# 剪枝是否改变场景覆盖率：逐一核对被剔除的配置是否被一个“覆盖量相同”的保留配置支配
n_removed = n_same_cover = 0
for i in range(NS):
    for c in cfgs_all[i]:
        if any(abs(c["cost"] - k["cost"]) < 1e-9 and abs(c["cover"] - k["cover"]) < 1e-9 and abs(c["qcover"] - k["qcover"]) < 1e-9
               for k in cfgs[i]):
            continue
        n_removed += 1
        n_same_cover += any(abs(k["cover"] - c["cover"]) < 1e-9 and k["cost"] <= c["cost"] + 1e-9
                            and k["qcover"] >= c["qcover"] - 1e-9 for k in cfgs[i])
assert n_removed == n_same_cover          # 成立时，剪枝不改变任何场景的覆盖率，对基尼系数 f3 同样精确
KEYS = ("f1", "f2", "f3", "f4", "units", "sites", "cov_all", "labor_raw", "labor_saved", "npv", "fit_mean")


def to_full(g):
    full = np.zeros(NS, dtype=int); full[enc.act] = g
    return full


def lex(model, first, tol=1e-6):
    """先最大化 first，再在其最优值上最小化成本。"""
    b = model.solve(-first)
    v = np.zeros(model.nv)
    for n, (i, k) in enumerate(model.idx):
        if b["choice"][i] == k:
            v[n] = 1.0
    return model.solve(model.c_cost, extra=[(first, float(first @ v) - tol, np.inf)])


# =====================================================================
# 1. 精确层
# =====================================================================
A0 = C.solve(C.c_cost)                    # 成本最省（满足覆盖下限）
B0 = lex(C, C.c_f1)                       # 有效替代人力最大，其次成本最省
H0 = lex(C, C.c_f4)                       # 危险度加权覆盖率最大，其次成本最省
N0 = C.solve(-C.c_npv)                    # 净现值最大
cross = {}
for tag, vec in [("成本最省", "c_cost"), ("净现值最大", "c_npv")]:
    sgn = 1.0 if tag == "成本最省" else -1.0
    vals = []
    for m in (MX, C, CA):
        r = m.solve(sgn * getattr(m, vec))
        vals.append(r["f2"] if tag == "成本最省" else r["npv"])
    cross[tag] = {"x_ij整数规划": vals[0], "非支配配置0-1规划": vals[1], "全配置0-1规划": vals[2]}

# 1.1 三个可加目标的精确前沿（场景分块动态规划）
t1 = time.time()
G3, n_label, n_merge = ST.exact_front()
F3, C3, CG3 = enc.evaluate(G3)
assert (C3 <= 1e-9).all()
t_dp = time.time() - t1
# 1.2 用整数规划逐点复核：给定 f1、f4 的下界，最小成本应等于该点成本
rng = np.random.default_rng(SEED)
chk_idx = rng.choice(len(G3), size=60, replace=False)
chk_gap = []
for k in chk_idx:
    r = C.solve(C.c_cost, extra=[(C.c_f1, -F3[k, 0] - 1e-7, np.inf), (C.c_f4, -F3[k, 3] - 1e-9, np.inf)])
    chk_gap.append(abs(r["f2"] - F3[k, 1]))
assert max(chk_gap) < 1e-4, max(chk_gap)
# 1.3 成本—有效替代人力的精确双目标前沿（三目标前沿在该平面上的非支配子集）
o = np.lexsort((F3[:, 0], F3[:, 1])); best = np.inf; keep2 = []
for i in o:
    if F3[i, 0] < best - 1e-9:
        best = F3[i, 0]; keep2.append(i)
keep2 = np.array(keep2)
sav3 = np.array([(enc.qcover[enc.rows, g] * inst["L"][enc.act] / inst["D"][enc.act]).sum() for g in G3])
ex = pd.DataFrame({"f1": -F3[keep2, 0], "f2": F3[keep2, 1], "f3": F3[keep2, 2], "f4": -F3[keep2, 3],
                   "npv": sav3[keep2] * ANNUITY - F3[keep2, 1]}).sort_values("f2").reset_index(drop=True)
ex.round(6).to_csv(f"{RES}/q3_exact_front_f1f2.csv", index=False)
pd.DataFrame({"f1": -F3[:, 0], "f2": F3[:, 1], "f3": F3[:, 2], "f4": -F3[:, 3], "npv": sav3 * ANNUITY - F3[:, 1]}
             ).round(6).to_csv(f"{RES}/q3_exact_front3.csv", index=False)

# 1.4 基尼系数的精确最小值（分式规划，Dinkelbach 迭代）
pairs = [(a, b) for a in range(NG) for b in range(a + 1, NG)]
nvg = C.nv + len(pairs)
Ag = np.zeros((C.A.shape[0] + 2 * len(pairs), nvg)); Ag[:C.A.shape[0], :C.nv] = C.A
for p, (a, b) in enumerate(pairs):
    r0 = C.A.shape[0] + 2 * p
    Ag[r0, :C.nv] = C.scene_rows[a] - C.scene_rows[b]; Ag[r0, C.nv + p] = -1.0
    Ag[r0 + 1, :C.nv] = C.scene_rows[b] - C.scene_rows[a]; Ag[r0 + 1, C.nv + p] = -1.0
log_ = np.r_[C.lo, np.full(2 * len(pairs), -np.inf)]; hig_ = np.r_[C.hi, np.zeros(2 * len(pairs))]
num = np.r_[np.zeros(C.nv), np.ones(len(pairs))]; den = np.r_[NG * sum(C.scene_rows), np.zeros(len(pairs))]
lam, gini_iter = 0.03, 0
for gini_iter in range(1, 30):
    r = milp(num - lam * den, constraints=LinearConstraint(Ag, log_, hig_), integrality=np.r_[np.ones(C.nv), np.zeros(len(pairs))],
             bounds=Bounds(np.zeros(nvg), np.r_[np.ones(C.nv), np.full(len(pairs), 2.0)]), options={"mip_rel_gap": 0.0})
    new = float(num @ r.x) / float(den @ r.x)
    if abs(new - lam) < 1e-10:
        break
    lam = new
gini_min = lam
ch = np.zeros(NS, dtype=int)
for v, (i, k) in zip(r.x[:C.nv], C.idx):
    if v > 0.5:
        ch[i] = k
E0 = evaluate_x(inst, choice_to_x(cfgs, ch))
print("exact layer: anchors, tri-objective front %d pts (%.2fs), MILP spot-check max gap %.1e, min Gini %.5f, t=%.0fs"
      % (len(G3), t_dp, max(chk_gap), gini_min, time.time() - t0), flush=True)

lo = np.array([-B0["f1"], A0["f2"], 0.0, -H0["f4"]])
hi = np.array([-180.0, 4800.0, 0.06, -0.85])

# ---------- 评价指标 ----------
HV4 = HV(ref_point=np.full(4, 1.1))
E3 = F3[:, [0, 1, 3]]
e_lo, e_hi = E3.min(0), E3.max(0)
n3 = lambda F: (F[:, [0, 1, 3]] - e_lo) / (e_hi - e_lo)
HV3 = HV(ref_point=np.full(3, 1.1))
hv3_exact = float(HV3(n3(F3)))
IGD = IGDPlus(n3(F3))


def metrics(F):
    """档案解集的四项指标：四目标超体积、三目标超体积占精确值之比、IGD+、命中的精确前沿点数。"""
    if len(F) == 0:
        return {"HV4": 0.0, "HV3比": 0.0, "IGD+": np.nan, "命中": 0}
    Pn = n3(F)
    hit = int(((Pn[None, :, :] <= n3(F3)[:, None, :] + 1e-9).all(2)).any(1).sum())
    return {"HV4": float(HV4((F - lo) / (hi - lo))), "HV3比": float(HV3(Pn)) / hv3_exact, "IGD+": float(IGD(Pn)), "命中": hit}


# =====================================================================
# 2. 进化层：主算法、四种环境选择机制与消融
# =====================================================================
SEEDS = [SEED + k for k in range(10)]
N_GEN, POP = 200, 120
MAIN = "本文算法"
VARIANTS = {                                                  # 除注明者外，编码、交叉、变异、修复、档案均与本文算法相同
    MAIN: dict(algo="nsga3"),
    "NSGA-II": dict(algo="nsga2"),
    "SPEA2": dict(algo="spea2"),
    "RVEA": dict(algo="rvea"),
    "MOEA/D": dict(algo="moead"),
    "随机重置变异": dict(algo="nsga3", ordered=False),
    "去掉下限修复": dict(algo="nsga3", repair=False),
    "不剪枝": dict(algo="nsga3", unpruned=True),
    "朴素编码": dict(algo="nsga3", ordered=False, repair=False, unpruned=True),
}
KIND = {MAIN: "本文", "NSGA-II": "选择机制", "SPEA2": "选择机制", "RVEA": "选择机制", "MOEA/D": "选择机制"}
runs, hv_hist, feas_hist, arch = [], {}, {}, {}
for name, kw in VARIANTS.items():
    kw = dict(kw)
    e = enc_all if kw.pop("unpruned", False) else enc
    hs, fs, Xs = [], [], []
    for sd in SEEDS:
        t1 = time.time()
        out = nc.run(e, sd, lo, hi, n_gen=N_GEN, pop=POP, **kw)
        runs.append({"算法": name, "种子": sd, **metrics(out["F"]), "档案规模": len(out["F"]), "耗时": time.time() - t1})
        if name == MAIN:                                      # 同一批运行里只看末代种群，即“不设外部档案”
            runs.append({"算法": "不设外部档案", "种子": sd, **metrics(out["popF"]), "档案规模": len(out["popF"]),
                         "耗时": runs[-1]["耗时"]})
        hs.append(out["hv"]); fs.append(out["feas"]); Xs.append(out["X"])
    hv_hist[name], feas_hist[name], arch[name] = np.array(hs), np.array(fs), Xs
    d = pd.DataFrame([r for r in runs if r["算法"] == name])
    print("%-10s HV4 %.4f  HV3比 %.4f  IGD+ %.5f  命中 %6.1f  %.1fs/run" % (
        name, d["HV4"].mean(), d["HV3比"].mean(), d["IGD+"].mean(), d["命中"].mean(), d["耗时"].mean()), flush=True)
runs = pd.DataFrame(runs)
runs.round(6).to_csv(f"{RES}/q3_bench_runs.csv", index=False, encoding="utf-8-sig")
main_runs = runs[runs["算法"] == MAIN]
rows = []
for name in [MAIN, "NSGA-II", "SPEA2", "RVEA", "MOEA/D", "不设外部档案", "随机重置变异", "去掉下限修复", "不剪枝", "朴素编码"]:
    d = runs[runs["算法"] == name]
    row = {"算法": name, "类别": KIND.get(name, "消融")}
    for c in ["HV4", "HV3比", "IGD+", "命中", "档案规模", "耗时"]:
        row[c + "_均值"] = d[c].mean(); row[c + "_标准差"] = d[c].std(ddof=0)
    row["命中率"] = d["命中"].mean() / len(G3)
    if name in hv_hist:
        row["第20代种群HV"] = hv_hist[name][:, 19].mean(); row["第20代可行比例"] = feas_hist[name][:, 19].mean()
    for c in ["HV4", "HV3比", "IGD+", "命中"]:                 # 与本文算法的秩和检验（双侧）
        row["p_" + c] = np.nan if name == MAIN else float(mannwhitneyu(main_runs[c], d[c], alternative="two-sided").pvalue)
    rows.append(row)
bench = pd.DataFrame(rows)
bench.round(6).to_csv(f"{RES}/q3_algo_compare.csv", index=False, encoding="utf-8-sig")
hv_df = pd.DataFrame({f"{k}|mean": v.mean(0) for k, v in hv_hist.items()} | {f"{k}|std": v.std(0) for k, v in hv_hist.items()})
hv_df.index = np.arange(1, N_GEN + 1)
hv_df.round(6).to_csv(f"{RES}/q3_hv_history.csv", index_label="代", encoding="utf-8-sig")
print(bench[["算法", "HV4_均值", "HV3比_均值", "IGD+_均值", "命中_均值", "命中率", "p_HV4", "p_HV3比", "p_IGD+", "p_命中", "耗时_均值"]].round(4).to_string(), flush=True)

# =====================================================================
# 3. 合并前沿与逐解认证
# =====================================================================
def on_exact(F):
    """目标向量是否落在三目标精确前沿上（逐点比对）。"""
    Pn, En = n3(F), n3(F3)
    return (np.abs(Pn[:, None, :] - En[None, :, :]) <= 1e-9).all(2).any(1)


Xe = np.vstack(arch[MAIN]); Xe = Xe[np.unique(Xe, axis=0, return_index=True)[1]]
Fe = enc.evaluate(Xe)[0]
nd = nc.nondominated(Fe); Xe, Fe = Xe[nd], Fe[nd]
ea_metrics = metrics(Fe)                                      # 主算法十次运行合并档案
Xu = np.vstack([G3, Xe])
Xu = Xu[np.unique(Xu, axis=0, return_index=True)[1]]
Fu = enc.evaluate(Xu)[0]
_, u = np.unique(np.round(Fu, 6), axis=0, return_index=True)
Xu, Fu = Xu[u], Fu[u]
nd = nc.nondominated(Fu); Xu, Fu = Xu[nd], Fu[nd]
cand = [evaluate_x(inst, choice_to_x(cfgs, to_full(g))) for g in Xu] + [A0, B0, H0, N0, E0]   # 整数规划锚点一并送检
Fc = np.array([[-c["f1"], c["f2"], c["f3"], -c["f4"]] for c in cand])
is3 = on_exact(Fc)
hv_before = float(HV4((Fc - lo) / (hi - lo)))
SCALE = [B0["f1"] - A0["f1"], B0["f2"] - A0["f2"], NG * ub_g.sum() * (0.045 - gini_min), H0["f4"] - A0["f4"]]
NW = max(1, min(8, os.cpu_count() or 1))                      # 检验规划相互独立，按线程并行（求解器在求解期间释放解释器锁）


def cert_chunk(chunk):
    c = Certifier(C, SCALE)                                   # 每个线程各用一份约束矩阵
    return [c.certify(v) for v in chunk], c.n_solved


t1 = time.time()
with ThreadPoolExecutor(NW) as pool:
    parts = list(pool.map(cert_chunk, [cand[w::NW] for w in range(NW)]))
sols, n_rep = [None] * len(cand), np.zeros(len(cand), dtype=int)
for w, (lst, _) in enumerate(parts):
    for m, (v, r) in enumerate(lst):
        sols[w + NW * m], n_rep[w + NW * m] = v, r
n_solved = int(sum(p[1] for p in parts))
t_cert = time.time() - t1
drop = np.array([[cand[k]["f2"] - sols[k]["f2"], sols[k]["f1"] - cand[k]["f1"], cand[k]["f3"] - sols[k]["f3"],
                  sols[k]["f4"] - cand[k]["f4"]] for k in np.where(n_rep > 0)[0]]).reshape(-1, 4)
cert_stat = {"送检解数": int(len(cand)), "直接通过": int((n_rep == 0).sum()), "被替换": int((n_rep > 0).sum()),
             "三目标精确前沿上的送检解数": int(is3.sum()), "其中被替换": int((is3 & (n_rep > 0)).sum()),
             "前沿之外的送检解数": int((~is3).sum()), "其中直接通过": int((~is3 & (n_rep == 0)).sum()),
             "前沿之外的解直接通过比例": float((~is3 & (n_rep == 0)).sum() / max((~is3).sum(), 1)),
             "被替换解的最大成本降幅": float(drop[:, 0].max()) if len(drop) else 0.0,
             "被替换解的最大f1增幅": float(drop[:, 1].max()) if len(drop) else 0.0,
             "被替换解的最大基尼降幅": float(drop[:, 2].max()) if len(drop) else 0.0,
             "检验规划求解次数": n_solved, "线程数": NW, "耗时_秒": round(t_cert, 1)}
Fp = np.array([[-v["f1"], v["f2"], v["f3"], -v["f4"]] for v in sols])
_, u = np.unique(np.round(Fp, 6), axis=0, return_index=True)
sols = [sols[i] for i in u]; Fp = Fp[u]
nd = nc.nondominated(Fp)
sols = [sols[i] for i in nd]; Fp = Fp[nd]
order = np.argsort(Fp[:, 1])
sols = [sols[i] for i in order]; Fp = Fp[order]
on3 = on_exact(Fp)
hv_final = float(HV4((Fp - lo) / (hi - lo)))
print("certification: %s" % cert_stat, flush=True)
print("final front: EA %d (hits %d/%d) + exact %d -> %d certified solutions (%d on the tri-objective front), HV4 %.4f -> %.4f, t=%.0fs"
      % (len(Xe), ea_metrics["命中"], len(G3), len(G3), len(sols), int(on3.sum()), hv_before, hv_final, time.time() - t0), flush=True)

front = pd.DataFrame({"f1_有效替代人力": -Fp[:, 0], "f2_全周期成本": Fp[:, 1], "f3_基尼系数": Fp[:, 2],
                      "f4_危险度加权覆盖": -Fp[:, 3], "任务覆盖率": [s_["cov_all"] for s_ in sols],
                      "替代人力_未折算": [s_["labor_raw"] for s_ in sols], "年节约人工成本": [s_["labor_saved"] for s_ in sols],
                      "净现值": [s_["npv"] for s_ in sols], "台数": [s_["units"] for s_ in sols],
                      "平均适配分": [s_["fit_mean"] for s_ in sols], "在三目标精确前沿上": on3})
for g, nm in enumerate(SCENES):
    front[f"覆盖率_{nm}"] = [s_["cg"][g] for s_ in sols]
front.round(6).to_csv(f"{RES}/q3_pareto_front.csv", index_label="编号", encoding="utf-8-sig")
np.save(f"{RES}/q3_pareto_X.npy", np.array([s_["X"] for s_ in sols], dtype=np.int8))
corr = front[["f1_有效替代人力", "f2_全周期成本", "f3_基尼系数", "f4_危险度加权覆盖"]].corr(method="spearman")
corr.round(4).to_csv(f"{RES}/q3_objective_corr.csv", encoding="utf-8-sig")

# =====================================================================
# 4. 代表性折中方案与推荐方案
# =====================================================================
i_A = int(np.argmin(Fp[:, 1]))
i_B = int(np.lexsort((Fp[:, 1], Fp[:, 0]))[0])
i_N = int(np.argmax(front["净现值"].values))
# 拐点：成本—有效替代人力投影上，归一化后离“成本最省—效益最大”连线最远的前沿点
z = np.column_stack([(Fp[:, 1] - Fp[:, 1].min()) / np.ptp(Fp[:, 1]), (-Fp[:, 0] - (-Fp[:, 0]).min()) / np.ptp(Fp[:, 0])])
pa, pb = z[i_A], z[i_B]
signed = ((pb[0] - pa[0]) * (z[:, 1] - pa[1]) - (pb[1] - pa[1]) * (z[:, 0] - pa[0])) / np.linalg.norm(pb - pa)
i_K = int(np.argmax(signed))
picks = {"A 成本最省": i_A, "K 拐点折中": i_K, "N 净现值最优": i_N, "B 效益最大": i_B}


def plan_row(nm, k):
    d = sols[k]
    return {"方案": nm, "前沿编号": k, "有效替代人力": d["f1"], "替代人力_未折算": d["labor_raw"], "全周期成本": d["f2"],
            "基尼系数": d["f3"], "危险度加权覆盖": d["f4"], "任务覆盖率": d["cov_all"], "台数": d["units"],
            "站点数": d["sites"], "购置额": d["gross"], "补贴": d["subsidy"], "净购置": d["net"],
            "首年运维": d["om1"], "配套": d["site_fix"], "年节约人工成本": d["labor_saved"], "净现值": d["npv"],
            "平均适配分": d["fit_mean"], **{f"覆盖率_{g}": d["cg"][i] for i, g in enumerate(SCENES)}}


rep = pd.DataFrame([plan_row(nm, k) for nm, k in picks.items()])
rep.round(4).to_csv(f"{RES}/q3_representative.csv", index=False, encoding="utf-8-sig")

inc = []
seq = sorted(picks, key=lambda nm: sols[picks[nm]]["f2"])
for a, b in zip(seq[:-1], seq[1:]):
    da, db = sols[picks[a]], sols[picks[b]]
    dc = db["f2"] - da["f2"]; ds = (db["labor_saved"] - da["labor_saved"]) * ANNUITY
    inc.append({"从": a, "到": b, "增量成本": dc, "增量节约现值": ds, "增量效益成本比": ds / dc if dc > 0 else np.nan,
                "增量台数": db["units"] - da["units"]})
inc = pd.DataFrame(inc)
inc.round(4).to_csv(f"{RES}/q3_incremental.csv", index=False, encoding="utf-8-sig")

# 4.1 推荐方案对折现率与人力成本走势的稳健性
rob = []
for disc in [0.03, 0.04, 0.05, 0.06, 0.08]:
    for hold in [1.0, 1.17 / 1.08]:                       # 2029 年后人力成本持平 / 按 2028-2029 年增幅续涨
        lf = [1.0, 1.08, 1.17]
        for _ in range(mb.LIFE - 3):
            lf.append(lf[-1] * hold)
        ann = sum(f / (1 + disc) ** k for k, f in enumerate(lf, start=1))
        npv = front["年节约人工成本"].values * ann - front["f2_全周期成本"].values
        k = int(np.argmax(npv))
        rob.append({"折现率": disc, "2029后人力成本": "持平" if hold == 1.0 else "续涨", "年金系数": ann,
                    "最优前沿编号": k, "与推荐一致": k == i_N, "台数": sols[k]["units"], "任务覆盖率": sols[k]["cov_all"]})
rob = pd.DataFrame(rob)
rob.round(4).to_csv(f"{RES}/q3_npv_robust.csv", index=False, encoding="utf-8-sig")

# 4.2 推荐方案明细
d = sols[i_N]
rows = []
for i, s in enumerate(S.index):
    xs = {P.index[j]: int(d["X"][i, j]) for j in np.where(d["X"][i] > 0)[0]}
    rows.append({"站点": s, "站点名称": S.at[s, "站点名称"], "场景": S.at[s, "场景"], "区域": S.at[s, "区域"],
                 "危险等级": S.at[s, "危险等级"], "任务量": inst["D"][i], "台数上限": int(inst["U"][i]),
                 "配置": "＋".join(f"{P.at[r, '型号']}×{c}" for r, c in xs.items()) if xs else "—",
                 "产品编号": "＋".join(f"{r}×{c}" for r, c in xs.items()) if xs else "",
                 "适配分": "/".join(str(int(mb.F.at[s, r])) for r in xs) if xs else "",
                 "台数": int(d["X"][i].sum()), "有效产能": round(d["cap"][i], 1),
                 "覆盖率": round(d["cover"][i] / inst["D"][i], 4),
                 "产能裕度": round(d["cap"][i] / inst["D"][i], 2) if xs else 0.0,
                 "全周期成本": round(d["cost_i"][i], 1),
                 "有效替代人力": round(inst["Hm"][i] * d["qcover"][i] / inst["D"][i], 2),
                 "年节约人工成本": round(inst["L"][i] * d["qcover"][i] / inst["D"][i], 1)})
alloc = pd.DataFrame(rows)
alloc.to_csv(f"{RES}/q3_recommended_alloc.csv", index=False, encoding="utf-8-sig")
np.save(f"{RES}/q3_recommended_X.npy", d["X"])
for tag, k in picks.items():
    np.save(f"{RES}/q3_plan_{tag[0]}.npy", sols[k]["X"])
mf = pd.Series(d["X"].sum(0), index=P.index); mf = mf[mf > 0]
by_prod = pd.DataFrame({"型号": P.loc[mf.index, "型号"], "机型": P.loc[mf.index, "机型"], "厂商": P.loc[mf.index, "厂商"],
                        "单价": P.loc[mf.index, "单价"], "台数": mf})
by_prod.to_csv(f"{RES}/q3_recommended_products.csv", encoding="utf-8-sig")
share = by_prod.groupby("厂商")["台数"].sum() / mf.sum()
uc = mb.unit_cost()
om_pv = float((d["X"] * uc["运维现值"].values[None, :]).sum())
res_pv = float((d["X"] * uc["残值现值"].values[None, :]).sum())
en_pv = float(sum(mb.energy_pv(inst["sf"][i]) * d["X"][i].sum() for i in range(NS)))

main_hv = hv_hist[MAIN].mean(0)
b = bench.set_index("算法")
save_json({
    "搜索空间_log10": {"未剪枝": round(float(sum(np.log10(len(c)) for c in cfgs_all)), 2),
                   "剪枝后": round(float(sum(np.log10(len(c)) for c in cfgs)), 2)},
    "配置总数": {"未剪枝": int(sum(len(c) for c in cfgs_all)), "剪枝后": int(sum(len(c) for c in cfgs))},
    "剪枝核对": {"被剔除配置数": int(n_removed), "其中被覆盖量相同的保留配置支配": int(n_same_cover)},
    "年金现值系数": ANNUITY,
    "精确锚点": {"A0": {k: A0[k] for k in KEYS}, "B0": {k: B0[k] for k in KEYS}, "H0": {k: H0[k] for k in KEYS},
             "N0": {k: N0[k] for k in KEYS}, "E0_基尼最小": {k: E0[k] for k in KEYS}},
    "三种建模口径最优值": cross,
    "可达覆盖率上限": dict(zip(SCENES, ub_g.round(4))), "修正覆盖率下限": dict(zip(SCENES, floor_g.round(4))),
    "精确层": {"三目标精确前沿点数": int(len(G3)), "各场景组合数": [int(len(t["cost"])) for t in ST.tab],
            "各场景满足下限的组合数": [int(t["ok"].sum()) for t in ST.tab], "各场景标号数": n_label, "逐步合并后的前沿规模": n_merge,
            "动态规划耗时_秒": round(t_dp, 3), "整数规划复核点数": int(len(chk_idx)), "复核最大成本偏差": float(max(chk_gap)),
            "成本—人力双目标前沿点数": int(len(ex)), "基尼系数精确最小值": float(gini_min), "基尼最小解的场景覆盖率": dict(zip(SCENES, np.round(E0["cg"], 4))),
            "基尼最小时各场景均取可达上限": bool(np.allclose(E0["cg"], ub_g, atol=1e-6)),
            "三目标精确前沿超体积": hv3_exact},
    "参数": {"种群": POP, "代数": N_GEN, "独立运行": len(SEEDS), "参考方向": 120, "主算法": MAIN},
    "基准对比": bench.round(6).set_index("算法").to_dict(orient="index"),
    "收敛": {"首代超体积": float(main_hv[0]), "第10代": float(main_hv[9]), "第50代": float(main_hv[49]), "末代": float(main_hv[-1]),
           "达到末代99.5%的代数": int(np.argmax(main_hv >= 0.995 * main_hv[-1]) + 1)},
    "合并与认证": {"进化层十次合并档案规模": int(len(Xe)), "进化层合并档案命中精确前沿点数": int(ea_metrics["命中"]),
              "进化层合并档案命中率": ea_metrics["命中"] / len(G3), "进化层合并档案HV3比": ea_metrics["HV3比"],
              "进化层合并档案IGD+": ea_metrics["IGD+"], "进化层合并档案HV4": ea_metrics["HV4"],
              **cert_stat,
              "认证前超体积": hv_before, "认证后超体积": hv_final,
              "最终规模": int(len(sols)), "落在三目标精确前沿上的解数": int(on3.sum()),
              "不在三目标精确前沿上的解数": int((~on3).sum())},
    "目标间Spearman相关": corr.round(4).to_dict(),
    "前沿范围": {c: [float(front[c].min()), float(front[c].max())] for c in front.columns[:5]},
    "代表方案前沿编号": picks,
    "推荐方案等于精确净现值最优": bool(abs(sols[i_N]["npv"] - N0["npv"]) < 1e-6),
    "净现值稳健性_选中推荐的情形数": int(rob["与推荐一致"].sum()), "净现值稳健性_情形总数": int(len(rob)),
    "推荐方案": {"台数": d["units"], "站点数": d["sites"], "购置额": d["gross"], "补贴": d["subsidy"], "净购置": d["net"],
             "首年运维": d["om1"], "配套": d["site_fix"], "充电桩": d["piles"], "运维现值": om_pv, "残值现值": res_pv,
             "能耗现值": en_pv, "全周期成本": d["f2"], "有效替代人力": d["f1"], "替代人力_未折算": d["labor_raw"],
             "任务覆盖率": d["cov_all"], "年节约人工成本": d["labor_saved"], "净现值": d["npv"],
             "效益成本比": d["labor_saved"] * ANNUITY / d["f2"],
             "静态回收期_年": (d["net"] + d["site_fix"]) / (d["labor_saved"] - d["om1"]),
             "基尼系数": d["f3"], "危险度加权覆盖": d["f4"], "平均适配分": d["fit_mean"],
             "场景覆盖率": dict(zip(SCENES, np.round(d["cg"], 4))),
             "厂商份额": share.round(4).to_dict(), "最大厂商份额": float(share.max()),
             "机型台数": by_prod.groupby("机型")["台数"].sum().to_dict(),
             "首年资金占用": d["net"] + d["site_fix"] + d["om1"],
             "首年资金占用占总额比": (d["net"] + d["site_fix"] + d["om1"]) / mb.BUDGET,
             "未满覆盖站点": {S.index[i]: round(float(d["cover"][i] / inst["D"][i]), 4) for i in range(NS)
                        if 0 < d["cover"][i] < inst["D"][i] - 1e-9}},
    "耗时_秒": round(time.time() - t0, 1),
}, "q3_summary.json")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(rep.round(3).T.to_string()); print(inc.round(3).to_string())
print(rob.round(3).to_string()); print(corr.round(3).to_string())
print(alloc[["站点", "场景", "任务量", "配置", "适配分", "有效产能", "覆盖率", "全周期成本"]].to_string())
print(by_prod.to_string()); print(share.round(3).to_dict())
print("total %.0fs" % (time.time() - t0))
