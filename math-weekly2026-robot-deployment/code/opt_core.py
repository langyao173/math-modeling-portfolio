# -*- coding: utf-8 -*-
"""采购—分配优化的核心：算例构造、站点配置枚举、目标函数、精确求解（MILP）。"""
import itertools
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import model_base as mb
from common import SCENES

P, S, FIT = mb.P, mb.S, mb.F
ADMIT = mb.admit_matrix().values.astype(bool)
SWAP = mb.need_swap()
SCENE_ID = np.array([SCENES.index(g) for g in S["场景"]])
NG = len(SCENES)
NS, NP = len(S), len(P)
# 寿命期内人工成本节约的年金现值系数（2029 年以后人力成本系数保持 2029 年水平）
_LF = [mb.LABOR_F[2027], mb.LABOR_F[2028], mb.LABOR_F[2029]] + [mb.LABOR_F[2029]] * (mb.LIFE - 3)
ANNUITY = sum(f / (1 + mb.DISC) ** k for k, f in enumerate(_LF, start=1))


def build_instance(year=2027, price_scale=1.0, demand_scale=1.0, sub_rate=None, sub_cap=None,
                   shift_mode="prop", admit=None, cap_add=0, eta=None):
    """生成一个算例：需求、上限、有效产能、适配效率、单台成本分项、准入矩阵。"""
    uc = mb.unit_cost(year, price_scale, sub_rate, sub_cap)
    sf = mb.shift_factor().values if shift_mode == "prop" else np.where(S["时长"].values >= 24, 1.0, 0.5)
    kap = (mb.ETA if eta is None else eta) * np.outer(sf, P["产能"].values)
    epv = np.array([mb.energy_pv(v) for v in sf])
    lcc = uc["全周期"].values[None, :] + epv[:, None] + np.where(SWAP, mb.PILE_COST, 0.0)   # 需换电者独占一桩
    adm = ADMIT if admit is None else admit
    return {
        "D": S["任务量"].values * demand_scale, "U": S["台数上限"].values + cap_add,
        "Hm": S["可替代人力"].values.astype(float), "L": S["人工成本"].values.astype(float),
        "haz": S["危险级"].values.astype(float), "kap": kap, "lcc": lcc,
        "eff": np.where(adm, FIT.values / 100.0, 0.0),          # 适配分折算的替代效率
        "net": uc["净购置"].values, "gross": uc["购置价"].values, "sub": uc["补贴"].values,
        "om1": uc["首年运维"].values, "admit": adm, "sf": sf,
    }


def site_fixed(n_reg, n_any):
    """站点一次性配套：改造费 + 常规充电桩（每 3 台 1 桩，不足 3 台按 1 桩）。"""
    return (mb.SITE_COST if n_any > 0 else 0.0) + mb.PILE_COST * math.ceil(n_reg / mb.PILE_RATIO)


def serve(inst, i, x):
    """站点 i 按配置 x={产品下标: 台数} 投放后，任务优先派给适配分高的机型。
    返回 (覆盖任务量, 适配折算后的有效覆盖量, 投放产能)。"""
    left, cover, qcover, cap = inst["D"][i], 0.0, 0.0, 0.0
    for j in sorted(x, key=lambda j: -inst["eff"][i, j]):
        c = inst["kap"][i, j] * x[j]
        cap += c
        t = min(left, c)
        cover += t; qcover += t * inst["eff"][i, j]; left -= t
    return cover, qcover, cap


def station_configs(inst, keep_all=False):
    """枚举每个站点的全部可行配置（准入产品的多重集，台数不超过上限）。
    默认只保留在（成本↓, 覆盖量↑, 有效覆盖量↑）意义下非劣的配置，按成本升序排列，首项为空配置。"""
    out = []
    for i in range(NS):
        js = np.where(inst["admit"][i])[0]
        cfgs = [{"x": {}, "cost": 0.0, "cover": 0.0, "qcover": 0.0, "n": 0, "net": 0.0, "om1": 0.0, "gross": 0.0, "fix": 0.0}]
        for n in range(1, int(inst["U"][i]) + 1):
            for comb in itertools.combinations_with_replacement(js, n):
                x = {}
                for j in comb:
                    x[j] = x.get(j, 0) + 1
                cover, qcover, _ = serve(inst, i, x)
                n_reg = sum(c for j, c in x.items() if not SWAP[i, j])
                cost = sum(inst["lcc"][i, j] * c for j, c in x.items()) + site_fixed(n_reg, n)
                cfgs.append({"x": x, "cost": cost, "cover": cover, "qcover": qcover, "n": n,
                             "fix": site_fixed(n_reg, n) + mb.PILE_COST * (n - n_reg),
                             "net": sum(inst["net"][j] * c for j, c in x.items()),
                             "gross": sum(inst["gross"][j] * c for j, c in x.items()),
                             "om1": sum(inst["om1"][j] * c for j, c in x.items())})
        if not keep_all:
            cfgs.sort(key=lambda c: (c["cost"], -c["qcover"], -c["cover"]))
            eff = []
            for c in cfgs:                       # 成本升序扫描：被已保留配置在覆盖与有效覆盖上同时压制者剔除
                if not any(e["cover"] >= c["cover"] - 1e-9 and e["qcover"] >= c["qcover"] - 1e-9 for e in eff):
                    eff.append(c)
            cfgs = eff
        out.append(cfgs)
    return out


def objectives(inst, cover, qcover, cost):
    """由各站覆盖量、有效覆盖量与成本计算四个目标及场景覆盖率。"""
    D = inst["D"]
    cg = np.array([cover[SCENE_ID == g].sum() / D[SCENE_ID == g].sum() for g in range(NG)])
    f1 = float((inst["Hm"] * qcover / D).sum())                        # 有效替代人力（人）
    f2 = float(np.sum(cost))                                           # 全周期成本（万元）
    diff = np.abs(cg[:, None] - cg[None, :]).sum()
    f3 = float(diff / (2 * NG * cg.sum())) if cg.sum() > 0 else 1.0    # 场景覆盖率基尼系数
    f4 = float((inst["haz"] * cover).sum() / (inst["haz"] * D).sum())  # 危险度加权覆盖率
    return f1, f2, f3, f4, cg


def reach_bound(inst):
    """各场景可达覆盖率上限（由准入与台数上限决定）及据此修正的覆盖率下限。"""
    D = inst["D"]
    best = np.zeros(NS)
    for i in range(NS):
        js = np.where(inst["admit"][i])[0]
        if len(js):
            best[i] = min(D[i], inst["kap"][i, js].max() * inst["U"][i])
    ub = np.array([best[SCENE_ID == g].sum() / D[SCENE_ID == g].sum() for g in range(NG)])
    return ub, np.minimum(mb.COVER_MIN, ub - 1e-9), best


def evaluate_x(inst, X):
    """由整数分配矩阵 X(36x48) 计算全部指标。"""
    cover = np.zeros(NS); qcover = np.zeros(NS); cap = np.zeros(NS); cost = np.zeros(NS)
    piles = 0
    for i in range(NS):
        x = {j: int(X[i, j]) for j in np.where(X[i] > 0)[0]}
        if x:
            cover[i], qcover[i], cap[i] = serve(inst, i, x)
            n_reg = int(X[i][~SWAP[i]].sum())
            cost[i] = (inst["lcc"][i] * X[i]).sum() + site_fixed(n_reg, sum(x.values()))
            piles += int(X[i][SWAP[i]].sum()) + math.ceil(n_reg / mb.PILE_RATIO)
    f1, f2, f3, f4, cg = objectives(inst, cover, qcover, cost)
    saving = float((inst["L"] * qcover / inst["D"]).sum())             # 年节约人工成本（2027 年价）
    return {"X": X, "cover": cover, "qcover": qcover, "cap": cap, "cost_i": cost,
            "f1": f1, "f2": f2, "f3": f3, "f4": f4, "cg": cg,
            "units": int(X.sum()), "sites": int((X.sum(1) > 0).sum()),
            "gross": float((X * inst["gross"][None, :]).sum()), "subsidy": float((X * inst["sub"][None, :]).sum()),
            "net": float((X * inst["net"][None, :]).sum()), "om1": float((X * inst["om1"][None, :]).sum()),
            "piles": int(piles), "site_fix": float(mb.SITE_COST * (X.sum(1) > 0).sum() + mb.PILE_COST * piles),
            "cov_all": float(cover.sum() / inst["D"].sum()),
            "labor_raw": float((inst["Hm"] * cover / inst["D"]).sum()),
            "labor_saved": saving, "npv": saving * ANNUITY - f2,
            "fit_mean": float(qcover.sum() / max(cover.sum(), 1e-9) * 100)}


def choice_to_x(cfgs, choice):
    X = np.zeros((NS, NP), dtype=int)
    for i, k in enumerate(choice):
        for j, c in cfgs[i][int(k)]["x"].items():
            X[i, j] = c
    return X


# ---------------------------------------------------------------------------
# 精确求解：以 x_ij 为整数变量的混合整数线性规划（HiGHS）
# ---------------------------------------------------------------------------
class ExactModel:
    """变量次序：x(准入对, 整数台数) | t(准入对, 派给该机型的任务量) | y(站点启用) | z(常规充电桩数)。"""

    def __init__(self, inst, floors=True, maker_cap=None):
        self.inst = inst
        self.pairs = [(i, j) for i in range(NS) for j in np.where(inst["admit"][i])[0]]
        nx = self.nx = len(self.pairs)
        self.nv = 2 * nx + 2 * NS
        self.oy, self.oz = 2 * nx, 2 * nx + NS
        rows, lo, hi = [], [], []

        def add(coef, l, h):
            r = np.zeros(self.nv)
            for k, v in coef:
                r[k] += v
            rows.append(r); lo.append(l); hi.append(h)

        by_site = {i: [k for k, (a, _) in enumerate(self.pairs) if a == i] for i in range(NS)}
        self.by_site = by_site
        for k, (i, j) in enumerate(self.pairs):               # 派单量不超过该机型投放产能
            add([(nx + k, 1.0), (k, -inst["kap"][i, j])], -np.inf, 0.0)
        for i in range(NS):
            idx = by_site[i]
            if not idx:
                continue
            add([(k, 1.0) for k in idx] + [(self.oy + i, -float(inst["U"][i]))], -np.inf, 0.0)   # 台数上限
            add([(nx + k, 1.0) for k in idx], -np.inf, inst["D"][i])                               # 覆盖不超过需求
            reg = [k for k in idx if not SWAP[i, self.pairs[k][1]]]
            add([(self.oz + i, float(mb.PILE_RATIO))] + [(k, -1.0) for k in reg], 0.0, np.inf)   # 常规充电桩
        # 资金约束：净购置 <= 85% 总额；首年运维 <= 900；购置 + 配套 + 首年运维 <= 总额
        net = [(k, inst["net"][j]) for k, (_, j) in enumerate(self.pairs)]
        om1 = [(k, inst["om1"][j]) for k, (_, j) in enumerate(self.pairs)]
        add(net, -np.inf, mb.BUY_SHARE * mb.BUDGET)
        add(om1, -np.inf, mb.OM1_CAP)
        swp = [(k, mb.PILE_COST) for k, (i, j) in enumerate(self.pairs) if SWAP[i, j]]
        fix = [(self.oy + i, mb.SITE_COST) for i in range(NS)] + [(self.oz + i, mb.PILE_COST) for i in range(NS)]
        add(net + om1 + swp + fix, -np.inf, mb.BUDGET)
        self.ub_g, self.floor_g, _ = reach_bound(inst)
        if floors:
            for g in range(NG):
                add([(nx + k, 1.0) for k, (i, _) in enumerate(self.pairs) if SCENE_ID[i] == g],
                    self.floor_g[g] * inst["D"][SCENE_ID == g].sum(), np.inf)
        if maker_cap is not None:                             # 单一厂商供货份额上限
            for m in sorted(P["厂商"].unique()):
                add([(k, (1.0 if P["厂商"].iloc[j] == m else 0.0) - maker_cap) for k, (_, j) in enumerate(self.pairs)],
                    -np.inf, 0.0)
        self.A, self.lo, self.hi = np.array(rows), np.array(lo), np.array(hi)
        # 线性目标系数
        self.c_cost = np.zeros(self.nv)
        self.c_f1 = np.zeros(self.nv); self.c_f4 = np.zeros(self.nv); self.c_cov = np.zeros(self.nv)
        self.c_save = np.zeros(self.nv)
        hz = (inst["haz"] * inst["D"]).sum()
        for k, (i, j) in enumerate(self.pairs):
            self.c_cost[k] = inst["lcc"][i, j]
            self.c_f1[nx + k] = inst["Hm"][i] / inst["D"][i] * inst["eff"][i, j]
            self.c_save[nx + k] = inst["L"][i] / inst["D"][i] * inst["eff"][i, j]
            self.c_f4[nx + k] = inst["haz"][i] / hz
            self.c_cov[nx + k] = 1.0 / inst["D"].sum()
        self.c_cost[self.oy:self.oz] = mb.SITE_COST
        self.c_cost[self.oz:] = mb.PILE_COST
        self.c_npv = self.c_save * ANNUITY - self.c_cost
        self.integrality = np.r_[np.ones(nx), np.zeros(nx), np.ones(2 * NS)]
        ub = np.r_[[inst["U"][i] for i, _ in self.pairs], [inst["D"][i] for i, _ in self.pairs],
                   np.ones(NS), np.ceil(inst["U"] / mb.PILE_RATIO)]
        self.bounds = Bounds(np.zeros(self.nv), ub)

    def scene_row(self, g):
        v = np.zeros(self.nv)
        for k, (i, _) in enumerate(self.pairs):
            if SCENE_ID[i] == g:
                v[self.nx + k] = 1.0 / self.inst["D"][SCENE_ID == g].sum()
        return v

    def site_cover_row(self, i):
        v = np.zeros(self.nv)
        for k in self.by_site[i]:
            v[self.nx + k] = 1.0
        return v

    def solve(self, c, extra=(), time_limit=120):
        """最小化 c@v，extra 为附加线性约束 [(coef_vector, lo, hi), ...]。返回评价结果或 None。"""
        A, lo, hi = self.A, self.lo, self.hi
        if extra:
            A = np.vstack([A] + [e[0][None, :] for e in extra])
            lo = np.r_[lo, [e[1] for e in extra]]; hi = np.r_[hi, [e[2] for e in extra]]
        r = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=self.integrality, bounds=self.bounds,
                 options={"time_limit": time_limit, "mip_rel_gap": 0.0})
        if r.x is None:
            return None
        X = np.zeros((NS, NP), dtype=int)
        for k, (i, j) in enumerate(self.pairs):
            X[i, j] = int(round(r.x[k]))
        return evaluate_x(self.inst, X)


class ConfigModel:
    """配置选择 0-1 规划：每站从配置表中恰选一项。与 ExactModel 等价，但线性松弛更紧、求解更快。"""

    def __init__(self, inst, cfgs, floors=True, maker_cap=None):
        self.inst, self.cfgs = inst, cfgs
        self.idx = [(i, k) for i in range(NS) for k in range(len(cfgs[i]))]
        self.nv = len(self.idx)
        col = lambda key: np.array([cfgs[i][k][key] for i, k in self.idx])
        site = np.array([i for i, _ in self.idx])
        self.site = site
        self.cost, self.cover, self.qcover = col("cost"), col("cover"), col("qcover")
        net, om1, n, fix = col("net"), col("om1"), col("n"), col("fix")
        D = inst["D"]
        self.c_cost = self.cost
        self.c_f1 = inst["Hm"][site] / D[site] * self.qcover
        self.c_save = inst["L"][site] / D[site] * self.qcover
        self.c_f4 = inst["haz"][site] * self.cover / (inst["haz"] * D).sum()
        self.c_cov = self.cover / D.sum()
        self.c_npv = self.c_save * ANNUITY - self.cost
        rows, lo, hi = [], [], []
        for i in range(NS):                                   # 每站恰选一项
            rows.append((site == i).astype(float)); lo.append(1.0); hi.append(1.0)
        # 资金约束：净购置 <= 85% 总额；首年运维 <= 900；净购置 + 配套 + 首年运维 <= 总额
        rows.append(net); lo.append(-np.inf); hi.append(mb.BUY_SHARE * mb.BUDGET)
        rows.append(om1); lo.append(-np.inf); hi.append(mb.OM1_CAP)
        rows.append(net + om1 + fix); lo.append(-np.inf); hi.append(mb.BUDGET)
        self.ub_g, self.floor_g, _ = reach_bound(inst)
        self.scene_rows = [np.where(SCENE_ID[site] == g, self.cover, 0.0) / D[SCENE_ID == g].sum() for g in range(NG)]
        if floors:
            for g in range(NG):
                rows.append(self.scene_rows[g]); lo.append(self.floor_g[g]); hi.append(np.inf)
        if maker_cap is not None:
            makers = P["厂商"].values
            for m in sorted(set(makers)):
                cnt = np.array([sum(c for j, c in cfgs[i][k]["x"].items() if makers[j] == m) for i, k in self.idx])
                rows.append(cnt - maker_cap * n); lo.append(-np.inf); hi.append(0.0)
        self.A, self.lo, self.hi = np.array(rows), np.array(lo), np.array(hi)

    def solve(self, c, extra=(), time_limit=120):
        A, lo, hi = self.A, self.lo, self.hi
        if extra:
            A = np.vstack([A] + [e[0][None, :] for e in extra])
            lo = np.r_[lo, [e[1] for e in extra]]; hi = np.r_[hi, [e[2] for e in extra]]
        r = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(self.nv),
                 bounds=Bounds(0, 1), options={"time_limit": time_limit, "mip_rel_gap": 0.0})
        if r.x is None:
            return None
        choice = np.zeros(NS, dtype=int)
        for v, (i, k) in zip(r.x, self.idx):
            if v > 0.5:
                choice[i] = k
        out = evaluate_x(self.inst, choice_to_x(self.cfgs, choice))
        out["choice"] = choice
        return out
