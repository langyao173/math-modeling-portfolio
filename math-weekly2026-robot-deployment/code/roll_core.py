# -*- coding: utf-8 -*-
"""多期采购的公共部件：站点候选配置、采购路径估值、确定性多期 0-1 规划、滚动重解与对照策略。"""
import itertools
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import model_base as mb
from common import RES
from opt_core import (ADMIT, NG, NS, SCENE_ID, SWAP, ConfigModel, P, S, build_instance, reach_bound,
                      station_configs)

H = mb.LIFE                                   # 评价期 2027-2032，共 6 年
T = 3                                         # 可采购年份 2027-2029
D0 = S["任务量"].values.astype(float)
LAB = S["人工成本"].values.astype(float)
HAZ = S["危险级"].values
LF = [mb.LABOR_F[2027], mb.LABOR_F[2028], mb.LABOR_F[2029]] + [mb.LABOR_F[2029]] * (H - 3)
QUOTA = [mb.PAR["2027 年度额度"], mb.PAR["2028 年度额度"], mb.PAR["2029 年度额度"]]
dsc = lambda n: (1 + mb.DISC) ** (-n)
gfac = lambda g, i: g[i] if np.ndim(g) else g              # 某年的任务量系数：全市同一个数，或按站点给出的数组
base_inst = build_instance()
KAP, EFF, SF = base_inst["kap"], base_inst["eff"], base_inst["sf"]
X0 = np.load(f"{RES}/q3_recommended_X.npy")
XB = np.load(f"{RES}/q3_plan_B.npy")


def om_year(j, k):
    """产品 j 第 k 个服役年的运维费（万元）。"""
    return P["年运维"].iloc[j] * mb.OM_GROW ** (k - 1) * ((1 - mb.WARR_CUT) if k <= P["质保"].iloc[j] else 1.0)


def unit_pv(i, j, y):
    """第 y 年（0=2027）在站点 i 购入一台产品 j，折到 2027 年初的评价期内净支出，及当年净购置现金。
    评价期末未用完的寿命按直线折旧的账面价值计残值。"""
    yr = mb.YEARS[y]
    price = P["单价"].iloc[j] * mb.PRICE_F[yr]
    net = price - min(mb.SUB_R[yr] * price, mb.SUB_CAP)
    pv = net * dsc(y) + sum(om_year(j, k) * dsc(y + k) for k in range(1, H - y + 1))
    pv += sum(mb.KWH * SF[i] * 365 * mb.E_PRICE / 1e4 * dsc(y + k) for k in range(1, H - y + 1))
    book = price * (mb.RESID + (1 - mb.RESID) * y / H)
    return pv - book * dsc(H), net


class Site:
    """单站的候选配置与采购路径。"""

    def __init__(self, i, cand):
        self.i = i
        self.js = list(np.where(ADMIT[i])[0])
        self.cfg = cand                                    # 每个配置为长度 len(js) 的台数元组
        self.swap = np.array([SWAP[i, j] for j in self.js], dtype=bool)
        self.upv = np.array([[unit_pv(i, j, y) for y in range(T)] for j in self.js]) if self.js else np.zeros((0, T, 2))

    def serve(self, c, demand):
        left, cov, q = demand, 0.0, 0.0
        for a in sorted(range(len(self.js)), key=lambda a: -EFF[self.i, self.js[a]]):
            if c[a]:
                t = min(left, KAP[self.i, self.js[a]] * c[a]); cov += t; q += t * EFF[self.i, self.js[a]]; left -= t
        return cov, q

    def buy(self, a, b, y):
        """第 y 年由配置 a 增购到 b：支出现值、净购置现金、配套现金。"""
        pv = cash = 0.0
        for k in range(len(self.js)):
            n = b[k] - a[k]
            if n:
                pv += n * self.upv[k, y, 0]; cash += n * self.upv[k, y, 1]
        add = np.array(b) - np.array(a)
        reg_a, reg_b = np.array(a)[~self.swap].sum(), np.array(b)[~self.swap].sum()
        piles = math.ceil(reg_b / mb.PILE_RATIO) - math.ceil(reg_a / mb.PILE_RATIO) + add[self.swap].sum()
        fix = mb.PILE_COST * piles + (mb.SITE_COST if sum(a) == 0 and sum(b) > 0 else 0.0)
        return pv + fix * dsc(y), cash, fix

    def path_value(self, path, g, start=0, prev=None):
        """路径 path=(c_start..c_2) 在需求路径 g 下的净现值及各年现金流、覆盖量。"""
        a = prev if prev is not None else tuple([0] * len(self.js))
        npv = 0.0
        cash = np.zeros((T, 3)); cov = np.zeros(T)
        full = [None] * start + list(path)
        for y in range(start, T):
            pv, cb, cf = self.buy(a, full[y], y)
            npv -= pv; cash[y, 0], cash[y, 1] = cb, cf
            a = full[y]
        for t in range(start, H):
            c = full[min(t, T - 1)]; d = D0[self.i] * gfac(g[min(t, T - 1)], self.i)
            cv, q = self.serve(c, d)
            npv += LAB[self.i] * LF[t] * q / d * dsc(t + 1)
            if t < T:
                cov[t] = cv
        return npv, cash, cov


def candidates():
    """各站候选配置：五档需求（0.8~1.2）下的非劣配置及其全部子配置。"""
    out = [set() for _ in range(NS)]
    for ds in [0.8, 0.9, 1.0, 1.1, 1.2]:
        inst = build_instance(demand_scale=ds)
        for i, cf in enumerate(station_configs(inst)):
            js = list(np.where(ADMIT[i])[0])
            for c in cf:
                tup = tuple(c["x"].get(j, 0) for j in js)
                for sub in itertools.product(*[range(n + 1) for n in tup]):
                    out[i].add(sub)
    return [sorted(s, key=lambda t: (sum(t), t)) for s in out]


SITES = [Site(i, c) for i, c in enumerate(candidates())]
leq = lambda a, b: all(x <= y for x, y in zip(a, b))


def om_cash(i, js, path, start, prev):
    """路径在各采购年的运维现金支出（含此前已购设备）。"""
    out = np.zeros(T)
    a = prev if prev is not None else tuple([0] * len(js))
    bought = []                                          # (产品下标, 购入年)，此前已购设备的购入年由调用方并入 prev_bought
    full = [None] * start + list(path)
    for y in range(start, T):
        for k in range(len(js)):
            bought += [(js[k], y)] * (full[y][k] - a[k])
        a = full[y]
        out[y] = sum(om_year(j, y - y0 + 1) for j, y0 in bought)
    return out


def solve_stage(g, start=0, held=None, held_om=None, carry_in=0.0, hazard_first=True, floor_from=1):
    """从第 start 年起的多期规划：每站选一条采购路径，净现值最大。
    held[i] 为此前已持有配置；held_om[y] 为已购设备在第 y 年的运维现金；
    floor_from 为覆盖下限开始生效的年份序号；hazard_first 要求 R4/R5 站点在第 start 年即配置到位。"""
    held = held or [tuple([0] * len(s.js)) for s in SITES]
    held_om = np.zeros(T) if held_om is None else held_om
    cols, val, cashm, covm, omm = [], [], [], [], []
    for s in SITES:
        cand = [c for c in s.cfg if leq(held[s.i], c)]
        n = T - start
        for path in itertools.product(cand, repeat=n):
            if any(not leq(path[k], path[k + 1]) for k in range(n - 1)):
                continue
            v, cash, cov = s.path_value(path, g, start, held[s.i])
            cols.append((s.i, path)); val.append(v); cashm.append(cash); covm.append(cov)
            omm.append(om_cash(s.i, s.js, path, start, held[s.i]))
    nz = len(cols)
    site = np.array([c[0] for c in cols]); val = np.array(val)
    cashm, covm, omm = np.array(cashm), np.array(covm), np.array(omm)
    nv = nz + T                                          # 末尾 T 个变量为各年结转额度
    rows, lo, hi = [], [], []

    def add(r, l, h):
        rows.append(r); lo.append(l); hi.append(h)

    for i in range(NS):
        r = np.zeros(nv); r[:nz] = (site == i); add(r, 1.0, 1.0)
    # 覆盖下限（按当年需求与可达上限修正）
    for y in range(max(start, floor_from), T):
        inst = build_instance(demand_scale=g[y])
        _, floor, _ = reach_bound(inst)
        for gi in range(NG):
            r = np.zeros(nv); r[:nz] = np.where(SCENE_ID[site] == gi, covm[:, y], 0.0)
            add(r, floor[gi] * inst["D"][SCENE_ID == gi].sum() - 1e-6, np.inf)
    # 年度资金：支出 <= 当年额度 + 上年结转；采购 <= 85% 可用额度；首年运维 <= 900；结转不超过当年额度
    for y in range(start, T):
        spend = np.zeros(nv); spend[:nz] = cashm[:, y, 0] + cashm[:, y, 1] + omm[:, y]
        buy = np.zeros(nv); buy[:nz] = cashm[:, y, 0]
        cin = np.zeros(nv)
        const_in = carry_in if y == start else 0.0
        if y > start:
            cin[nz + y - 1] = 1.0
        add(spend - cin, -np.inf, QUOTA[y] + const_in - held_om[y])
        add(buy - mb.BUY_SHARE * cin, -np.inf, mb.BUY_SHARE * (QUOTA[y] + const_in))
        r = spend - cin; r[nz + y] = 1.0
        add(r, -np.inf, QUOTA[y] + const_in - held_om[y])            # 结转 <= 可用 - 支出
        if y == 0:
            r = np.zeros(nv); r[:nz] = omm[:, 0]; add(r, -np.inf, mb.OM1_CAP)
    ub = np.ones(nv); ub[nz:] = QUOTA
    lb = np.zeros(nv)
    if hazard_first:                                     # R4/R5 站点在本阶段首年即达到其路径末态
        for n_, (i, path) in enumerate(cols):
            if HAZ[i] >= 4 and path[0] != path[-1]:
                ub[n_] = 0.0
    c = np.zeros(nv); c[:nz] = -val
    r = milp(c, constraints=LinearConstraint(np.array(rows), np.array(lo), np.array(hi)),
             integrality=np.r_[np.ones(nz), np.zeros(T)], bounds=Bounds(lb, ub), options={"mip_rel_gap": 0.0})
    pick = {}
    for n_, (i, path) in enumerate(cols):
        if r.x[n_] > 0.5:
            pick[i] = path
    return [pick[i] for i in range(NS)], -r.fun, nz


def realize(paths, g):
    """完整三年路径在需求路径 g 下的核算。"""
    npv, cash, cov, units, om = 0.0, np.zeros((T, 3)), np.zeros(T), np.zeros(T, dtype=int), np.zeros(T)
    for s, p in zip(SITES, paths):
        v, c, cv = s.path_value(p, g)
        npv += v; cash += c; cov += cv
        om += om_cash(s.i, s.js, p, 0, None)
        units += np.array([sum(q) for q in p])
    cash[:, 2] = om
    cov = cov / np.array([(D0 * g[y]).sum() for y in range(T)])
    return {"npv": npv, "cash": cash, "cov": cov, "units": units}


def to_cfg(s, xrow):
    return tuple(int(xrow[j]) for j in s.js)


def rolling(g, floor_from=1, first=None):
    """滚动优化：每年按已观测到的需求重解余下各年，只执行当年的采购。
    floor_from=1 表示场景覆盖率下限自 2028 年起逐年考核（2027 年为建设期）；取 0 则首年即考核。
    first 给定时，2027 年直接执行该方案（各站配置），以后各年照常重解。"""
    held, paths, carry, held_om = None, [[] for _ in range(NS)], 0.0, np.zeros(T)
    for y in range(T):
        g_est = [g[min(t, y)] for t in range(T)]          # 认为此后需求维持当年水平
        if y == 0 and first is not None:
            plan = [(c,) for c in first]
        else:
            plan, _, _ = solve_stage(g_est, start=y, held=held, held_om=held_om, carry_in=carry, floor_from=floor_from)
        prev = held if held is not None else [tuple([0] * len(s.js)) for s in SITES]
        held = [p[0] for p in plan]
        for i, s in enumerate(SITES):
            paths[i].append(held[i])
            for k, j in enumerate(s.js):                  # 当年新购设备在以后各年的运维支出，计入后续年度的资金占用
                for t in range(y + 1, T):
                    held_om[t] += (held[i][k] - prev[i][k]) * om_year(j, t - y + 1)
        r = realize([tuple(p + [p[-1]] * (T - len(p))) for p in paths], g)
        spend = r["cash"][y].sum()
        carry = max(0.0, min(QUOTA[y], QUOTA[y] + carry - spend))
    return [tuple(p) for p in paths]


def static_plan(scale):
    inst = build_instance(demand_scale=scale)
    cf = station_configs(inst)
    m = ConfigModel(inst, cf)
    return m.solve(-m.c_npv)["X"]


def strategy(name, g):
    if name == "滚动优化":
        return rolling(g)
    cN = [to_cfg(s, X0[s.i]) for s in SITES]
    zero = [tuple([0] * len(s.js)) for s in SITES]
    if name == "一次到位":
        return [(c, c, c) for c in cN]
    if name == "预留裕度":
        Xr = static_plan(1.2)
        return [(to_cfg(s, Xr[s.i]),) * 3 for s in SITES]
    if name == "等待降价":
        return [(z, c, c) for z, c in zip(zero, cN)]
    if name == "按危险等级分三批":
        out = []
        for s, z, c in zip(SITES, zero, cN):
            first = 0 if HAZ[s.i] >= 3 else (1 if HAZ[s.i] == 2 else 2)
            out.append(tuple(c if y >= first else z for y in range(T)))
        return out
