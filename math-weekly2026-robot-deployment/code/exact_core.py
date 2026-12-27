# -*- coding: utf-8 -*-
"""精确层与认证层。
精确层：站点之间只通过场景覆盖率（以及松弛的资金约束）耦合，f1、f2、f4 对站点可加。
        先在每个场景内枚举站点配置组合，再逐场景合并并做三目标非支配筛选，
        得到 (f1, f2, f4) 的精确 Pareto 前沿。
认证层：对任意一个解求解一次效率检验规划，在四个目标都不变差的前提下最大化改进量；
        最优改进量为零即证明该解是四目标意义下的 Pareto 最优解，否则得到支配它的解。"""
import itertools

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from opt_core import NG, NS, choice_to_x, evaluate_x


def nd3(P):
    """三目标（均为最小化）非支配筛选，返回保留点的下标。按第一维升序扫描，维护后两维的二维前沿。"""
    order = np.lexsort((P[:, 2], P[:, 1], P[:, 0]))
    Q = P[order]
    keep, fb, fc = [], np.empty(0), np.empty(0)
    for i in range(len(Q)):
        b, c = Q[i, 1], Q[i, 2]
        if len(fb) and np.any((fb <= b + 1e-12) & (fc <= c + 1e-12)):
            continue
        keep.append(order[i])
        if len(fb):
            m = ~((fb >= b) & (fc >= c))
            fb, fc = fb[m], fc[m]
        fb, fc = np.append(fb, b), np.append(fc, c)
    return np.array(keep, dtype=int)


class SceneTables:
    """每个场景内全部站点配置组合的成本、覆盖量、f1 分量与 f4 分量。"""

    def __init__(self, enc):
        self.enc = enc
        self.tab = []
        for g in range(NG):
            idx = np.where(enc.scene == g)[0]
            combos = np.array(list(itertools.product(*[range(enc.K[a]) for a in idx])), dtype=np.int16)
            cost = sum(enc.cost[a, combos[:, n]] for n, a in enumerate(idx))
            cov = sum(enc.cover[a, combos[:, n]] for n, a in enumerate(idx))
            f1 = sum(enc.qcover[a, combos[:, n]] * enc.lw[a] for n, a in enumerate(idx))
            f4 = sum(enc.cover[a, combos[:, n]] * enc.hw[a] for n, a in enumerate(idx))
            self.tab.append({"idx": idx, "combos": combos, "cost": cost, "cov": cov, "f1": f1, "f4": f4,
                             "ok": cov / enc.Dg[g] >= enc.floor[g] - 1e-12})

    def exact_front(self):
        """逐场景合并的动态规划。返回 (基因矩阵 G, 各场景标号数, 各步合并后的前沿规模)。"""
        labels = []
        for t in self.tab:                                    # 场景内：满足覆盖下限的组合中取三目标非支配者作为标号
            P = np.column_stack([t["cost"], -t["f1"], -t["f4"]])[t["ok"]]
            k = nd3(np.round(P, 9))
            labels.append((P[k], np.where(t["ok"])[0][k]))
        cur, sel, sizes = labels[0][0], np.arange(len(labels[0][0]))[:, None], [len(labels[0][0])]
        for g in range(1, NG):                                # 场景间：标号集两两相加后再筛选
            Pg = labels[g][0]
            A = (cur[:, None, :] + Pg[None, :, :]).reshape(-1, 3)
            ia = np.repeat(np.arange(len(cur)), len(Pg)); ib = np.tile(np.arange(len(Pg)), len(cur))
            k = nd3(np.round(A, 9))
            cur, sel = A[k], np.column_stack([sel[ia[k]], ib[k]])
            sizes.append(len(k))
        G = np.zeros((len(cur), len(self.enc.act)), dtype=int)
        for g, t in enumerate(self.tab):
            G[:, t["idx"]] = t["combos"][labels[g][1][sel[:, g]]]
        return G, [len(l[0]) for l in labels], sizes


class Certifier:
    """四目标 Pareto 效率检验。model 为配置选择 0-1 规划，scale 为四个目标的量纲（前沿极差），
    只用于把四项改进量加权相加。
    基尼系数约束 f3 <= g 等价于 sum_{a<b}|rho_a - rho_b| <= g * NG * sum_g rho_g，
    左端为凸函数、右端为线性函数，引入 d_ab >= |rho_a - rho_b| 后是线性约束。"""

    TOL = np.array([1e-7, 1e-6, 1e-9, 1e-9])                  # 判定“严格改进”的门槛（f1, f2, f3, f4）

    def __init__(self, model, scale):
        C = self.C = model
        self.scale = np.asarray(scale, dtype=float)
        pairs = [(a, b) for a in range(NG) for b in range(a + 1, NG)]
        nv, npair, m0 = C.nv, len(pairs), C.A.shape[0]
        self.nv, self.npair = nv, npair
        A = np.zeros((m0 + 2 * npair + 4, nv + npair))
        A[:m0, :nv] = C.A
        K = self.K = 1e3                                      # 覆盖率类约束整体放大，使求解器容差远小于离散解之间的间隔
        for p, (a, b) in enumerate(pairs):
            A[m0 + 2 * p, :nv] = K * (C.scene_rows[a] - C.scene_rows[b]); A[m0 + 2 * p, nv + p] = -K
            A[m0 + 2 * p + 1, :nv] = K * (C.scene_rows[b] - C.scene_rows[a]); A[m0 + 2 * p + 1, nv + p] = -K
        r = self.r = m0 + 2 * npair
        A[r, :nv], A[r + 1, :nv], A[r + 2, :nv] = C.c_f1, C.c_cost, K * C.c_f4
        A[r + 3, nv:] = K
        self.A = A
        self.lo = np.r_[C.lo, np.full(2 * npair, -np.inf), np.zeros(4)]
        self.hi = np.r_[C.hi, np.zeros(2 * npair), np.zeros(4)]
        self.rho = NG * sum(C.scene_rows)
        self.integrality = np.r_[np.ones(nv), np.zeros(npair)]
        self.bounds = Bounds(np.zeros(nv + npair), np.r_[np.ones(nv), np.full(npair, 2.0)])
        self.n_solved = 0

    def _solve(self, f):
        """f = (f1, f2, f3, f4) 为被检验解的目标值（f1、f4 取最大化方向的原值）。返回检验规划的最优解。"""
        f1, f2, f3, f4 = f
        A, lo, hi, r, nv = self.A, self.lo.copy(), self.hi.copy(), self.r, self.nv
        K = self.K
        A[r + 3, :nv] = -K * f3 * self.rho
        lo[r], hi[r] = f1 - 1e-9, np.inf
        lo[r + 1], hi[r + 1] = -np.inf, f2 + 1e-9
        lo[r + 2], hi[r + 2] = K * (f4 - 1e-12), np.inf
        lo[r + 3], hi[r + 3] = -np.inf, K * 1e-12
        s = self.scale
        c = K * np.r_[-self.C.c_f1 / s[0] + self.C.c_cost / s[1] - self.C.c_f4 / s[3] - f3 * self.rho / s[2],
                      np.full(self.npair, 1.0 / s[2])]
        res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=self.integrality, bounds=self.bounds,
                   options={"mip_rel_gap": 0.0})
        self.n_solved += 1
        if res.x is None:
            return None
        choice = np.zeros(NS, dtype=int)
        for v, (i, k) in zip(res.x[:nv], self.C.idx):
            if v > 0.5:
                choice[i] = k
        return evaluate_x(self.C.inst, choice_to_x(self.C.cfgs, choice))

    def certify(self, sol, max_iter=8):
        """返回 (通过检验的解, 被替换的次数)。替换后的解重新检验，直到检验规划给不出改进。"""
        n_rep = 0
        for _ in range(max_iter):
            f = np.array([sol["f1"], sol["f2"], sol["f3"], sol["f4"]])
            new = self._solve(f)
            if new is None:
                break
            g = np.array([new["f1"], new["f2"], new["f3"], new["f4"]])
            gain = np.array([g[0] - f[0], f[1] - g[1], f[2] - g[2], g[3] - f[3]])      # 四项改进量，正为改进
            if (gain > self.TOL).any() and (gain > -self.TOL).all():
                sol, n_rep = new, n_rep + 1
            else:
                break
        return sol, n_rep
