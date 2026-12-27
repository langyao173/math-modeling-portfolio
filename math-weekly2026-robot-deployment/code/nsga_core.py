# -*- coding: utf-8 -*-
"""进化层：站点配置编码、步长变异、覆盖下限修复、外部档案，以及在同一编码上可替换的五种环境选择机制。"""
import numpy as np
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.rvea import RVEA
from pymoo.algorithms.moo.spea2 import SPEA2
from pymoo.core.callback import Callback
from pymoo.core.crossover import Crossover
from pymoo.core.duplicate import ElementwiseDuplicateElimination
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling
from pymoo.indicators.hv import HV
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions

import model_base as mb
from opt_core import NG, SCENE_ID, reach_bound


class Encoded:
    """把每站的配置表整理成定长数组，便于整代种群向量化计算目标。"""

    def __init__(self, inst, cfgs):
        self.inst, self.cfgs = inst, cfgs
        self.act = np.array([i for i, c in enumerate(cfgs) if len(c) > 1])      # 有可选配置的站点
        self.K = np.array([len(cfgs[i]) for i in self.act])
        kmax = self.K.max()
        n = len(self.act)
        self.cost = np.full((n, kmax), np.inf); self.cover = np.zeros((n, kmax)); self.qcover = np.zeros((n, kmax))
        self.net = np.zeros((n, kmax)); self.om1 = np.zeros((n, kmax))
        for a, i in enumerate(self.act):
            for k, c in enumerate(cfgs[i]):
                self.cost[a, k], self.cover[a, k], self.qcover[a, k] = c["cost"], c["cover"], c["qcover"]
                self.net[a, k], self.om1[a, k] = c["net"], c["om1"]
        self.D = inst["D"]
        self.scene = SCENE_ID[self.act]
        self.Dg = np.array([self.D[SCENE_ID == g].sum() for g in range(NG)])
        self.hw = inst["haz"][self.act] / (inst["haz"] * self.D).sum()
        self.lw = inst["Hm"][self.act] / self.D[self.act]
        _, self.floor, _ = reach_bound(inst)
        self.rows = np.arange(n)

    def evaluate(self, G):
        """G: (pop, n) 的整数基因矩阵 -> 目标 F(pop,4)（均为最小化）、约束 C(pop, 9) 与场景覆盖率。"""
        cost = self.cost[self.rows, G]; cov = self.cover[self.rows, G]
        cg = np.stack([cov[:, self.scene == g].sum(1) / self.Dg[g] for g in range(NG)], axis=1)
        f1 = (self.qcover[self.rows, G] * self.lw).sum(1)
        f2 = cost.sum(1)
        diff = np.abs(cg[:, :, None] - cg[:, None, :]).sum((1, 2))
        f3 = diff / (2 * NG * np.maximum(cg.sum(1), 1e-12))
        f4 = (cov * self.hw).sum(1)
        net = self.net[self.rows, G].sum(1); om1 = self.om1[self.rows, G].sum(1)
        C = np.column_stack([self.floor[None, :] - cg,
                             (net - mb.BUY_SHARE * mb.BUDGET) / mb.BUDGET,
                             (om1 - mb.OM1_CAP) / mb.OM1_CAP])
        return np.column_stack([-f1, f2, f3, -f4]), C, cg


class AllocProblem(Problem):
    """目标按固定的理想点 lo 与参考上界 hi 线性归一化，各算法在同一尺度上比较；con=False 时不向算法传递约束。"""

    def __init__(self, enc, lo, hi, con=True):
        self.enc, self.lo, self.hi, self.con = enc, lo, hi, con
        super().__init__(n_var=len(enc.act), n_obj=4, n_ieq_constr=(NG + 2) if con else 0, xl=0, xu=enc.K - 1, vtype=int)

    def _evaluate(self, X, out, *args, **kwargs):
        F, C, _ = self.enc.evaluate(X.astype(int))
        out["F"] = (F - self.lo) / (self.hi - self.lo)
        if self.con:
            out["G"] = C


class RandInt(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        rng = np.random.default_rng(kwargs.get("random_state", None))
        X = rng.integers(0, problem.xu + 1, size=(n_samples, problem.n_var))
        X[0] = problem.xu                       # 种子：全部取覆盖量最大的配置
        return X


class UniformX(Crossover):
    """均匀交叉：每个站点的基因以 1/2 的概率在两个父代之间互换。"""

    def __init__(self):
        super().__init__(2, 2)

    def _do(self, problem, X, **kwargs):
        rng = np.random.default_rng(kwargs.get("random_state", None))
        mask = rng.random(X.shape[1:]) < 0.5
        Y = X.copy()
        Y[0][mask], Y[1][mask] = X[1][mask], X[0][mask]
        return Y


class StepMutation(Mutation):
    """步长变异：配置已按成本排序，基因 +1/-1 即换到相邻成本档的配置。ordered=False 时改为随机重置。"""

    def __init__(self, ordered=True, rate=None):
        super().__init__()
        self.ordered, self.rate = ordered, rate

    def _do(self, problem, X, **kwargs):
        rng = np.random.default_rng(kwargs.get("random_state", None))
        X = X.copy()
        p = self.rate or 1.5 / problem.n_var
        mask = rng.random(X.shape) < p
        if self.ordered:
            step = rng.choice([-1, 1], size=X.shape)
            X = np.where(mask, X + step, X)
        else:
            X = np.where(mask, rng.integers(0, problem.xu + 1, size=X.shape), X)
        return np.clip(X, problem.xl, problem.xu)


class FloorRepair(Repair):
    """覆盖下限修复：对未达下限的场景，逐次改用“单位成本新增覆盖量最大”的站点配置。"""

    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def _do(self, problem, X, **kwargs):
        e = self.enc
        X = X.astype(int).copy()
        for r in range(len(X)):
            g_row = X[r]
            for _ in range(4 * len(g_row)):
                cov = e.cover[e.rows, g_row]
                cg = np.array([cov[e.scene == g].sum() / e.Dg[g] for g in range(NG)])
                bad = np.where(cg < e.floor - 1e-12)[0]
                if len(bad) == 0:
                    break
                g = bad[0]
                best, bi, bk = -1.0, -1, -1
                for a in np.where(e.scene == g)[0]:
                    k = g_row[a]
                    for k2 in range(e.K[a]):
                        dc = e.cover[a, k2] - e.cover[a, k]
                        if dc > 1e-9:
                            gain = dc / max(e.cost[a, k2] - e.cost[a, k], 1e-9)
                            if gain > best:
                                best, bi, bk = gain, a, k2
                if bi < 0:
                    break
                g_row[bi] = bk
        return X


class NoDup(ElementwiseDuplicateElimination):
    def is_equal(self, a, b):
        return np.array_equal(a.X, b.X)


class Track(Callback):
    """逐代记录种群的超体积，并把各代可行的非支配个体存入外部档案。"""

    def __init__(self):
        super().__init__()
        self.hv = HV(ref_point=np.full(4, 1.1))
        self.hist, self.feas = [], []
        self.AX, self.last = [], np.zeros((0, 0), dtype=int)

    def notify(self, algorithm):
        F = algorithm.pop.get("F"); X = algorithm.pop.get("X")
        CV = algorithm.pop.get("CV")
        ok = (CV.ravel() <= 0) if CV is not None and len(CV) == len(F) else np.ones(len(F), dtype=bool)
        self.feas.append(float(ok.mean()))
        F, X = F[ok], X[ok]
        if len(F) == 0:
            self.hist.append(0.0)
            return
        nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
        self.hist.append(float(self.hv(F[nd])))
        self.AX.append(X[nd].astype(int)); self.last = X[nd].astype(int)


class _SeededEntropy:
    """pymoo 0.6.2 有个别内部调用未向下传递随机源，会退回系统熵，同一种子的两次运行可能不同。
    运行期间把这类调用改接到由种子派生的随机流，保证结果可逐位复现。"""

    def __init__(self, seed):
        self.ss = np.random.SeedSequence(seed)
        self.orig = np.random.default_rng

    def __call__(self, x=None):
        return self.orig(self.ss.spawn(1)[0] if x is None else x)

    def __enter__(self):
        np.random.default_rng = self
        return self

    def __exit__(self, *exc):
        np.random.default_rng = self.orig


ALGOS = ("nsga3", "nsga2", "spea2", "rvea", "moead")


def _feasible_front(enc, X):
    """去重、剔除不可行解并做非支配筛选，返回 (基因, 目标原值)。"""
    if len(X) == 0:
        return np.zeros((0, len(enc.act)), dtype=int), np.zeros((0, 4))
    X = X[np.unique(X, axis=0, return_index=True)[1]]
    F, C, _ = enc.evaluate(X)
    ok = (C <= 1e-9).all(1)
    X, F = X[ok], F[ok]
    nd = nondominated(F) if len(F) else np.zeros(0, dtype=int)
    return X[nd], F[nd]


def run(enc, seed, lo, hi, algo="nsga3", n_gen=200, pop=120, ordered=True, repair=True):
    """在给定编码上运行一次进化算法。
    返回字典：X、F 为外部档案（各代可行非支配个体的并集再做非支配筛选）的基因与目标原值；
    popX、popF 为末代种群的可行非支配个体；hv、feas 为逐代种群超体积与可行个体比例。"""
    ref = get_reference_directions("das-dennis", 4, n_partitions=7)       # 120 个参考方向
    kw = dict(sampling=RandInt(), crossover=UniformX(), mutation=StepMutation(ordered=ordered))
    if repair:
        kw["repair"] = FloorRepair(enc)
    con = True
    if algo == "nsga3":
        alg = NSGA3(ref_dirs=ref, pop_size=pop, eliminate_duplicates=NoDup(), **kw)
    elif algo == "nsga2":
        alg = NSGA2(pop_size=pop, eliminate_duplicates=NoDup(), **kw)
    elif algo == "spea2":
        alg = SPEA2(pop_size=pop, eliminate_duplicates=NoDup(), **kw)
    elif algo == "rvea":
        alg = RVEA(ref_dirs=ref, pop_size=pop, eliminate_duplicates=NoDup(), **kw)
    elif algo == "moead":                                                 # 该实现不处理约束，可行性由修复算子保证
        alg, con = MOEAD(ref_dirs=ref, n_neighbors=15, prob_neighbor_mating=0.7, **kw), False
    else:
        raise ValueError(algo)
    cb = Track()
    with _SeededEntropy(seed):
        minimize(AllocProblem(enc, lo, hi, con), alg, ("n_gen", n_gen), seed=seed, callback=cb, verbose=False)
    X, F = _feasible_front(enc, np.vstack(cb.AX) if cb.AX else np.zeros((0, len(enc.act)), dtype=int))
    pX, pF = _feasible_front(enc, cb.last if cb.last.size else np.zeros((0, len(enc.act)), dtype=int))
    return {"X": X, "F": F, "popX": pX, "popF": pF, "hv": np.array(cb.hist), "feas": np.array(cb.feas)}


def nondominated(F):
    return NonDominatedSorting().do(F, only_non_dominated_front=True)
