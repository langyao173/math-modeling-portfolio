"""问题二公共模块：三模态融合的批次级质量预警。

模态一（附件1 化合物）   ：新批次已测得的化合物，转成训练集经验边际下的正态分数。
模态二（附件2 相关结构） ：高斯 Copula 条件均值，把没测的化合物按相关结构补全；并给出"信息保留率"与"补测建议"。
模态三（附件3 评分规范） ：评分卡的层级与分区给出感官目标之间的图结构（目标端收缩的基），0–6 量表给出阈值与区间的量纲和上下界。

模型只在完整的训练库上训练一次（K 个折内模型，交叉装袋）。新批次缺哪些检测项，就把训练库的留出样本也遮去同样的项、
同样补全后重新计算留出残差与留出得分，再做 CV+ 区间、交叉保形预测集与交叉 Venn–Abers 校准——
给定缺失模式后，"遮挡+补全"是一个固定的输入变换，训练算法对样本对称，所以只要"缺哪些项"不依赖于批次自身的取值，
保形结论就对该缺失模式条件成立（Zaffran 等 2023 的缺失数据增强思想在完整训练库上的特例；对模式的结构——逐项随机或整块缺——没有要求）。
"""

import warnings
import numpy as np, pandas as pd
from scipy.optimize import nnls
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

ALPHAS = np.logspace(-1, 4, 16)
EPS = 1e-6


# ---------------------------------------------------------------- 模态二：相关结构
GAMMAS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60)


def spearman(X):
    Rs = pd.DataFrame(X).corr(method="spearman").values
    Rs = np.nan_to_num(Rs)
    Rs = (Rs + Rs.T) / 2
    np.fill_diagonal(Rs, 1.0)
    return Rs


def shrink(Rs, gamma):
    """Spearman 相关 -> 高斯 Copula 潜相关（2 sin(pi rho / 6)），再向单位阵收缩 gamma"""
    return (1 - gamma) * 2 * np.sin(np.pi * Rs / 6) + gamma * np.eye(len(Rs))


def latent_corr(X, gamma=0.10):
    """由（训练）样本的 Spearman 相关换算高斯 Copula 潜相关，并向单位阵收缩 gamma。
    交叉验证里必须用训练折重估：附件2是用全部 250 款酒算的，直接用会把测试酒的信息带进补全。"""
    return shrink(spearman(X), gamma)


def select_gamma(X, grid=GAMMAS, K=5, rates=(0.3, 0.5, 0.7), seed=0):
    """收缩强度的选择：只用训练库。把训练库分 K 折，用其余折估计相关结构与边际，把留出折的检测项按 rates 随机遮去后以条件均值补全，
    取被遮单元格在正态分数空间里的重构平方误差之和最小的 gamma。样本数与字段数相当时相关阵接近奇异，gamma 过小会使补全发散。
    返回 (选中的 gamma, 各 gamma 的重构 R^2)。"""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(X)) % K
    sse = np.zeros(len(grid))
    sst = 0.0
    for k in range(K):
        tr, va = fold != k, fold == k
        Rs = spearman(X[tr])
        C = Completer(None).fit(X[tr])
        Zv = C.scores(X[va])
        masks = [rng.random(Zv.shape) < r for r in rates]
        for m in masks:
            ok = m & ~np.isnan(Zv)
            sst += float((Zv[ok] ** 2).sum())
            Zm = Zv.copy()
            Zm[m] = np.nan
            for gi, g in enumerate(grid):
                C.Rp = shrink(Rs, g)
                sse[gi] += float(((C.complete(Zm) - Zv)[ok] ** 2).sum())
    return float(grid[int(np.argmin(sse))]), dict(zip(map(float, grid), (1 - sse / sst).tolist()))


class Completer:
    """训练集经验边际 -> 正态分数；缺失项用给定潜相关阵下的条件均值补全（输出留在正态分数空间）。"""

    def __init__(self, Rp):
        self.Rp = Rp

    def fit(self, A):
        self.mg = [np.sort(A[~np.isnan(A[:, j]), j]) for j in range(A.shape[1])]
        return self

    def scores(self, A):
        Z = np.full(A.shape, np.nan)
        for j, v in enumerate(self.mg):
            ok = ~np.isnan(A[:, j])
            x = A[ok, j]
            r = (np.searchsorted(v, x, "left") + np.searchsorted(v, x, "right")) / 2
            Z[ok, j] = norm.ppf(np.clip(r / len(v), 0.5 / len(v), 1 - 0.5 / len(v)))
        return Z

    def gain(self, m):
        """缺失模式 m 下的回归矩阵 K（|o|×|m|）：z_m ≈ z_o @ K"""
        o = ~m
        return np.linalg.solve(self.Rp[np.ix_(o, o)], self.Rp[np.ix_(o, m)]) if o.any() else np.zeros((0, int(m.sum())))

    def apply_mask(self, Zfull, m):
        """把完整的正态分数矩阵遮去 m 指定的列并补全（同一模式作用于所有行）"""
        if not m.any():
            return Zfull
        Z = Zfull.copy()
        Z[:, m] = Zfull[:, ~m] @ self.gain(m)
        return Z

    def complete(self, Zs):
        """逐行缺失模式的补全（按模式分组求解）"""
        Z = Zs.copy()
        M = np.isnan(Z)
        if not M.any():
            return Z
        _, inv = np.unique(np.packbits(M, axis=1), axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        for g in range(inv.max() + 1):
            rows = np.where(inv == g)[0]
            m = M[rows[0]]
            if m.any():
                Z[np.ix_(rows, np.where(m)[0])] = Z[np.ix_(rows, np.where(~m)[0])] @ self.gain(m)
        return Z

    def info_retention(self, m):
        """信息保留率：正态分数空间里各字段被"测得或可由已测项线性恢复"的方差比例的平均"""
        if not m.any():
            return 1.0
        if m.all():
            return 0.0
        K = self.gain(m)
        r2 = np.clip((K * self.Rp[np.ix_(~m, m)]).sum(0), 0, 1)
        return float(((~m).sum() + r2.sum()) / len(m))

    def cond_cov(self, m):
        K = self.gain(m)
        S = self.Rp[np.ix_(m, m)] - self.Rp[np.ix_(m, ~m)] @ K
        return (S + S.T) / 2


# ---------------------------------------------------------------- 模态三：评分卡结构
def card_graph(sens):
    """按附件3评分卡建立感官属性图：父项—子项、香气—口味同名项、同一分区内两两相连。返回邻接阵与拉普拉斯特征基。"""
    idx = {s: i for i, s in enumerate(sens)}
    A = np.zeros((len(sens), len(sens)))

    def link(a, b, w=1.0):
        if a in idx and b in idx and a != b:
            A[idx[a], idx[b]] = A[idx[b], idx[a]] = w

    for pre in ("A_", "F_"):
        for fam in ("malt", "hops", "esters"):
            par = f"{pre}{fam}_all"
            for s in sens:
                if s.startswith(f"{pre}{fam}_") and s != par:
                    link(par, s)
    for s in sens:
        if s.startswith("A_"):
            link(s, "F_" + s[2:])
    for sec in (
        ["body", "alcohol", "bitternes", "sweetness", "co2", "acidity", "aftertaste"],
        ["dms", "t2n", "metallic", "diacetyl", "X4vg", "stale_hops"],
        ["orange", "coriander", "clove"],
        ["lactic", "acetic", "barnyard"],
    ):
        for a in sec:
            for b in sec:
                link(a, b, 0.5)
    L = np.diag(A.sum(1)) - A
    w, U = np.linalg.eigh(L)
    return A, U


# ---------------------------------------------------------------- 基学习器
class ETReg:
    def __init__(self, n=300, seed=0):
        self.n, self.seed = n, seed

    def fit(self, Z, Y):
        self.m = ExtraTreesRegressor(self.n, min_samples_leaf=2, max_features=0.33, n_jobs=2, random_state=self.seed).fit(Z, Y)
        return self

    def predict(self, Z):
        return self.m.predict(Z)


class KRR:
    """高斯核岭回归；核宽与正则强度逐目标按留一误差（闭式）选取。"""

    def __init__(self, widths=(0.5, 1.0, 2.0, 4.0), alphas=np.logspace(-2, 2, 9)):
        self.widths, self.alphas = widths, alphas

    @staticmethod
    def _d2(A, B):
        return np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T, 0)

    def fit(self, Z, Y):
        self.Z = Z
        self.mu = Y.mean(0)
        Yc = Y - self.mu
        n, T = Y.shape
        D2 = self._d2(Z, Z)
        self.med = np.median(D2[np.triu_indices(n, 1)])
        best = np.full(T, np.inf)
        sel = np.zeros((T, 2))
        store = {}
        for w in self.widths:
            s, U = np.linalg.eigh(np.exp(-D2 / (w * self.med)))
            s = np.maximum(s, 0)
            UtY = U.T @ Yc
            U2 = U**2
            store[w] = (s, U, UtY)
            for a in self.alphas:
                f = s / (s + a)
                h = U2 @ f
                mse = (((Yc - U @ (f[:, None] * UtY)) / (1 - h)[:, None]) ** 2).mean(0)
                upd = mse < best
                best[upd] = mse[upd]
                sel[upd] = (w, a)
        self.groups = []
        for w in self.widths:
            cols = np.where(sel[:, 0] == w)[0]
            if len(cols):
                s, U, UtY = store[w]
                self.groups.append((w, cols, U @ (UtY[:, cols] / (s[:, None] + sel[cols, 1][None, :]))))
        self.sel = sel
        return self

    def predict(self, Zn):
        D2 = self._d2(Zn, self.Z)
        out = np.tile(self.mu, (len(Zn), 1))
        for w, cols, coef in self.groups:
            out[:, cols] += np.exp(-D2 / (w * self.med)) @ coef
        return out


class BasisRidge:
    """多输出岭回归；目标先旋转到给定正交基 U（评分卡图的拉普拉斯特征基），逐分量按留一误差选正则强度，再旋回。U=None 即普通岭回归。"""

    def __init__(self, U=None):
        self.U = U

    def fit(self, Z, Y):
        self.m = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(Z, Y if self.U is None else Y @ self.U)
        return self

    def predict(self, Z):
        P = self.m.predict(Z)
        return P if self.U is None else P @ self.U.T

    def coef(self):
        return self.m.coef_ if self.U is None else self.U @ self.m.coef_


def _proba(model, Z, C):
    P = np.zeros((len(Z), C))
    P[:, model.classes_] = model.predict_proba(Z)
    return P


def _bin_proba(model, Z):
    """二分类概率（训练折里若只有一类则返回常数）"""
    if len(model.classes_) == 1:
        return np.full(len(Z), float(model.classes_[0]))
    return model.predict_proba(Z)[:, list(model.classes_).index(1)]


# ---------------------------------------------------------------- 融合与校准工具
def convex_weights(comps, Y):
    """凸组合权重：min ||Y - sum_l w_l P_l||, w>=0, sum w=1（所有目标共用一组权重）"""
    A = np.stack([p.ravel() for p in comps], 1)
    b = Y.ravel()
    M = 1e3 * np.sqrt(len(b))
    w = nnls(np.vstack([A, M * np.ones((1, A.shape[1]))]), np.r_[b, M])[0]
    return w / w.sum()


def simplex_grid(k, step=0.1):
    n = int(round(1 / step))
    out = []

    def rec(pre, left):
        if len(pre) == k - 1:
            out.append(pre + [left])
            return
        for i in range(left + 1):
            rec(pre + [i], left - i)

    rec([], n)
    return np.array(out) / n


def prob_weights(Plist, onehot):
    """概率融合权重：在单纯形网格上最小化对数损失。Plist 的元素形状与 onehot 相同。"""
    G = simplex_grid(len(Plist))
    best = (np.inf, None)
    for w in G:
        P = sum(wi * p for wi, p in zip(w, Plist))
        ll = -np.mean(np.sum(onehot * np.log(np.clip(P, EPS, 1)), axis=-1))
        if ll < best[0] - 1e-12:
            best = (ll, w)
    return best[1]


def ivap(s_cal, y_cal, s):
    """归纳式 Venn–Abers：把待测得分分别标成 0 和 1 并入校准集做保序回归，得到 (p0, p1)"""
    out = []
    for lab in (0.0, 1.0):
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(np.r_[s_cal, s], np.r_[y_cal, lab])
        out.append(float(iso.predict([s])[0]))
    return out


def merge_va(p0, p1):
    """交叉 Venn–Abers 的合并（几何平均；Vovk, Petej & Fedorova 2015）"""
    g1 = np.exp(np.mean(np.log(np.clip(p1, EPS, 1))))
    g0 = np.exp(np.mean(np.log(np.clip(1 - np.asarray(p0), EPS, 1))))
    return g1 / (g0 + g1)


# ---------------------------------------------------------------- 预警模型
class WarningModel:
    def __init__(
        self,
        Rp,
        sens,
        faults,
        inner=5,
        seed=0,
        alpha=0.10,
        n_trees=300,
        use_card=True,
        augment=0,
        aug_rates=(0.3, 0.5, 0.7),
        reg_use=("et", "krr", "card", "style"),
        gamma=None,
    ):
        self.Rp, self.sens, self.faults = Rp, list(sens), list(faults)
        self.inner, self.seed, self.alpha, self.n_trees = inner, seed, alpha, n_trees
        self.U = card_graph(self.sens)[1] if use_card else None
        self.augment, self.aug_rates, self.reg_use = augment, aug_rates, tuple(reg_use)
        self.fj = [self.sens.index(f) for f in self.faults]
        self.gamma = gamma  # 相关结构的收缩强度（只用于实测信息保留率时重估各内层折的相关阵）

    # ---- 训练
    def fit(self, X, Y, style, Ef, n_class):
        """X: 化合物(附件 1 的原值; 模型只用各字段在训练库内的秩, 对单调变换不变; 可含原生缺失)；Y: 感官(n×T)；style: 整数编码；Ef: 各口径下五项缺陷各自是否超阈(n×nE×5, 0/1)，"任一超阈"由它取并得到"""
        self.X, self.Y, self.style, self.Ef, self.C = X, Y, np.asarray(style), np.asarray(Ef, float), n_class
        self.E = self.Ef.max(2)
        self.cp = Completer(self.Rp).fit(X)
        self.Z = self.cp.complete(self.cp.scores(X))
        n = len(X)
        rng = np.random.default_rng(self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.fold = np.zeros(n, int)
            for k, (_, va) in enumerate(StratifiedKFold(self.inner, shuffle=True, random_state=self.seed).split(self.Z, self.style)):
                self.fold[va] = k
            self.cvc = []  # 各内层折自己的补全器与留出样本：按缺失模式实测信息保留率
            if self.gamma is not None:
                for k in range(self.inner):
                    Ck = Completer(shrink(spearman(X[self.fold != k]), self.gamma)).fit(X[self.fold != k])
                    Zv = Ck.scores(X[self.fold == k])
                    self.cvc.append((Ck, np.nan_to_num(Zv), ~np.isnan(Zv)))
            self.models = []
            for k in range(self.inner):
                tr = np.where(self.fold != k)[0]
                Z, Yk, sk, Ek = self.Z[tr], Y[tr], self.style[tr], self.E[tr]
                Za, Ya, sa, Ea = Z, Yk, sk, Ek
                if self.augment:  # 缺失增强训练（只用于树模型）：把训练样本随机遮挡并补全后的副本并入训练集；
                    Zs = [Z]  # 岭回归/核岭回归/判别分析按留一误差选正则，副本会造成留一泄漏，故仍只用完整样本
                    for r in self.aug_rates:
                        for _ in range(self.augment):
                            Zm = Z.copy()
                            Zm[rng.random(Z.shape) < r] = np.nan
                            Zs.append(self.cp.complete(Zm))
                    rep = len(Zs)
                    Za = np.vstack(Zs)
                    Ya = np.tile(Yk, (rep, 1))
                    sa = np.tile(sk, rep)
                    Ea = np.tile(Ek, (rep, 1))
                m = dict(et=ETReg(self.n_trees, self.seed + k).fit(Za, Ya), krr=KRR().fit(Z, Yk), card=BasisRidge(self.U).fit(Z, Yk))
                m["c_et"] = ExtraTreesClassifier(
                    400, max_features="sqrt", class_weight="balanced_subsample", n_jobs=2, random_state=self.seed + k
                ).fit(Za, sa)
                m["c_lda"] = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Z, sk)
                m["c_lr"] = LogisticRegression(C=0.1, max_iter=500).fit(Z, sk)
                m["f_et"] = [
                    ExtraTreesClassifier(300, max_features="sqrt", min_samples_leaf=2, n_jobs=2, random_state=self.seed + k).fit(Za, Ea[:, e])
                    for e in range(Ek.shape[1])
                ]
                m["f_lr"] = [
                    LogisticRegression(C=0.02, max_iter=300).fit(Z, Ek[:, e]) if len(np.unique(Ek[:, e])) > 1 else None for e in range(Ek.shape[1])
                ]
                cnt = np.bincount(self.style[tr], minlength=n_class).astype(float)
                S = np.zeros((n_class, Y.shape[1]))
                np.add.at(S, self.style[tr], Y[tr])
                m["means"] = (S + 2.0 * Y[tr].mean(0)) / (cnt[:, None] + 2.0)  # 风格均值向总体均值收缩(伪样本数2)
                for key in ("c_et",):
                    m[key].n_jobs = 1
                m["et"].m.n_jobs = 1
                for f in m["f_et"]:
                    f.n_jobs = 1
                self.models.append(m)
        # 完整数据上的留出分量 -> 融合权重
        comp = self._oof_components(self.Z)
        oh = np.eye(n_class)[self.style]
        self.w_cls = prob_weights([comp["c_et"], comp["c_lda"], comp["c_lr"]], oh)
        pc = self._fuse_cls(comp)
        comp["style"] = np.stack([pc[i] @ self.models[self.fold[i]]["means"] for i in range(n)])
        self.w_reg = convex_weights([comp[k] for k in self.reg_use], Y)
        oof = self._fuse_reg(comp)
        # 预测分布路线：缺陷属性的留出残差向量（五维联合）构成经验预测分布；阈值取附件4量纲上把该缺陷"超阈/未超阈"分得最开的切点
        nE = self.Ef.shape[1]
        self.bank = (Y - oof)[:, self.fj]
        self.tau = np.full((nE, len(self.fj)), np.inf)
        for e in range(nE):
            for q, j in enumerate(self.fj):
                y = self.Ef[:, e, q]
                v = Y[:, j]
                if 0 < y.sum() < n:
                    o = np.argsort(v)
                    vs, ys = v[o], y[o]
                    cuts = (vs[1:] + vs[:-1]) / 2
                    tp = ys[::-1].cumsum()[::-1][1:]
                    fp = (1 - ys)[::-1].cumsum()[::-1][1:]
                    self.tau[e, q] = cuts[np.argmax(tp / y.sum() - fp / (n - y.sum()))]
        comp["f_rt"] = self._route(oof)[0]
        self.w_flt = [
            prob_weights([np.c_[1 - comp[k][:, e], comp[k][:, e]] for k in ("f_et", "f_lr", "f_rt")], np.c_[1 - self.E[:, e], self.E[:, e]])
            for e in range(self.E.shape[1])
        ]
        self.oof0 = dict(reg=oof, cls=pc, flt=self._fuse_flt(comp), comp={k: comp[k] for k in ("et", "krr", "card", "style")})
        return self

    def info_cv(self, m):
        """信息保留率（实测口径）：把缺失模式 m 施加到各内层折的留出样本上，用该折之外的样本估计的相关结构补全，
        被遮字段的留出重构 R^2（负值按 0 计）与已测字段（记 1）在全部字段上取平均。没有给定 gamma 时退回模型自报口径。"""
        if not m.any():
            return 1.0
        if m.all():
            return 0.0
        if not self.cvc:
            return self.cp.info_retention(m)
        sse = np.zeros(int(m.sum()))
        sst = np.zeros(int(m.sum()))
        for Ck, Zv, ok in self.cvc:
            T, okm = Zv[:, m], ok[:, m]
            Zh = Zv[:, ~m] @ Ck.gain(m)
            sse += np.where(okm, (Zh - T) ** 2, 0.0).sum(0)
            sst += np.where(okm, T**2, 0.0).sum(0)
        r2 = np.clip(1 - sse / np.maximum(sst, 1e-9), 0, 1)
        return float(((~m).sum() + r2.sum()) / len(m))

    # ---- 分量与融合
    def _components(self, k, Z):
        m = self.models[k]
        out = dict(et=m["et"].predict(Z), krr=m["krr"].predict(Z), card=m["card"].predict(Z))
        out["c_et"] = _proba(m["c_et"], Z, self.C)
        out["c_lda"] = _proba(m["c_lda"], Z, self.C)
        out["c_lr"] = _proba(m["c_lr"], Z, self.C)
        out["f_et"] = np.stack([_bin_proba(f, Z) for f in m["f_et"]], 1)
        out["f_lr"] = np.stack([_bin_proba(f, Z) if f is not None else out["f_et"][:, e] for e, f in enumerate(m["f_lr"])], 1)
        return out

    def _oof_components(self, Z):
        n = len(Z)
        parts = {}
        for k in range(self.inner):
            va = np.where(self.fold == k)[0]
            c = self._components(k, Z[va])
            for key, v in c.items():
                if key not in parts:
                    parts[key] = np.zeros((n,) + v.shape[1:])
                parts[key][va] = v
        return parts

    def _fuse_cls(self, c):
        return sum(w * c[k] for w, k in zip(self.w_cls, ("c_et", "c_lda", "c_lr")))

    def _fuse_reg(self, c):
        return sum(w * c[k] for w, k in zip(self.w_reg, self.reg_use))

    def _fuse_flt(self, c):
        return np.stack([sum(w * c[k][:, e] for w, k in zip(self.w_flt[e], ("f_et", "f_lr", "f_rt"))) for e in range(self.E.shape[1])], 1)

    def _route(self, pred):
        """预测分布路线：把留出残差向量加到预测上，统计越过阈值的比例。返回 (任一缺陷的概率 n×nE, 各缺陷的概率 n×nE×5)"""
        P = pred[:, self.fj]
        ex = (P[:, None, None, :] + self.bank[None, :, None, :]) >= self.tau[None, None, :, :]  # (n, 残差库, 口径, 缺陷)
        return ex.any(3).mean(1), ex.mean(1)

    def _full(self, k, Z):
        c = self._components(k, Z)
        pc = self._fuse_cls(c)
        c["style"] = pc @ self.models[k]["means"]
        reg = self._fuse_reg(c)
        c["f_rt"], pk = self._route(reg)
        return dict(reg=reg, cls=pc, flt=self._fuse_flt(c), pk=pk, comp={q: c[q] for q in ("et", "krr", "card", "style")})

    # ---- 预测
    def predict(self, Xnew, matched=True, chunk=40):
        """Xnew: 新批次的化合物(与附件 1 同量纲)，没测的项为 NaN。matched=False 时用完整数据的留出残差校准（消融：忽略缺失的常规保形）。"""
        Zs = self.cp.scores(Xnew)
        M = np.isnan(Zs)
        n, T = len(Xnew), self.Y.shape[1]
        nE = self.E.shape[1]
        K = self.inner
        a = self.alpha
        ntr = len(self.Y)
        _, inv = np.unique(np.packbits(M, axis=1), axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        G = inv.max() + 1
        res = dict(
            pred=np.zeros((n, T)),
            lo=np.zeros((n, T)),
            hi=np.zeros((n, T)),
            pstyle=np.zeros((n, self.C)),
            sset=np.zeros((n, self.C), bool),
            pfault=np.zeros((n, nE)),
            p0=np.zeros((n, nE)),
            p1=np.zeros((n, nE)),
            praw=np.zeros((n, nE)),
            pk=np.zeros((n, nE, len(self.fj))),
            info=np.zeros(n),
            nmiss=M.sum(1),
            comp={q: np.zeros((n, T)) for q in ("et", "krr", "card", "style")},
        )
        jl = int(np.floor(a * (ntr + 1)))
        ju = int(np.ceil((1 - a) * (ntr + 1)))
        order = np.argsort(self.fold, kind="stable")
        cnt = np.bincount(self.fold, minlength=K)
        for g0 in range(0, G, chunk):
            gs = list(range(g0, min(G, g0 + chunk)))
            rows = [np.where(inv == g)[0] for g in gs]
            masks = [M[r[0]] for r in rows]
            Znew = [self.cp.complete(Zs[r]) for r in rows]
            Ztr = [self.cp.apply_mask(self.Z, m) if (matched and m.any()) else None for m in masks]
            outs = []  # outs[k] = (各模式的留出部分, 各模式的新样本部分)
            for k in range(K):
                va = np.where(self.fold == k)[0]
                blocks = [z[va] for z in Ztr if z is not None] + Znew
                f = self._full(k, np.vstack(blocks))
                pos = 0
                cal = []
                new = []
                for z in Ztr:
                    if z is None:
                        cal.append(None)
                    else:
                        cal.append({q: (f[q][pos : pos + len(va)] if q != "comp" else None) for q in f})
                        pos += len(va)
                for z in Znew:
                    new.append(
                        {q: (f[q][pos : pos + len(z)] if q != "comp" else {c: v[pos : pos + len(z)] for c, v in f["comp"].items()}) for q in f}
                    )
                    pos += len(z)
                outs.append((va, cal, new))
            for gi, r in enumerate(rows):
                m = masks[gi]
                use0 = Ztr[gi] is None
                oreg = self.oof0["reg"].copy() if use0 else np.zeros((ntr, T))
                ocls = self.oof0["cls"].copy() if use0 else np.zeros((ntr, self.C))
                oflt = self.oof0["flt"].copy() if use0 else np.zeros((ntr, nE))
                if not use0:
                    for va, cal, _ in outs:
                        oreg[va], ocls[va], oflt[va] = cal[gi]["reg"], cal[gi]["cls"], cal[gi]["flt"]
                R = np.abs(self.Y - oreg)
                Pk = np.stack([o[2][gi]["reg"] for o in outs])
                Ck = np.stack([o[2][gi]["cls"] for o in outs])
                Fk = np.stack([o[2][gi]["flt"] for o in outs])  # (K, n_g, ·)
                res["pred"][r] = Pk.mean(0)
                res["pstyle"][r] = Ck.mean(0)
                res["praw"][r] = Fk.mean(0)
                res["info"][r] = self.info_cv(m)
                res["pk"][r] = np.mean([o[2][gi]["pk"] for o in outs], 0)
                for q in res["comp"]:
                    res["comp"][q][r] = np.mean([o[2][gi]["comp"][q] for o in outs], 0)
                # CV+ 区间
                Pi = Pk[self.fold]  # (ntr, n_g, T)
                lo = np.sort(Pi - R[:, None, :], axis=0)
                hi = np.sort(Pi + R[:, None, :], axis=0)
                res["lo"][r] = lo[jl - 1] if jl >= 1 else -np.inf
                res["hi"][r] = hi[ju - 1] if ju <= ntr else np.inf
                # 交叉保形预测集（非符合度 = 1 - 真实风格的概率）
                s_cal = 1 - ocls[np.arange(ntr), self.style]
                pv = np.zeros((len(r), self.C))
                for k in range(K):
                    sc = np.sort(s_cal[self.fold == k])
                    pv += len(sc) - np.searchsorted(sc, 1 - Ck[k], side="left")
                res["sset"][r] = (pv + 1) / (ntr + 1) > a
                # 交叉 Venn–Abers
                for e in range(nE):
                    for t, i in enumerate(r):
                        pp = np.array([ivap(oflt[self.fold == k, e], self.E[self.fold == k, e], Fk[k, t, e]) for k in range(K)])
                        res["p0"][i, e] = 1 - np.exp(np.mean(np.log(np.clip(1 - pp[:, 0], EPS, 1))))
                        res["p1"][i, e] = np.exp(np.mean(np.log(np.clip(pp[:, 1], EPS, 1))))
                        res["pfault"][i, e] = merge_va(pp[:, 0], pp[:, 1])  # 区间取 (1-GM(1-p0), GM(p1))
        return res

    def next_assays(self, x, names, top=3):
        """补测建议：用图基岭回归的系数作线性代理，计算"再测一项"能消去的预测方差（全部感官属性求和），取最大的几项"""
        z = self.cp.scores(x[None, :])[0]
        m = np.isnan(z)
        if not m.any():
            return []
        B = np.mean([mm["card"].coef() for mm in self.models], 0)
        S = self.cp.cond_cov(m)
        BS = B[:, m] @ S
        gain = (BS**2).sum(0) / np.clip(np.diag(S), 1e-9, None)
        idx = np.where(m)[0][np.argsort(-gain)[:top]]
        return [(names[j], float(g)) for j, g in zip(idx, np.sort(gain)[::-1][:top])]
