"""问题二：重复分层交叉验证下的评估（四档缺失率 + 整块缺失 + 消融/对照），以及指标汇总。

外层：contract/folds.csv 的 3 次重复 × 5 折；每个外层训练折内再做 5 折（交叉装袋 + CV+）。
缺失只施加在测试批次上（训练库完整）：逐样本、逐单元格独立的随机缺失（MCAR），缺失率 30%/50%/70%，每档 draws 次；
整块缺失：只测 23 项常规理化与顶空指标（缺 208 项）/ 只测附件8定标表里的 70 项（缺 161 项）/ 没测酒花香气物 / 没测酵母代谢物 / 没测酒花与香料。
mnar=True 时另加“取值相关缺失（左删失）”的压力测试情景。
相关结构在每个外层训练折内重估（附件2含测试酒，直接用会泄漏）；corr="file" 时改用附件2，corr="mix" 为等样本量的泄漏对照，二者用于量化这一泄漏。
"""

import os, sys, json, time, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc, q2_core as qc

RATES = (0.3, 0.5, 0.7)
# 论文用到的两组评估配置（run_all.py 与 reproduce_check.py 共用）
MAIN = dict(draws=3, augment=1)  # 主评估 tag="main"：四档随机缺失（每档 3 次抽样）+ 五种整块缺失
IMP = dict(draws=1, blocks=False, ablate=("unmatched",), imputers=("median", "knn", "iter", "knn_z", "iter_z"), augment=1)
# 方法对照 tag="imp"：每档缺失率一次抽样；本文方法、常规校准与五种对照填补共用同一批缺失掩码（与结构消融所用的掩码相同）


def prepare():
    D = fc.load()
    chem, sens = D["chem"], D["sens"]
    X = D["X"][chem].values.astype(float)
    Y = D["Y"][sens].values.astype(float)
    raw = D["raw_mean"].values.astype(float)
    styles = sorted(pd.unique(D["style"]))
    code = np.array([styles.index(s) for s in D["style"]])
    fj = [sens.index(f) for f in fc.FAULTS]
    # 缺陷事件的四种口径: 0–6 卡面均分任一≥1.5(主口径) / 附件4标准化得分任一>1(仅用附件的并行口径) / 卡面≥1.0 / 卡面≥2.0(阈值敏感性)
    Ef = np.stack([raw[:, fj] >= 1.5, Y[:, fj] > 1.0, raw[:, fj] >= 1.0, raw[:, fj] >= 2.0], 1).astype(float)
    E = Ef.max(2)  # Ef: (n, 口径, 五项缺陷)
    folds = (
        pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "contract", "folds.csv"))
        .set_index("beer")
        .reindex(D["X"].beer.values)
    )
    meta = D["meta"]
    blocks = {
        "blk_routine23": (meta.calibrated.values != "yes"),
        "blk_calibrated70": ~meta.calibrated_sheet_available.values.astype(bool),
        "blk_no_hops": (meta.origin_paper.values == "Hops"),
        "blk_no_yeast": (meta.origin_paper.values == "Yeast"),
        "blk_no_hops_spices": np.isin(meta.origin_paper.values, ["Hops", "Spices"]),
    }
    return dict(
        D=D,
        chem=chem,
        sens=sens,
        X=X,
        Y=Y,
        raw=raw,
        styles=styles,
        code=code,
        fj=fj,
        E=E,
        Ef=Ef,
        folds=folds,
        blocks=blocks,
        t40=[sens.index(s) for s in D["T40B"]],
        names=list(meta.chemical_name_short.values),
    )


def fit_model(P, tr, corr="fold", seed=0, te=None, gamma=None, **kw):
    """corr="fold": 相关结构只用训练折重估（主口径）；"file": 直接用附件2（含测试酒，样本量也更大）；
    "mix": 等样本量的泄漏对照——测试酒 + 随机抽取的训练酒，合计与训练折同样多，用来把“含测试酒”与“样本更多”两种效应分开。
    收缩强度 gamma 一律只用训练折选定（q2_core.select_gamma）；显式给出 gamma 时用给定值（敏感性分析）。"""
    g, _ = qc.select_gamma(P["X"][tr], seed=seed) if gamma is None else (gamma, None)
    if corr == "fold":
        Rp = qc.latent_corr(P["X"][tr], gamma=g)
    elif corr == "file":
        Rp = fc.copula_corr(P["D"]["C2"], list(P["D"]["meta"].matrix2_name), gamma=g)
    elif corr == "mix":
        keep = np.random.default_rng(seed + 77).choice(tr, len(tr) - len(te), replace=False)
        Rp = qc.latent_corr(P["X"][np.r_[keep, te]], gamma=g)
    else:
        raise ValueError(corr)
    m = qc.WarningModel(Rp, P["sens"], fc.FAULTS, seed=seed, gamma=g, **kw).fit(P["X"][tr], P["Y"][tr], P["code"][tr], P["Ef"][tr], len(P["styles"]))
    return m


def baseline_impute(kind, Xtr, Xm, seed=0, cache=None):
    """对照填补。median / knn / iter：直接在附件 1 的原尺度上做中位数、K 近邻、迭代回归（贝叶斯岭）填补，即拿到数据后的常规做法；
    knn_z / iter_z：同样的 K 近邻与迭代回归，但放在正态分数空间里做（与 Copula 补全相同的边际变换），填补值再按训练集分位数还原，
    用来把“边际变换”与“相关结构的用法”两种差别分开。原生缺失先用训练集中位数（正态分数空间为 0）补；拟合好的填补器按折缓存。"""
    cache = {} if cache is None else cache
    if kind in ("knn_z", "iter_z"):
        if "zc" not in cache:
            C = qc.Completer(None).fit(Xtr)
            cache["zc"] = (C, np.nan_to_num(C.scores(Xtr)))
        C, Zt = cache["zc"]
        if kind not in cache:
            if kind == "knn_z":
                cache[kind] = KNNImputer(n_neighbors=10, weights="distance").fit(Zt)
            else:
                from sklearn.experimental import enable_iterative_imputer  # noqa
                from sklearn.impute import IterativeImputer

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cache[kind] = IterativeImputer(max_iter=5, sample_posterior=False, random_state=seed, n_nearest_features=40).fit(Zt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Zi = cache[kind].transform(C.scores(Xm))
        out = Xm.copy()
        miss = np.isnan(Xm)
        for j in np.where(miss.any(0))[0]:
            out[miss[:, j], j] = np.quantile(C.mg[j], norm.cdf(Zi[miss[:, j], j]))
        return out
    if "base" not in cache:
        med = np.nanmedian(Xtr, 0)
        Xt = np.where(np.isnan(Xtr), med, Xtr)
        sd = Xt.std(0)
        sd[sd == 0] = 1
        cache["base"] = (med, Xt, Xt.mean(0), sd)
    med, Xt, mu, sd = cache["base"]
    if kind == "median":
        return np.where(np.isnan(Xm), med, Xm)
    if kind == "knn":
        if "knn" not in cache:
            cache["knn"] = KNNImputer(n_neighbors=10, weights="distance").fit((Xt - mu) / sd)
        return cache["knn"].transform((Xm - mu) / sd) * sd + mu
    if kind == "iter":
        from sklearn.experimental import enable_iterative_imputer  # noqa
        from sklearn.impute import IterativeImputer

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if "iter" not in cache:
                cache["iter"] = IterativeImputer(max_iter=5, sample_posterior=False, random_state=seed, n_nearest_features=40).fit(Xt)
            return cache["iter"].transform(Xm)
    raise ValueError(kind)


def run(
    tag="main",
    reps=(0, 1, 2),
    folds=range(5),
    draws=1,
    corr="fold",
    out="q2",
    blocks=True,
    ablate=(),
    imputers=(),
    verbose=True,
    rates=RATES,
    mnar=False,
    **kw,
):
    P = prepare()
    os.makedirs(f"{out}/pred", exist_ok=True)
    t0 = time.time()
    log = []
    for rep in reps:
        for f in folds:
            path = f"{out}/pred/{tag}_r{rep}f{f}.npz"
            if os.path.exists(path):
                continue
            fv = P["folds"][f"rep{rep}"].values
            tr, te = np.where(fv != f)[0], np.where(fv == f)[0]
            t1 = time.time()
            m = fit_model(P, tr, corr=corr, seed=1000 * rep + f, te=te, **kw)
            tfit = time.time() - t1
            rng = np.random.default_rng(20261204 + 100 * rep + f)
            Xte = P["X"][te]
            sc = {"mcar00": Xte}
            for r in rates:
                for d in range(draws):
                    Xm = Xte.copy()
                    Xm[rng.random(Xte.shape) < r] = np.nan
                    sc[f"mcar{int(r * 100)}_d{d}"] = Xm
            if blocks:
                for b, mask in P["blocks"].items():
                    Xm = Xte.copy()
                    Xm[:, mask] = np.nan
                    sc[b] = Xm
            if mnar:  # 失效情形的压力测试：缺失与取值有关（左删失）——低于训练库 30% 分位数的检测项不报出；
                q30 = np.nanquantile(P["X"][tr], 0.30, axis=0)
                lo = np.nanmin(P["X"][tr], axis=0)
                cens = Xte < q30  # 对照处理：这些项按检出下限报出（填入训练库最小值），而不是留空
                Xm = Xte.copy()
                Xm[cens] = np.nan
                sc["mnar_low30"] = Xm
                Xf = Xte.copy()
                Xf[cens] = np.broadcast_to(lo, Xte.shape)[cens]
                sc["mnar_low30_floor"] = Xf
            S = dict(te=te, w_reg=m.w_reg, w_cls=m.w_cls, w_flt=np.array(m.w_flt), gamma=np.array(m.gamma))
            t1 = time.time()
            cache = {}

            def put(name, r):
                for k in ("pred", "lo", "hi", "pstyle", "sset", "pfault", "p0", "p1", "praw", "pk", "info", "nmiss"):
                    S[f"{name}|{k}"] = r[k].astype(np.float32) if r[k].dtype != bool else r[k]
                for k, v in r["comp"].items():
                    S[f"{name}|c_{k}"] = v.astype(np.float32)

            for name, Xs in sc.items():
                put(name, m.predict(Xs))
                if name != "mcar00" and name.endswith("_d0") or name.startswith("blk") or name == "mnar_low30":
                    if "unmatched" in ablate:
                        put(name + "@unmatched", m.predict(Xs, matched=False))
                    for kind in imputers:
                        put(name + "@" + kind, m.predict(baseline_impute(kind, P["X"][tr], Xs, seed=f, cache=cache), matched=False))
            np.savez_compressed(path, **S)
            log.append(dict(rep=rep, fold=f, fit_s=tfit, predict_s=time.time() - t1))
            if verbose:
                msg = "%s rep%d fold%d: fit %.0fs predict %.0fs total %.0fs" % (tag, rep, f, tfit, time.time() - t1, time.time() - t0)
                print(msg, "w_reg", np.round(m.w_reg, 2), "w_cls", np.round(m.w_cls, 2), flush=True)
    return log


# ---------------------------------------------------------------- 指标
def ece(p, y, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    q[-1] += 1e-9
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def metrics_one(P, parts, name):
    """把一次重复的各折拼成全体 250 款酒的留出预测，再算指标。parts: 该重复各折的 npz 字典列表"""
    n = len(P["Y"])
    T = P["Y"].shape[1]
    G = {
        k: None
        for k in ("pred", "lo", "hi", "pstyle", "sset", "pfault", "p0", "p1", "praw", "pk", "info", "nmiss", "c_et", "c_krr", "c_card", "c_style")
    }
    for z in parts:
        te = z["te"]
        for k in G:
            v = z[f"{name}|{k}"]
            if G[k] is None:
                G[k] = np.zeros((n,) + v.shape[1:], dtype=v.dtype)
            G[k][te] = v
    Y, t40 = P["Y"], P["t40"]
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    r2 = lambda pr: 1 - ((Y - pr) ** 2).sum(0) / sst
    R2 = r2(G["pred"])
    cov = (Y >= G["lo"]) & (Y <= G["hi"])
    out = dict(
        scenario=name,
        miss_rate=float(G["nmiss"].mean() / P["X"].shape[1]),
        info=float(G["info"].mean()),
        r2_t40=float(R2[t40].mean()),
        r2_all50=float(R2.mean()),
        rmse_t40=float(np.sqrt(((Y - G["pred"]) ** 2)[:, t40].mean())),
        mae_t40=float(np.abs(Y - G["pred"])[:, t40].mean()),
        cover_t40=float(cov[:, t40].mean()),
        cover_min_attr=float(cov[:, t40].mean(0).min()),
        width_t40=float((G["hi"] - G["lo"])[:, t40].mean()),
    )
    for k in ("et", "krr", "card", "style"):
        out[f"r2_t40_{k}"] = float(r2(G[f"c_{k}"])[t40].mean())
    code = P["code"]
    ps = G["pstyle"]
    top = np.argsort(-ps, 1)
    out.update(
        acc=float((top[:, 0] == code).mean()),
        top3=float((top[:, :3] == code[:, None]).any(1).mean()),
        f1_macro=float(f1_score(code, top[:, 0], average="macro")),
        logloss=float(-np.log(np.clip(ps[np.arange(n), code], 1e-6, 1)).mean()),
        set_cover=float(G["sset"][np.arange(n), code].mean()),
        set_size=float(G["sset"].sum(1).mean()),
        set_empty=float((G["sset"].sum(1) == 0).mean()),
    )
    for e, lab in enumerate(("fault", "fault_std", "fault_ge10", "fault_ge20")):
        y = P["E"][:, e]
        p = G["pfault"][:, e]
        out.update(
            {
                f"{lab}_auc": float(roc_auc_score(y, p)),
                f"{lab}_ap": float(average_precision_score(y, p)),
                f"{lab}_brier": float(((p - y) ** 2).mean()),
                f"{lab}_ece": ece(p, y),
                f"{lab}_auc_raw": float(roc_auc_score(y, G["praw"][:, e])),
                f"{lab}_brier_raw": float(((G["praw"][:, e] - y) ** 2).mean()),
                f"{lab}_ece_raw": ece(G["praw"][:, e], y),
                f"{lab}_va_width": float((G["p1"][:, e] - G["p0"][:, e]).mean()),
                f"{lab}_base": float(y.mean()),
                f"{lab}_brier_ref": float(y.mean() * (1 - y.mean())),
            }
        )
    for q, f in enumerate(fc.FAULTS):  # 主口径下各单项缺陷的判别力（事件数太少的不算）
        y = P["Ef"][:, 0, q]
        out[f"auc_{f}"] = float(roc_auc_score(y, G["pk"][:, 0, q])) if min(y.sum(), n - y.sum()) >= 5 else np.nan
    return out, G


def summarize(tag="main", reps=(0, 1, 2), out="q2"):
    P = prepare()
    rows = []
    for rep in reps:
        parts = [dict(np.load(f"{out}/pred/{tag}_r{rep}f{f}.npz")) for f in range(5)]
        names = sorted({k.split("|")[0] for k in parts[0] if "|" in k})
        for nm in names:
            r, _ = metrics_one(P, parts, nm)
            r["rep"] = rep
            rows.append(r)
    M = pd.DataFrame(rows)
    M.to_csv(f"{out}/{tag}_metrics_by_rep.csv", index=False)
    M["group"] = M.scenario.str.replace(r"_d\d+", "", regex=True)
    d0 = M[M.scenario.str.fullmatch(r"mcar\d+_d0")].copy()  # 本文方法在“与各对照处理相同的那一次缺失抽样”上的结果，供同掩码比较
    d0["group"] = d0.scenario.str.replace("_d0", "@d0", regex=False)
    M = pd.concat([M, d0], ignore_index=True)
    num = [c for c in M.columns if c not in ("scenario", "group", "rep")]
    S = M.groupby("group")[num].agg(["mean", "std"])
    S.columns = [f"{a}_{b}" if b == "std" else a for a, b in S.columns]
    S = S.reset_index()
    base = S[S.group == "mcar00"].iloc[0]
    for c, sign in (
        ("r2_t40", 1),
        ("r2_all50", 1),
        ("acc", 1),
        ("top3", 1),
        ("f1_macro", 1),
        ("fault_auc", 1),
        ("fault_std_auc", 1),
        ("rmse_t40", -1),
        ("fault_brier", -1),
        ("logloss", -1),
    ):
        S[f"degr_{c}"] = sign * (base[c] - S[c]) / abs(base[c])  # 退化率 = 相对 0% 缺失基线的性能损失比例（误差类指标取增加比例）
    S["degr_fault_auc_skill"] = ((base["fault_auc"] - 0.5) - (S["fault_auc"] - 0.5)) / (base["fault_auc"] - 0.5)
    S["width_ratio"] = S["width_t40"] / base["width_t40"]
    S.to_csv(f"{out}/{tag}_summary.csv", index=False)
    return M, S


if __name__ == "__main__":
    run()
    M, S = summarize()
    print(S.round(3).T.to_string())


def details(tag="main", reps=(0, 1, 2), out="q2"):
    """细表：逐属性精度与覆盖率、缺陷概率的可靠性分箱与预警阈值表、风格逐类召回、信息保留率与误差的关系"""
    P = prepare()
    Y, t40, sens = P["Y"], P["t40"], P["sens"]
    n = len(Y)
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    A, Rb, Al, St, Inf = [], [], [], [], []
    for rep in reps:
        parts = [dict(np.load(f"{out}/pred/{tag}_r{rep}f{f}.npz")) for f in range(5)]
        names = sorted({k.split("|")[0] for k in parts[0] if "|" in k and "@" not in k})
        for nm in names:
            _, G = metrics_one(P, parts, nm)
            grp = nm.split("_d")[0] if nm.startswith("mcar") else nm
            cov = (Y >= G["lo"]) & (Y <= G["hi"])
            r2 = 1 - ((Y - G["pred"]) ** 2).sum(0) / sst
            for j, s in enumerate(sens):
                A.append(
                    dict(
                        group=grp,
                        rep=rep,
                        scenario=nm,
                        attribute=s,
                        in_40=j in t40,
                        r2=r2[j],
                        rmse=float(np.sqrt(((Y[:, j] - G["pred"][:, j]) ** 2).mean())),
                        cover=cov[:, j].mean(),
                        width=(G["hi"] - G["lo"])[:, j].mean(),
                    )
                )
            y = P["E"][:, 0]
            p = G["pfault"][:, 0]
            q = np.quantile(p, np.linspace(0, 1, 6))
            q[-1] += 1e-9
            b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, 4)
            for k in range(5):
                if (b == k).any():
                    Rb.append(
                        dict(
                            group=grp,
                            rep=rep,
                            scenario=nm,
                            bin=k,
                            p_mean=p[b == k].mean(),
                            event_rate=y[b == k].mean(),
                            n=int((b == k).sum()),
                            p0=G["p0"][b == k, 0].mean(),
                            p1=G["p1"][b == k, 0].mean(),
                        )
                    )
            for thr in (y.mean(), 0.30, 0.40, 0.50):
                f = p >= thr
                Al.append(
                    dict(
                        group=grp,
                        rep=rep,
                        scenario=nm,
                        threshold=float(thr),
                        flagged=f.mean(),
                        recall=float(y[f].sum() / y.sum()),
                        precision=float(y[f].mean()) if f.any() else np.nan,
                        lift=float(y[f].mean() / y.mean()) if f.any() else np.nan,
                    )
                )
            pred = G["pstyle"].argmax(1)
            for c, s in enumerate(P["styles"]):
                m = P["code"] == c
                St.append(
                    dict(
                        group=grp,
                        rep=rep,
                        scenario=nm,
                        style=s,
                        n=int(m.sum()),
                        recall=float((pred[m] == c).mean()),
                        in_set=float(G["sset"][m, c].mean()),
                        set_size=float(G["sset"][m].sum(1).mean()),
                    )
                )
            err = np.sqrt(((Y - G["pred"]) ** 2)[:, t40].mean(1))
            Inf.append(
                pd.DataFrame(
                    dict(
                        group=grp,
                        rep=rep,
                        scenario=nm,
                        info=G["info"],
                        miss=G["nmiss"] / P["X"].shape[1],
                        rmse_row=err,
                        cover_row=cov[:, t40].mean(1),
                        acc_row=(pred == P["code"]).astype(float),
                    )
                )
            )
    g = lambda rows, keys: pd.DataFrame(rows).groupby(keys, sort=False).mean(numeric_only=True).reset_index().drop(columns=["rep"], errors="ignore")
    out_ = dict(
        attr=g(A, ["group", "attribute", "in_40"]),
        reliab=g(Rb, ["group", "bin"]),
        alarm=g(Al, ["group", "threshold"]),
        style=g(St, ["group", "style"]),
        info=pd.concat(Inf),
    )
    for k, v in out_.items():
        v.round(4).to_csv(f"{out}/{tag}_detail_{k}.csv", index=False)
    return out_
