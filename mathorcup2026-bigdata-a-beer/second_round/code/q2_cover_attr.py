"""问题二：覆盖率的两种分层检查。

(1) 逐属性：缺失 70% 时 40 项属性各自的 90% 区间覆盖率（imp 一组运行：同一批模型、同一批缺失掩码），
    比较本文的“相关结构补全 + 按缺失模式校准”、“相关结构补全 + 常规校准”与两种“填补 + 常规校准”；
    覆盖率在三次重复上合并（每项属性 3×250 个批次），并给出名义 90% 的二项 95% 容许带。
(2) 逐信息分层：本文方案在全部缺失情形（MCAR 三档×三次掩码与五种结构化检测方案，main 一组运行）下，
    按批次保留的信息量分层统计 40 项区间与风格预测集的覆盖率。
输出 q2/imp_attr_cover.csv、q2/cover_by_info.csv 与 q2/cover_strata.json。
"""

import json, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q2_eval as E

ATTR_SCHEMES = ["mcar00", "mcar70_d0", "mcar70_d0@unmatched", "mcar70_d0@knn_z", "mcar70_d0@median"]
MAIN_SCEN = ["mcar00"] + [f"mcar{lv}_d{d}" for lv in (30, 50, 70) for d in range(3)] + [
    "blk_routine23", "blk_calibrated70", "blk_no_hops", "blk_no_yeast", "blk_no_hops_spices"]
STRATA = [(0.0, 0.4, "＜0.4"), (0.4, 0.6, "0.4–0.6"), (0.6, 0.7, "0.6–0.7"), (0.7, 0.8, "0.7–0.8"), (0.8, 0.95, "0.8–0.95"), (0.95, 1.01, "≥0.95")]


def _pooled(tag, rep, name, key, n, res):
    G = None
    for f in range(5):
        z = np.load(f"{res}/pred/{tag}_r{rep}f{f}.npz")
        v = z[f"{name}|{key}"]
        if G is None:
            G = np.zeros((n,) + v.shape[1:], v.dtype)
        G[z["te"]] = v
    return G


def run(res="q2", reps=(0, 1, 2), nominal=0.90):
    P = E.prepare()
    Y, t40, sens, code = P["Y"], P["t40"], P["sens"], P["code"]
    n = len(Y)

    # (1) 逐属性
    rows = []
    for sc in ATTR_SCHEMES:
        hits = np.stack([((Y >= _pooled("imp", r, sc, "lo", n, res)) & (Y <= _pooled("imp", r, sc, "hi", n, res)))[:, t40] for r in reps])
        cov = hits.mean((0, 1))
        for j, c in zip(t40, cov):
            rows.append((sc, sens[j], float(c)))
    A = pd.DataFrame(rows, columns=["scheme", "attribute", "cover"])
    A.to_csv(f"{res}/imp_attr_cover.csv", index=False)
    m = len(reps) * n
    half = 1.96 * np.sqrt(nominal * (1 - nominal) / m)
    lo_band, hi_band = nominal - half, nominal + half
    S = pd.read_csv(f"{res}/imp_summary.csv").set_index("group")
    for sc in ATTR_SCHEMES[1:]:
        key = sc.replace("_d0", "") if "@" in sc else "mcar70"
        assert abs(A[A.scheme == sc].cover.mean() - S.loc[key, "cover_t40"]) < 1e-6, sc  # 与汇总表核对
    attr = {}
    for sc in ATTR_SCHEMES:
        c = A[A.scheme == sc].cover
        attr[sc] = dict(min=float(c.min()), n_below=int((c < lo_band).sum()), n_above=int((c > hi_band).sum()),
                        worst=A[A.scheme == sc].sort_values("cover").attribute.head(3).tolist())

    # (2) 逐信息分层（main 一组运行）
    rows = []
    for r in reps:
        for f in range(5):
            z = np.load(f"{res}/pred/main_r{r}f{f}.npz")
            te = z["te"]
            for sc in MAIN_SCEN:
                info = z[f"{sc}|info"]
                hit_iv = ((Y[te] >= z[f"{sc}|lo"]) & (Y[te] <= z[f"{sc}|hi"]))[:, t40].mean(1)
                ss = z[f"{sc}|sset"]
                hit_set = ss[np.arange(len(te)), code[te]]
                for i in range(len(te)):
                    rows.append((r, sc, int(te[i]), float(info[i]), float(hit_iv[i]), bool(hit_set[i]), int(ss[i].sum())))
    D = pd.DataFrame(rows, columns=["rep", "scenario", "beer", "info", "cover_iv", "cover_set", "set_size"])
    out = []
    for lo, hi, lab in STRATA:
        d = D[(D["info"] >= lo) & (D["info"] < hi)]
        k = len(d)
        p_set = d.cover_set.mean()
        out.append(dict(stratum=lab, lo=lo, hi=hi, n=k, info_mean=float(d["info"].mean()),
                        cover_iv=float(d.cover_iv.mean()), cover_iv_se=float(d.cover_iv.std(ddof=1) / np.sqrt(k)),
                        cover_set=float(p_set), cover_set_se=float(np.sqrt(p_set * (1 - p_set) / k)),
                        set_size=float(d.set_size.mean()),
                        scenarios=";".join(f"{s}:{c}" for s, c in d.scenario.value_counts().items())))
    B = pd.DataFrame(out)
    assert B.n.sum() == len(D)
    B.to_csv(f"{res}/cover_by_info.csv", index=False)
    J = dict(nominal=nominal, n_per_attr=m, band=[lo_band, hi_band], attr=attr,
             strata_cover_iv=[float(B.cover_iv.min()), float(B.cover_iv.max())],
             strata_cover_set=[float(B.cover_set.min()), float(B.cover_set.max())],
             strata_n=B.n.tolist(), strata=B.stratum.tolist())
    json.dump(J, open(f"{res}/cover_strata.json", "w"), ensure_ascii=False, indent=1)
    return J, B


if __name__ == "__main__":
    J, B = run()
    print(json.dumps(J["attr"], ensure_ascii=False))
    print(B[["stratum", "n", "cover_iv", "cover_set", "set_size"]])
