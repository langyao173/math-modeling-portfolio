"""问题二：逐属性的缺失退化。

把每次重复的 5 折留出预测拼回全部 250 款酒，按属性计算 R²，对本文的相关结构补全与五种对照填补
（同一批模型、同一批缺失掩码，即 imp 一组运行）比较缺失 30/50/70% 时相对无缺失的逐属性 R² 变化。
输出 q2/imp_attr_r2.csv（逐重复、逐情形、逐属性的 R²）与 q2/imp_attr_r2.json（各方法的分位数与跌幅超过 0.1 的属性占比）。
"""

import json, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q2_eval as E

METHODS = ["", "@knn_z", "@iter_z", "@knn", "@iter", "@median", "@unmatched"]
LEVELS = (30, 50, 70)


def _pooled(tag, rep, name, n, res):
    G = None
    for f in range(5):
        z = np.load(f"{res}/pred/{tag}_r{rep}f{f}.npz")
        v = z[f"{name}|pred"]
        if G is None:
            G = np.zeros((n,) + v.shape[1:], v.dtype)
        G[z["te"]] = v
    return G


def run(res="q2", tag="imp", reps=(0, 1, 2), drop=0.1):
    P = E.prepare()
    Y, t40, sens = P["Y"], P["t40"], P["sens"]
    n = len(Y)
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    rows = []
    for rep in reps:
        names = ["mcar00"] + [f"mcar{lv}_d0{m}" for lv in LEVELS for m in METHODS]
        for nm in names:
            r2 = 1 - ((Y - _pooled(tag, rep, nm, n, res)) ** 2).sum(0) / sst
            for j in t40:
                rows.append((rep, nm, sens[j], float(r2[j])))
    D = pd.DataFrame(rows, columns=["rep", "scenario", "attribute", "r2"])
    D.to_csv(f"{res}/imp_attr_r2.csv", index=False)

    # 与汇总表核对：逐属性 R² 的 40 项均值、三次重复平均，应等于 imp_summary 的宏 R²
    S = pd.read_csv(f"{res}/{tag}_summary.csv").set_index("group")
    macro = D.groupby(["scenario", "rep"]).r2.mean().groupby("scenario").mean()
    for lv in LEVELS:
        for m in METHODS:
            key = f"mcar{lv}{m}" if m else f"mcar{lv}"
            assert abs(macro[f"mcar{lv}_d0{m}"] - S.loc[key, "r2_t40"]) < 1e-6, key
    assert abs(macro["mcar00"] - S.loc["mcar00", "r2_t40"]) < 1e-6

    base = D[D.scenario == "mcar00"].set_index(["rep", "attribute"]).r2
    out = dict(n_attr=len(t40), reps=len(reps), drop=drop, methods={})
    for m in METHODS:
        key = m.lstrip("@") or "copula"
        out["methods"][key] = {}
        for lv in LEVELS:
            d = (D[D.scenario == f"mcar{lv}_d0{m}"].set_index(["rep", "attribute"]).r2 - base).values
            out["methods"][key][str(lv)] = dict(
                mean=float(d.mean()),
                q05=float(np.quantile(d, 0.05)),
                q50=float(np.median(d)),
                q95=float(np.quantile(d, 0.95)),
                frac_drop=float(np.mean(d < -drop)),
            )
    json.dump(out, open(f"{res}/imp_attr_r2.json", "w"), ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":
    o = run()
    print({k: round(v["70"]["frac_drop"], 3) for k, v in o["methods"].items()})
