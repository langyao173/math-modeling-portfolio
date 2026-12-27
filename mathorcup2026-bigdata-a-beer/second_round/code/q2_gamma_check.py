"""问题二·收缩强度 gamma 的敏感性：只看补全本身。每个外层折用训练酒估计潜相关，把测试酒的检测项随机遮去 30%/50%/70%，
以条件均值补全，在正态分数空间里计算被遮去单元格的重构 R^2（实测）与模型隐含的可恢复方差比例；gamma 取若干个值。输出 q2/gamma_sensitivity.csv。"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc
import q2_core as qc
import q2_eval as qe


def run(out="q2", gammas=(0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60), rates=(0.3, 0.5, 0.7), rep=0):
    P = qe.prepare()
    X = P["X"]
    fv = P["folds"][f"rep{rep}"].values
    rows = []
    for f in range(5):
        tr, te = np.where(fv != f)[0], np.where(fv == f)[0]
        rng = np.random.default_rng(20261204 + f)
        masks = {r: rng.random(X[te].shape) < r for r in rates}
        Rs = qc.spearman(X[tr])
        C = qc.Completer(None).fit(X[tr])
        Zt = C.scores(X[te])  # 测试酒在训练库边际下的正态分数（真值）
        for g in gammas:
            C.Rp = qc.shrink(Rs, max(g, 1e-6))
            for r, m in masks.items():
                Zm = Zt.copy()
                Zm[m] = np.nan
                Zh = C.complete(Zm)
                ok = m & ~np.isnan(Zt)
                # 模型隐含的可恢复方差比例（信息保留率 iota 中“被遮项”的那一部分）
                imp = (
                    np.mean([(C.info_retention(m[i]) * m.shape[1] - (~m[i]).sum()) / max(m[i].sum(), 1) for i in range(len(te))])
                    if g >= 0.05
                    else np.nan
                )
                rows.append(
                    dict(fold=f, gamma=g, rate=r, sse=float(((Zh - Zt)[ok] ** 2).sum()), sst=float((Zt[ok] ** 2).sum()), n=int(ok.sum()), implied=imp)
                )
    eig = []  # 未收缩的潜相关阵是否半正定
    for f in range(5):
        e = np.linalg.eigvalsh(qc.shrink(qc.spearman(X[fv != f]), 0.0))
        eig.append(dict(fold=f, min_eig=float(e.min()), n_negative=int((e < 0).sum())))
    import json

    json.dump(
        dict(
            per_fold=eig,
            min_eig_mean=float(np.mean([e["min_eig"] for e in eig])),
            n_negative_min=int(min(e["n_negative"] for e in eig)),
            n_negative_max=int(max(e["n_negative"] for e in eig)),
        ),
        open(f"{out}/gamma_eigen.json", "w"),
        indent=1,
    )
    R = pd.DataFrame(rows)
    S = R.groupby(["gamma", "rate"]).agg(sse=("sse", "sum"), sst=("sst", "sum"), n=("n", "sum"), implied_r2=("implied", "mean")).reset_index()
    S["recon_r2"] = 1 - S.sse / S.sst
    S.round(5).to_csv(f"{out}/gamma_sensitivity.csv", index=False)
    return S


if __name__ == "__main__":
    S = run()
    print(S.pivot(index="gamma", columns="rate", values="recon_r2").round(3).to_string())
    print(S.pivot(index="gamma", columns="rate", values="implied_r2").round(3).to_string())
