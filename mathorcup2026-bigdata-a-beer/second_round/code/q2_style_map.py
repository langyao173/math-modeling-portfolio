"""问题二·风格判定的错判结构：错判是否落在化学上相近的风格之间。

做法：用主实验的留出风格概率（3 次重复 × 5 折拼成全体 250 款酒；缺失 70% 时再对 3 次缺失抽样平均），取最大概率的风格为判定，
得到 22×22 的平均混淆矩阵；另以各风格在附件 1（统一对数尺度、按全部 250 款酒标准化）上的化学质心之间的相关距离做平均联结聚类，
得到风格的“化学谱系”。统计每个错判的判定风格是否属于真实风格化学上最近的 k 个风格（k = 1, …, 21），与随机错判的期望 k/21 比较；
另把谱系在第一级切成三个分支，统计错判留在真实风格所在分支之内的比例，与随机错判（在其余 21 个风格中均匀）的期望比较。
联结矩阵按最优叶序重排（只翻转子树，不改变树形），使相邻的叶在化学上尽量接近。
输出：q2/style_map.npz（混淆矩阵、联结矩阵、质心距离）与 q2/style_map.json（近邻错判比例、分支内错判比例、逐风格召回）。"""

import os, sys, json
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, leaves_list, fcluster
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc
import q2_eval as qe


def confusion(P, names, tag="main", reps=(0, 1, 2), out="q2"):
    styles, code = list(P["styles"]), np.asarray(P["code"])
    n, k = len(code), len(styles)
    M, cnt = np.zeros((k, k)), 0
    for rep in reps:
        parts = [dict(np.load(f"{out}/pred/{tag}_r{rep}f{f}.npz")) for f in range(5)]
        for nm in names:
            ps = np.zeros((n, k))
            for z in parts:
                ps[z["te"]] = z[f"{nm}|pstyle"]
            np.add.at(M, (code, ps.argmax(1)), 1)
            cnt += 1
    return M / cnt


def run(out="q2"):
    P = qe.prepare()
    styles, code = list(P["styles"]), np.asarray(P["code"])
    M0 = confusion(P, ["mcar00"], out=out)
    M7 = confusion(P, ["mcar70_d0", "mcar70_d1", "mcar70_d2"], out=out)
    D = fc.load_q1("log")
    X = D["X"][D["chem"]].values.astype(float)
    X = np.where(np.isfinite(X), X, np.nanmean(X, 0))
    Zs = (X - X.mean(0)) / X.std(0)
    sty = np.asarray(D["style"])
    cent = np.array([Zs[sty == s].mean(0) for s in styles])
    Dm = squareform(pdist(cent, "correlation"))
    Zl = optimal_leaf_ordering(linkage(cent, method="average", metric="correlation"), pdist(cent, "correlation"))
    off = M0.copy()
    np.fill_diagonal(off, 0)
    near = {}
    for kk in (1, 2, 3):
        nb = np.argsort(Dm, 1)[:, 1 : kk + 1]
        near[kk] = dict(observed=float(sum(off[i, nb[i]].sum() for i in range(len(styles))) / off.sum()), random=kk / (len(styles) - 1))
    rank = np.argsort(np.argsort(Dm, 1), 1)  # rank[i, j]：风格 j 在风格 i 的化学近邻中排第几（0 为自身）
    by_rank = [float(off[rank == kk].sum() / off.sum()) for kk in range(1, len(styles))]
    clade = fcluster(Zl, 3, "maxclust")
    same = clade[:, None] == clade[None, :]
    in_clade = dict(
        observed=float(off[same].sum() / off.sum()),
        random=float(sum(off[i].sum() * ((clade == clade[i]).sum() - 1) / (len(styles) - 1) for i in range(len(styles))) / off.sum()),
    )
    n_style = np.bincount(code, minlength=len(styles))
    info = dict(
        styles=styles,
        n=n_style.tolist(),
        acc0=float(np.trace(M0) / M0.sum()),
        acc70=float(np.trace(M7) / M7.sum()),
        recall0=(np.diag(M0) / n_style).tolist(),
        recall70=(np.diag(M7) / n_style).tolist(),
        near=near,
        share_by_rank=by_rank,
        leaf_order=[styles[i] for i in leaves_list(Zl)],
        clade=[int(c) for c in clade],
        in_clade=in_clade,
        n_errors0=float(off.sum()),
        top_confusions=[(styles[i], styles[j], round(float(M0[i, j]), 2)) for i, j in sorted(zip(*np.nonzero(off)), key=lambda t: -off[t])[:12]],
    )
    np.savez_compressed(f"{out}/style_map.npz", M0=M0, M7=M7, Z=Zl, Dm=Dm)
    json.dump(info, open(f"{out}/style_map.json", "w"), ensure_ascii=False, indent=1)
    return info


if __name__ == "__main__":
    info = run()
    print({k: info[k] for k in ("acc0", "acc70", "near")})
