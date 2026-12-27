"""问题二·40 项感官目标的评审团信度上限：任何只用化学数据的模型，对“评审团均分”的可解释方差都不会超过均分自身的信度。

做法：附件 4 的感官值由公开的逐人评审记录（0–6 分）先按评审员标准化、再按酒平均得到；这里按同一口径逐条标准化
（每位评审员的每项属性减其均值、除以其标准差，标准差为 0 的记为 0），用于近似附件 4（50 项中 38 项与附件 4 的相关 ≥ 0.99999，
其余 ≥ 0.996，见输出 json）。对至少有 4 条记录的酒，把其记录随机对半，计算两半均值在酒之间的相关 r，重复 300 次取平均，
再用 Spearman–Brown 公式 2r/(1+r) 折算成整个评审团均分的信度，作为该属性 R² 的上限（负值记为 0）。
输出：q2/attr_reliability.csv（属性、对半相关、信度、无缺失时的留出 R²、R² 占上限的比例）、q2/attr_reliability.json（汇总与口径核对）。"""

import os, sys, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc


def run(out="q2", n_rep=300, min_records=4, seed=1):
    D = fc.load()
    Y, sens, t40 = D["Y"].set_index("beer"), D["sens"], D["T40B"]
    R = pd.read_csv(f"{fc.PUBLIC}/Raw sensory data anonymized.csv", encoding="latin-1").rename(columns={"A_ester_fruity": "A_esters_fruity", "F_ester_fruity": "F_esters_fruity"})
    mp = pd.read_csv(f"{fc.PUBLIC}/raw_to_competition_mapping.csv").set_index("raw_beer_id").beer
    R["beer"] = R.beer_name.map(mp)
    V = R[sens].astype(float)
    g = V.groupby(R.taster)
    Zr = ((V - g.transform("mean")) / g.transform("std", ddof=1).replace(0, np.nan)).fillna(0.0)  # 逐评审员标准化
    M = Zr.groupby(R.beer).mean().reindex(Y.index)
    corr_y = pd.Series({s: float(np.corrcoef(M[s], Y[s])[0, 1]) for s in sens})
    rng = np.random.default_rng(seed)
    grp = [Zr.loc[idx, t40].values for b, idx in R.groupby("beer").groups.items() if len(idx) >= min_records]
    rs = np.empty((n_rep, len(t40)))
    for rep in range(n_rep):
        A_, B_ = [], []
        for v in grp:
            p = rng.permutation(len(v))
            h = len(v) // 2
            A_.append(v[p[:h]].mean(0))
            B_.append(v[p[h:]].mean(0))
        A_, B_ = np.array(A_), np.array(B_)
        rs[rep] = [np.corrcoef(A_[:, j], B_[:, j])[0, 1] for j in range(len(t40))]
    r = np.nanmean(rs, 0)
    rel = np.clip(2 * r / (1 + r), 0, None)
    att = pd.read_csv(f"{out}/main_detail_attr.csv")
    r2_0 = att[att.group == "mcar00"].set_index("attribute").r2.reindex(t40).values
    r2_70 = att[att.group == "mcar70"].set_index("attribute").r2.reindex(t40).values
    tab = pd.DataFrame(dict(r_half=r, reliability=rel, r2_0=r2_0, r2_70=r2_70), index=pd.Index(t40, name="attribute"))
    tab["share_0"] = tab.r2_0 / tab.reliability
    tab.round(5).to_csv(f"{out}/attr_reliability.csv")
    info = dict(
        n_beers=len(grp),
        n_rep=n_rep,
        min_records=min_records,
        reliability_mean=float(rel.mean()),
        reliability_min=float(rel.min()),
        reliability_max=float(rel.max()),
        r2_mean=float(r2_0.mean()),
        share_of_means=float(r2_0.mean() / rel.mean()),
        share_median=float(np.median(r2_0 / rel)),
        n_r2_above_ceiling=int((r2_0 > rel).sum()),
        target_reconstruction_corr_min=float(corr_y.min()),
        target_reconstruction_n_exact=int((corr_y >= 0.99999).sum()),
        target_reconstruction_n=len(sens),
    )
    json.dump(info, open(f"{out}/attr_reliability.json", "w"), indent=1)
    return tab, info


if __name__ == "__main__":
    tab, info = run()
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()})
