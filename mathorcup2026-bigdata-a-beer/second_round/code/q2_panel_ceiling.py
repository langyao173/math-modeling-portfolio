"""问题二·缺陷事件标签的可靠性上限：把每款酒的品评员随机对半，用一半品评员的缺陷均分预测另一半品评员判定的事件。
输出 q2/fault_panel_ceiling.json（对半 AUC、一致率、kappa）与 q2/fault_panel_splithalf_corr.json（五项缺陷均分的对半相关）。"""

import os, sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc


def run(out="q2", n_rep=300, thr=1.5, seed=0):
    R = pd.read_csv(f"{fc.PUBLIC}/Raw sensory data anonymized.csv", encoding="latin-1")
    mp = pd.read_csv(f"{fc.PUBLIC}/raw_to_competition_mapping.csv").set_index("raw_beer_id").beer
    R["beer"] = R.beer_name.map(mp)
    F = fc.FAULTS
    rng = np.random.default_rng(seed)
    aucs, kap, agree, rate = [], [], [], []
    grp = [(b, g[F].values.astype(float)) for b, g in R.groupby("beer") if len(g) >= 4]  # 至少 4 条评分记录的酒才能对半
    for rep in range(n_rep):
        a, b = [], []
        for beer, v in grp:
            p = rng.permutation(len(v))
            h = len(v) // 2
            a.append(np.nanmean(v[p[:h]], 0).max())
            b.append(np.nanmean(v[p[h:]], 0).max())
        a, b = np.array(a), np.array(b)
        ea, eb = a >= thr, b >= thr
        aucs.append(roc_auc_score(eb, a))
        po = (ea == eb).mean()
        pe = ea.mean() * eb.mean() + (1 - ea.mean()) * (1 - eb.mean())
        kap.append((po - pe) / (1 - pe))
        agree.append(po)
        rate.append(eb.mean())
    ceil = dict(
        split_half_auc=float(np.mean(aucs)),
        split_half_auc_sd=float(np.std(aucs)),
        agreement=float(np.mean(agree)),
        kappa=float(np.mean(kap)),
        half_panel_event_rate=float(np.mean(rate)),
        n_beers=len(grp),
        n_rep=n_rep,
    )
    os.makedirs(out, exist_ok=True)
    json.dump(ceil, open(f"{out}/fault_panel_ceiling.json", "w"), indent=1)
    cors = {f: [] for f in F}  # 单项缺陷均分的对半相关
    for rep in range(100):
        A_, B_ = [], []
        for beer, v in grp:
            p = rng.permutation(len(v))
            h = len(v) // 2
            A_.append(np.nanmean(v[p[:h]], 0))
            B_.append(np.nanmean(v[p[h:]], 0))
        A_, B_ = np.array(A_), np.array(B_)
        for q, f in enumerate(F):
            cors[f].append(np.corrcoef(A_[:, q], B_[:, q])[0, 1])
    cc = {f: float(np.mean(v)) for f, v in cors.items()}
    json.dump(cc, open(f"{out}/fault_panel_splithalf_corr.json", "w"), indent=1)
    return ceil, cc


if __name__ == "__main__":
    ceil, cc = run()
    print({k: round(v, 3) for k, v in ceil.items()})
    print({k: round(v, 2) for k, v in cc.items()})
