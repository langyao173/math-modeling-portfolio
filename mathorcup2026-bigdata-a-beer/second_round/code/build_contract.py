"""数据契约：冻结交叉验证划分（contract/folds.csv）并记录附件指纹、目标集合与缺陷事件口径（contract/data_contract.json）。"""

import os, sys, json, hashlib
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc


def run(out=None, write=True):
    out = out or os.path.join(fc.ROOT, "contract")
    D = fc.load()
    X, Y, chem, sens, style, abv = D["X"], D["Y"], D["chem"], D["sens"], D["style"], D["abv"]
    lna = style == "Low/No alcohol"
    folds = np.zeros((len(style), 3), int)
    for r in range(3):  # 按风格分层的 5 折，重复 3 次
        for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=20261204 + r).split(X[chem].values, style)):
            folds[te, r] = k
    F = pd.DataFrame(folds, columns=["rep0", "rep1", "rep2"]).assign(beer=X.beer.values)[["beer", "rep0", "rep1", "rep2"]]
    raw = D["raw_mean"]
    ev_raw = (raw[fc.FAULTS].values >= 1.5).any(1)
    ev_z = (Y[fc.FAULTS].values > 1.0).any(1)
    grp = fc.groups(chem, D["meta"])
    C = dict(
        n_beers=int(len(X)),
        n_chem=len(chem),
        n_sens=len(sens),
        lna_beers=[int(b) for b in X.beer.values[lna]],
        lna_abv=[float(a) for a in abv[lna]],
        sha256={
            f: hashlib.sha256(open(os.path.join(fc.DATA, f), "rb").read()).hexdigest()
            for f in ["1.csv", "2.csv", "3.xlsx", "4.csv", "5.csv", "6.csv", "7.csv", "8.xlsx"]
        },
        T40B=D["T40B"],
        T40A=D["T40A"],
        faults=fc.FAULTS,
        fault_event_primary="公开原始品评(0-6)的啤酒均值: 五项缺陷任一 >= 1.5",
        fault_event_rate_primary=float(ev_raw.mean()),
        fault_event_secondary="附件4标准化值: 五项缺陷任一 > 1.0",
        fault_event_rate_secondary=float(ev_z.mean()),
        fault_event_agreement=float((ev_raw == ev_z).mean()),
        cv="分层五折(风格), 3次重复, 种子20261204+r, 见 folds.csv",
        groups=grp.value_counts().to_dict(),
        signature_features=int(fc.signature_mask(chem, D["meta"], grp).sum()),
    )
    if write:
        os.makedirs(out, exist_ok=True)
        F.to_csv(f"{out}/folds.csv", index=False)
        json.dump(C, open(f"{out}/data_contract.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return F, C


if __name__ == "__main__":
    F, C = run(write=False)
    ref = pd.read_csv(os.path.join(fc.ROOT, "contract", "folds.csv"))
    print("folds identical to contract/folds.csv:", bool((F.values == ref.values).all()))
