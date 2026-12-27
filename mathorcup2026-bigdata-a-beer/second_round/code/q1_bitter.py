"""问题一·旁证：不依赖孪生的苦味检验——相同苦味值下，低/无醇啤酒是否被感知得更不苦。
做法：只用洁净发酵全醇啤酒拟合“苦味值 → 感知苦味”的单调剂量—反应曲线（保序回归；留风格拟合，被预测的风格不参与拟合），
把每款低/无醇啤酒的感知苦味与曲线在其自身苦味值处的预测相比，残差的均值以“随机抽 8 款洁净全醇啤酒”的置换分布检验。
并列给出线性（对 log10 苦味值）拟合与“以全部全醇啤酒拟合”两种口径，作为设定敏感性。
另在 8 款低/无醇啤酒内部，检验这一残差与各工艺驱动量（q1_design 写出的 within_lna_drivers.csv：残糖、酒精度、甘油、酯与高级醇保留等）的秩相关，
用来判断“相同苦味值下更不苦”更像是残糖掩蔽还是发酵产物缺失（精确置换检验，未作多重校正，仅为探索性证据）。
输出 q1/bitter_check.json 与 q1/bitter_check.csv。"""

import os, sys, json
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc


def loso_resid(x, y, style, pool, kind):
    """留风格残差：对每个风格，用 pool 中其余风格的酒拟合，再预测该风格的酒"""
    res = np.full(len(y), np.nan)
    for s in np.unique(style):
        te = style == s
        tr = pool & ~te
        if kind == "iso":
            pred = IsotonicRegression(out_of_bounds="clip").fit(x[tr], y[tr]).predict(x[te])
        else:
            pred = np.polyval(np.polyfit(x[tr], y[tr], 1), x[te])
        res[te] = y[te] - pred
    return res


def run(out="q1", B=20000, seed=20261204):
    D = fc.load_q1()
    chem, sens, style = D["chem"], D["sens"], D["style"]
    T = np.load(f"{out}/twins.npz")
    Xc, clean, W = T["Xc"], T["clean"], T["W"]
    lna = style == "Low/No alcohol"
    full = ~lna
    x = Xc[:, chem.index("bitterness")]  # log10 苦味值
    targets = {"card": D["raw_mean"]["bitternes"].values.astype(float), "std": D["Y"]["bitternes"].values.astype(float)}
    rng = np.random.default_rng(seed)
    sub = np.array([rng.choice(int(clean.sum()), int(lna.sum()), replace=False) for _ in range(B)])
    res = {}
    per = pd.DataFrame({"beer": D["X"].beer.values[lna], "abv": D["abv"][lna], "bitterness_value": 10 ** x[lna]})
    for tn, y in targets.items():
        for kind in ("iso", "lin"):
            for pn, pool in (("clean", clean), ("full", full)):
                r = loso_resid(x, y, style, pool, kind)
                Tm = float(r[lna].mean())
                null = r[clean][sub].mean(1)
                res[f"{tn}_{kind}_{pn}"] = dict(
                    mean_resid=Tm,
                    p=float((1 + (np.abs(null) >= abs(Tm)).sum()) / (1 + B)),
                    n_negative=int((r[lna] < 0).sum()),
                    resid_min=float(r[lna].min()),
                    resid_max=float(r[lna].max()),
                    placebo_sd=float(null.std()),
                )
                if kind == "iso" and pn == "clean":
                    per[f"perceived_{tn}"] = y[lna]
                    per[f"resid_{tn}"] = r[lna]
    card = [v["mean_resid"] for k, v in res.items() if k.startswith("card_")]
    bp = np.isin(style, ["Blond", "Pils/Lager"])
    yc = targets["card"]
    info = dict(
        specs=res,
        card_main=res["card_iso_clean"],
        card_range=[float(min(card)), float(max(card))],
        spearman_clean=float(pd.Series(x[clean]).corr(pd.Series(yc[clean]), method="spearman")),
        median_bitterness_value=dict(lna=float(np.median(10 ** x[lna])), clean=float(np.median(10 ** x[clean])), blond_pils=float(np.median(10 ** x[bp]))),
        median_perceived_card=dict(lna=float(np.median(yc[lna])), clean=float(np.median(yc[clean])), blond_pils=float(np.median(yc[bp]))),
        twin_gap_card=float((yc - W @ yc)[lna].mean()),
        n_clean=int(clean.sum()),
        B=B,
    )
    dpath = f"{out}/within_lna_drivers.csv"
    if os.path.exists(dpath):  # 组内检验：主口径残差（卡面量纲、保序、洁净全醇拟合）对各驱动量
        from q1_design import perm_spearman

        DR = pd.read_csv(dpath).set_index("beer").loc[per.beer.values.astype(int)]
        info["within"] = {k: dict(zip(("rho", "p"), perm_spearman(DR[k].values, per["resid_card"].values))) for k in DR.columns}
    json.dump(info, open(f"{out}/bitter_check.json", "w"), ensure_ascii=False, indent=1)
    per.round(4).to_csv(f"{out}/bitter_check.csv", index=False)
    return info, per


if __name__ == "__main__":
    info, per = run()
    print(json.dumps({k: v for k, v in info.items() if k != "specs"}, ensure_ascii=False))
    print(per.round(2).to_string())
