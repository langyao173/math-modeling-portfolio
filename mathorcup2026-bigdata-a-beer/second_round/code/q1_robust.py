"""问题一·稳健性复算：主设计的各项选择各改动一次，看"系统性偏移"清单与稳健感官缺陷清单是否稳定；再对 8 款低/无醇啤酒做留一酒刀切。
输出 q1_robust/summary.csv（各变体与主设计的重合）、q1_robust/jackknife_chem.csv 与 jackknife_sens.csv（逐一去掉一款酒后的安慰剂检验）。"""

import os, sys, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc, q1_shift as qs

VARIANTS = {
    "winsor4": dict(winsor=4.0),  # 匹配特征在 ±4 个标准差处截尾（零值下限造成的对数离群）
    "sour150": dict(sour_cut=150.0),  # 酸啤界限收紧
    "sour1000": dict(sour_cut=1000.0),  # 酸啤界限放宽（部分酸啤风格回到供体池）
    "lam0.1": dict(lam_fix=0.1),  # 惩罚强度改为 0.1
    "lam1": dict(lam_fix=1.0),  # 惩罚强度改为 1（接近最近邻匹配）
    "seed2": dict(seed=7),  # 置换抽样的随机种子
    "phys": dict(match="phys"),  # 匹配特征改用物理量（浓度）尺度：孪生的匹配特征等于供体酒按权重勾兑后的浓度
    "native": dict(scale="native"),  # 不做尺度统一：33 个未取对数的定标字段保留附件 1 的原始尺度
}


def run(main="q1", out="q1_robust", B=20000):
    os.makedirs(out, exist_ok=True)
    t0 = pd.read_csv(f"{main}/shift_table.csv", index_col=0)
    s0 = pd.read_csv(f"{main}/sensory_gap.csv", index_col=0)
    sys0 = set(t0.index[t0.systematic])
    rob0 = set(s0.index[s0.robust])
    rows = []
    for name, kw in VARIANTS.items():
        tab, st, ws, gs, info, cg = qs.run(out=f"{out}/{name}", B=B, **kw)
        sy = set(tab.index[tab.systematic])
        rb = set(st.index[st.robust])
        both = sorted(sys0 & sy)
        rows.append(
            dict(
                variant=name,
                sour_styles=";".join(info["sour_styles"]),
                n_clean=info["n_clean_donors"],
                lam=info["lambda_chosen"],
                fit_rmse_lna=info["fit_rmse_lna"],
                fit_rmse_placebo=info["fit_rmse_placebo"],
                n_systematic=len(sy),
                n_common=len(both),
                n_only_main=len(sys0 - sy),
                n_only_variant=len(sy - sys0),
                jaccard=len(both) / len(sys0 | sy),
                sign_agree_main36=float((np.sign(tab.loc[sorted(sys0), "gap_z"]) == np.sign(t0.loc[sorted(sys0), "gap_z"])).mean()),
                corr_gap_all=float(np.corrcoef(tab.gap_z, t0.gap_z)[0, 1]),
                max_abs_dgap_main36=float((tab.loc[sorted(sys0), "gap_z"] - t0.loc[sorted(sys0), "gap_z"]).abs().max()),
                n_sens_robust=len(rb),
                n_sens_common=len(rob0 & rb),
                sens_only_main=";".join(sorted(rob0 - rb)),
                sens_only_variant=";".join(sorted(rb - rob0)),
                only_main=";".join(sorted(sys0 - sy)),
                only_variant=";".join(sorted(sy - sys0)),
            )
        )
    R = pd.DataFrame(rows)
    R.round(4).to_csv(f"{out}/summary.csv", index=False)

    # 留一酒刀切：直接用主设计保存的逐酒偏移，逐一去掉一款低/无醇啤酒，统计量与零分布都换成 7 款的均值
    D = fc.load_q1()
    style = D["style"]
    lna = np.where(style == "Low/No alcohol")[0]
    z = np.load(f"{main}/twins.npz")
    clean = z["clean"]
    rng = np.random.default_rng(20261204)

    def jack(Gm, names, keep):
        P = Gm[clean]
        res = {}
        for drop in lna:
            sub = lna[lna != drop]
            T = Gm[sub].mean(0)
            null = np.empty((B, Gm.shape[1]))
            for b in range(B):
                null[b] = P[rng.choice(len(P), len(sub), replace=False)].mean(0)
            p = (1 + (np.abs(null) >= np.abs(T)).sum(0)) / (1 + B)
            q = np.full(len(p), np.nan)
            q[keep] = qs.bh(p[keep])
            res[f"q_drop_beer{int(D['X'].beer.values[drop])}"] = q
            res[f"gap_drop_beer{int(D['X'].beer.values[drop])}"] = T
        J = pd.DataFrame(res, index=names)
        qc = [c for c in J.columns if c.startswith("q_")]
        J["q_max"] = J[qc].max(1)
        J["n_q05"] = (J[qc] < 0.05).sum(1)
        return J

    keep = (t0.group.values != "内标") & (~t0.matched_on.values)
    Jc = jack(z["G"], t0.index, keep)
    Jc["systematic_main"] = t0.systematic.values
    Jc.round(5).to_csv(f"{out}/jackknife_chem.csv")
    Js = jack(z["Gy"], s0.index, np.ones(len(s0), bool))
    Js["robust_main"] = s0.robust.values
    Js.round(5).to_csv(f"{out}/jackknife_sens.csv")
    info = dict(
        n_systematic_main=len(sys0),
        n_sys_all8_q05=int(((Jc.n_q05 == 8) & Jc.systematic_main).sum()),
        n_sys_min_q05=int(Jc.n_q05[Jc.systematic_main].min()),
        n_robust_main=len(rob0),
        n_robust_all8_q05=int(((Js.n_q05 == 8) & Js.robust_main).sum()),
        robust_failing=";".join(Js.index[Js.robust_main & (Js.n_q05 < 8)]),
        sys_failing=";".join(Jc.index[Jc.systematic_main & (Jc.n_q05 < 8)]),
    )
    json.dump(info, open(f"{out}/jackknife_info.json", "w"), ensure_ascii=False, indent=1)
    return R, Jc, Js, info


if __name__ == "__main__":
    R, Jc, Js, info = run()
    print(R.iloc[:, :14].to_string())
    print(json.dumps(info, ensure_ascii=False))
