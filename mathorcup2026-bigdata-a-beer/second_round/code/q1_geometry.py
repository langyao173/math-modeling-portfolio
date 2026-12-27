"""问题一的补充分析：合成孪生的几何与位移的整体置换检验（只读 q1/twins.npz 与 q1/shift_table.csv，不改动主结果）。

1) 坐标：在两个特征空间里分别对 198 款洁净全醇供体做主成分分析（只用供体，不用低/无醇样本定坐标轴），
   把 8 款低/无醇啤酒、它们的孪生（= 酒 − 偏移）和供体投影到前两个主成分上：
   “处理前特征”= 孪生匹配所用的 6 项（色度、蛋白质、β-葡聚糖、氨态氮、铁、苦味值）；
   “发酵产物”= 从未参与匹配的 F 块 95 项（酯、高级醇、甘油、硫化物、羰基、酸、CO2、残糖）。
2) 整体检验：统计量为 8 款酒相对孪生的平均偏移向量的均方根 ||mean_i g_i|| / sqrt(p)（标准差单位）；
   零分布由随机抽取 8 款洁净供体（各自相对其孪生）的同一统计量构成，B = 20000，与逐化合物检验同一构造。
3) 逐化合物零分布：按 q1_shift 的同一随机种子与抽样顺序重放单化合物置换检验的零分布，
   核对重放的 p 值与 shift_table 一致后，保存 |零分布| 的 95% 分位，供偏移全景画安慰剂包络。
输出：q1/geometry.npz、q1/geometry.json。"""

import json, os
import numpy as np, pandas as pd
import fs_common as fc

F_GROUPS = ["乙酯及其他酯", "乙酸酯", "高级醇", "甘油", "硫化物", "羰基与老化物", "酸与pH", "CO2", "糖与浸出物"]  # 与 q1_decomp 的 F 块一致


def run(res="q1", B=20000, seed_shift=20261204, seed_global=20261205):
    D = fc.load_q1("log")
    style, chem, meta = D["style"], list(D["chem"]), D["meta"]
    grp = fc.groups(chem, meta).values
    z = np.load(f"{res}/twins.npz", allow_pickle=True)
    Z, G, clean = z["Z"], z["G"], z["clean"].astype(bool)
    lna = style == "Low/No alcohol"
    tab = pd.read_csv(f"{res}/shift_table.csv", index_col=0)
    assert list(tab.index) == chem
    spaces = {"pre": tab.matched_on.values.astype(bool), "ferm": np.isin(grp, F_GROUPS)}
    out, info = {}, {"B": B, "seed_global": seed_global, "n_lna": int(lna.sum()), "n_donor": int(clean.sum())}
    out["beer_lna"] = D["X"].beer.values[lna].astype(int)
    rng = np.random.default_rng(seed_global)
    picks = np.array([rng.choice(int(clean.sum()), int(lna.sum()), replace=False) for _ in range(B)])
    for key, cols in spaces.items():
        A = Z[clean][:, cols]
        m = A.mean(0)
        U, s, Vt = np.linalg.svd(A - m, full_matrices=False)
        V = Vt[:2].copy()
        dlt = G[lna][:, cols].mean(0)  # 低/无醇平均偏移（酒 − 孪生）
        for k in range(2):  # 符号约定：使低/无醇平均偏移在各主成分上的投影为负（箭头指向左、下），只改符号不改轴
            if dlt @ V[k] > 0:
                V[k] = -V[k]
        proj = lambda M: (M[:, cols] - m) @ V.T
        out[f"{key}_cols"] = np.where(cols)[0]
        out[f"{key}_V"] = V
        out[f"{key}_ev"] = (s**2 / (s**2).sum())[:2]
        out[f"{key}_donor"] = proj(Z[clean])
        out[f"{key}_lna"] = proj(Z[lna])
        out[f"{key}_twin"] = proj((Z - G)[lna])
        p_ = int(cols.sum())
        obs = float(np.linalg.norm(dlt) / np.sqrt(p_))
        P = G[clean][:, cols]
        null = np.linalg.norm(P[picks].mean(1), axis=1) / np.sqrt(p_)
        pv = float((1 + (null >= obs).sum()) / (1 + B))
        out[f"{key}_null"] = null
        info[key] = dict(
            n_features=p_,
            obs_rms=round(obs, 4),
            null_q50=round(float(np.quantile(null, 0.5)), 4),
            null_q95=round(float(np.quantile(null, 0.95)), 4),
            p=pv,
            ev12=[round(float(v), 4) for v in out[f"{key}_ev"]],
            captured_2d=round(float(np.linalg.norm(V @ dlt) / np.linalg.norm(dlt)), 4),
            per_beer_rms=[round(float(v), 3) for v in np.sqrt((G[lna][:, cols] ** 2).mean(1))],
            donor_median_rms=round(float(np.median(np.sqrt((G[clean][:, cols] ** 2).mean(1)))), 3),
            angle_deg=[round(float(v), 1) for v in np.degrees(np.arctan2(*(out[f"{key}_lna"] - out[f"{key}_twin"])[:, ::-1].T))],
        )
    # 逐化合物零分布（重放 q1_shift.placebo_test 的第一次调用：同一种子、同一抽样顺序）
    rng = np.random.default_rng(seed_shift)
    P = G[clean]
    T = G[lna].mean(0)
    null = np.empty((B, G.shape[1]))
    for b in range(B):
        null[b] = P[rng.choice(len(P), int(lna.sum()), replace=False)].mean(0)
    p = (1 + (np.abs(null) >= np.abs(T)).sum(0)) / (1 + B)
    assert np.abs(p - tab.p_placebo.values).max() < 1e-5, "重放的置换零分布与 q1_shift 不一致"  # shift_table 保存到 5 位小数
    out["env95"] = np.quantile(np.abs(null), 0.95, axis=0)
    out["env_lo"] = np.quantile(null, 0.025, axis=0)
    out["env_hi"] = np.quantile(null, 0.975, axis=0)
    # 感官属性的零分布：q1_shift 中紧接着化合物检验的第二次调用（同一随机数流继续抽样）
    Gy = z["Gy"]
    Py, Ty = Gy[clean], Gy[lna].mean(0)
    nully = np.empty((B, Gy.shape[1]))
    for b in range(B):
        nully[b] = Py[rng.choice(len(Py), int(lna.sum()), replace=False)].mean(0)
    py = (1 + (np.abs(nully) >= np.abs(Ty)).sum(0)) / (1 + B)
    sg = pd.read_csv(f"{res}/sensory_gap.csv", index_col=0)
    assert list(sg.index) == list(D["sens"]) and np.abs(py - sg.p_placebo.values).max() < 1e-5, "重放的感官零分布与 q1_shift 不一致"
    out["env95_sens"] = np.quantile(np.abs(nully), 0.95, axis=0)
    info["per_compound_null_replayed"] = True
    info["n_beyond_env95"] = int((np.abs(T) > out["env95"])[grp != "内标"].sum())
    np.savez_compressed(f"{res}/geometry.npz", **out)
    json.dump(info, open(f"{res}/geometry.json", "w"), ensure_ascii=False, indent=1)
    return info


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False)[:600])
