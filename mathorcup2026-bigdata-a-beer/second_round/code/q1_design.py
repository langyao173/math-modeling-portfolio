"""问题一·第四步：酿造调控方案的评估与枚举。
调控抓手 = 把某一化合物功能组中"相对孪生显著偏移"的成员恢复到孪生水平（乙醇不动）；
收益 = 在"全醇定价"的岭回归下，稳健感官缺陷被弥合的平均比例；约束 = 三套系数下五项缺陷属性的预测得分上升都不超过容差（标准化 0.10），95% 上界另列为风险提示；
稳健性 = 三套系数（对数尺度联合、物理尺度联合、乙醇先进入的悲观口径）与自助重抽样；
另给出低/无醇组内的剂量—反应证据（8款酒，精确置换检验），它不依赖任何回归模型。"""

import numpy as np, pandas as pd, os, sys, json, itertools
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc

GOAL = ["overall", "body", "aftertaste", "bitternes", "A_hops_all", "co2"]
NEVER_RAISE = {"硫化物": "二甲基硫等硫化物本身是缺陷物质，低于孪生是有利偏移", "羰基与老化物": "乙醛与老化醛属缺陷物质，不应上调"}
SKIP = {"乙醇与热量", "麦芽基质", "苦味物质", "内标"}
USE = ["joint_log", "joint_phys", "Efirst_phys"]


def perm_spearman(x, y):
    """n<=8 时的精确置换检验(双侧)"""
    n = len(x)
    P = np.array(list(itertools.permutations(range(n))))
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rx = (rx - rx.mean()) / rx.std()
    ryp = ry[P]
    ryp = (ryp - ryp.mean(1, keepdims=True)) / ryp.std(1, keepdims=True)
    r = (ryp @ rx) / n  # 第一行是恒等置换
    return float(r[0]), float((np.abs(r) >= abs(r[0]) - 1e-12).mean())


def run(out="q1", fault_tol=0.10, max_levers=4):
    D = fc.load_q1()  # 化合物矩阵为统一 log10 尺度（fs_common.unified_log）
    chem, sens, style, meta = D["chem"], D["sens"], D["style"], D["meta"]
    grp = fc.groups(chem, meta).values
    T = np.load(f"{out}/twins.npz")
    Z, W = T["Z"], T["W"]
    Y = D["Y"][sens].values.astype(float)
    lna = style == "Low/No alcohol"
    il = np.where(lna)[0]
    C = np.load(f"{out}/ridge_coefs.npz")
    var = list(C["variants"])
    est = {v: C["est"][var.index(v)] for v in USE}
    boot = {v: C["boot"][:, var.index(v)] for v in USE}
    tab = pd.read_csv(f"{out}/shift_table.csv", index_col=0).reindex(chem)
    sg = pd.read_csv(f"{out}/sensory_gap.csv", index_col=0).reindex(sens)
    sig = ((tab.q_placebo < 0.05) & ~tab.matched_on.astype(bool)).values
    dZi = ((W @ Z) - Z)[lna]
    dZ = dZi.mean(0)
    gap = -sg.gap_std.values  # 孪生减低醇(正数=缺陷)
    gi = [sens.index(a) for a in GOAL]
    fi = [sens.index(a) for a in fc.FAULTS]
    levers = [g for g in pd.unique(grp) if g not in SKIP and (sig & (grp == g)).any()]
    masks = {g: sig & (grp == g) for g in levers}
    dy = {v: np.stack([(dZ * masks[g]) @ est[v].T for g in levers]) for v in USE}  # (抓手, 属性)
    dyb = {v: np.stack([np.einsum("j,btj->bt", dZ * masks[g], boot[v]) for g in levers], 1) for v in USE}  # (重抽样, 抓手, 属性)
    G = {v: (dy[v][:, gi] / gap[gi]).mean(1) for v in USE}
    Gb = {v: (dyb[v][:, :, gi] / gap[gi]).mean(2) for v in USE}
    rows = []
    for k, g in enumerate(levers):
        mem = tab.index[masks[g]]
        r = dict(
            lever=g,
            n_members=int(masks[g].sum()),
            mean_gap_z=float(tab.gap_z[masks[g]].mean()),
            members="; ".join(tab.name[masks[g]].astype(str))[:160],
            allowed=g not in NEVER_RAISE or float(tab.gap_z[masks[g]].mean()) > 0,
            note=NEVER_RAISE.get(g, ""),
        )
        for v in USE:
            r[f"gain_{v}"] = G[v][k]
        r["gain_lo"], r["gain_hi"] = np.percentile(Gb["joint_log"][:, k], [2.5, 97.5])
        r["gain_robust"] = min(G[v][k] for v in USE)
        for a in GOAL + ["alcohol", "A_esters_all", "sweetness"]:
            j = sens.index(a)
            r[f"d_{a}"] = dy["joint_log"][k, j]
            r[f"d_{a}_lo"], r[f"d_{a}_hi"] = np.percentile(dyb["joint_log"][:, k, j], [2.5, 97.5])
            r[f"d_{a}_pess"] = dy["Efirst_phys"][k, j]
        for a, j in zip(fc.FAULTS, fi):
            r[f"fault_{a}"] = dy["joint_log"][k, j]
            r[f"fault_{a}_hi"] = np.percentile(dyb["joint_log"][:, k, j], 95)
        rows.append(r)
    LT = pd.DataFrame(rows)
    LT.round(4).to_csv(f"{out}/design_levers.csv", index=False)
    # 枚举至多 max_levers 个抓手的组合(线性模型下收益可加; 约束逐套系数检查)
    ok = [k for k, g in enumerate(levers) if LT.allowed[k]]
    plans = []
    for m in range(1, max_levers + 1):
        for S in itertools.combinations(ok, m):
            S = list(S)
            fb = dyb["joint_log"][:, S][:, :, fi].sum(1)
            f95 = np.percentile(fb, 95, 0)
            fpt = {v: dy[v][S][:, fi].sum(0) for v in USE}
            feas = bool(all((fpt[v] <= fault_tol).all() for v in USE))
            gs = {v: float(G[v][S].sum()) for v in USE}
            gb = Gb["joint_log"][:, S].sum(1)
            plans.append(
                dict(
                    levers=" + ".join(levers[k] for k in S),
                    n=m,
                    feasible=feas,
                    gain_robust=min(gs.values()),
                    gain_joint_log=gs["joint_log"],
                    gain_joint_phys=gs["joint_phys"],
                    gain_pessimistic=gs["Efirst_phys"],
                    gain_lo=float(np.percentile(gb, 2.5)),
                    gain_hi=float(np.percentile(gb, 97.5)),
                    d_overall=float(dy["joint_log"][S][:, sens.index("overall")].sum()),
                    d_overall_pess=float(dy["Efirst_phys"][S][:, sens.index("overall")].sum()),
                    worst_fault_95=float(f95.max()),
                    worst_fault=fc.FAULTS[int(f95.argmax())],
                )
            )
    PL = pd.DataFrame(plans).sort_values(["feasible", "gain_robust"], ascending=[False, False])
    PL.round(4).to_csv(f"{out}/design_plans.csv", index=False)
    # 逐酒: 每个抓手对该酒的预测收益(联合对数口径)
    pb = []
    for b, i in enumerate(il):
        for k, g in enumerate(levers):
            d = (dZi[b] * masks[g]) @ est["joint_log"].T
            pb.append(
                dict(
                    beer=int(D["X"].beer.values[i]),
                    abv=D["abv"][i],
                    lever=g,
                    gain=float((d[gi] / gap[gi]).mean()),
                    d_overall=float(d[sens.index("overall")]),
                    d_body=float(d[sens.index("body")]),
                    d_aftertaste=float(d[sens.index("aftertaste")]),
                )
            )
    PB = pd.DataFrame(pb)
    PB.round(4).to_csv(f"{out}/design_per_beer.csv", index=False)
    # 组内剂量—反应(不依赖模型): 感官差距(低醇减孪生) 对 乙醇、甘油保留率、酯保留率、残糖
    X1 = T["Xc"]  # 统一 log10 尺度、未检测项已补全
    lr = lambda c: (X1[il, chem.index(c)] - (W @ X1[:, chem.index(c)])[il])
    ester = np.isin(grp, ["乙酸酯", "乙酯及其他酯"]) & sig
    drv = {
        "ethanol_log_ratio": lr("ethanol..v.v."),
        "abv": D["abv"][il],
        "glycerol_log_ratio": lr("glycerol"),
        "ester_retention_z": -dZi[:, ester].mean(1),
        "higher_alcohol_retention_z": -dZi[:, (grp == "高级醇") & sig].mean(1),
        "sugar_log_ratio": lr("GFS"),
        # 酒花香气物的保留率: 该功能组中有定标值的全部成员（事先由分组确定，不按显著性挑选）的平均对数浓度比
        "hop_retention_log_ratio": (X1 - W @ X1)[il][:, (grp == "酒花香气物") & D["scale"].isin(["log10", "raw_to_log10"]).values].mean(1),
    }
    pd.DataFrame(drv, index=pd.Index(D["X"].beer.values[il].astype(int), name="beer")).round(6).to_csv(f"{out}/within_lna_drivers.csv")  # 逐酒驱动量，供 q1_bitter 的组内检验复用
    Yt = W @ Y
    A = []
    for a in ["overall", "body", "aftertaste", "alcohol", "bitternes", "A_hops_all", "A_esters_all", "sweetness"]:
        y = (Y - Yt)[il, sens.index(a)]
        for k, x in drv.items():
            r, p = perm_spearman(x, y)
            A.append(dict(attribute=a, driver=k, spearman=r, p_exact=p))
    AS = pd.DataFrame(A)
    AS.round(4).to_csv(f"{out}/within_lna_association.csv", index=False)
    cross = pd.DataFrame({k: v for k, v in drv.items()}).corr(method="spearman")
    cross.round(3).to_csv(f"{out}/within_lna_driver_corr.csv")
    return LT, PL, PB, AS, cross


if __name__ == "__main__":
    LT, PL, PB, AS, cross = run()
    print(LT.round(3).to_string())
    print(PL.head(15).round(3).to_string())
