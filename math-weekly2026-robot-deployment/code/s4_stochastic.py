# -*- coding: utf-8 -*-
"""问题四（下）：需求不确定下的多阶段随机规划滚动采购。
情景树 1-3-9（2027 已知，2028、2029 年任务量各有下行、持平、上行三种走向），节点上的站点配置为 0-1 变量，
非预期性由“同一节点只做一个决策”自然满足。输出当下决策与各节点的补购预案，计算随机解价值与完全信息价值，
并在各场景需求独立波动的路径上检验首批决策。"""
import numpy as np
import pandas as pd
import scipy.sparse as sps
from scipy.optimize import Bounds, LinearConstraint, milp

import model_base as mb
import roll_core as rc
from common import RES, SCENES, SEED, save_json
from opt_core import NG, SCENE_ID, P, S, build_instance, reach_bound
from roll_core import D0, HAZ, LAB, LF, QUOTA, SITES, T, dsc, om_year

H = rc.H
STEP = 0.10                                    # 任务量系数每年的变动步长
PROB = (0.25, 0.50, 0.25)                      # 下行、持平、上行的概率
N_HETERO = 200                                 # 各场景独立波动的检验路径数


def make_tree(prob=PROB, step=STEP):
    """情景树节点表：编号、阶段（0=2027）、父节点、任务量系数、到达概率。"""
    nodes = [{"id": 0, "stage": 0, "parent": -1, "g": 1.0, "p": 1.0}]
    for stage in (1, 2):
        for par in [n for n in nodes if n["stage"] == stage - 1]:
            for k, dg in enumerate((-step, 0.0, step)):
                nodes.append({"id": len(nodes), "stage": stage, "parent": par["id"],
                              "g": round(par["g"] + dg, 4), "p": par["p"] * prob[k]})
    return nodes


def single_path(g):
    """退化为一条确定路径的“树”，用于核对与完全信息解。"""
    return [{"id": y, "stage": y, "parent": y - 1, "g": g[y], "p": 1.0} for y in range(T)]


def ancestors(nodes, n):
    out = [n]
    while nodes[out[-1]]["parent"] >= 0:
        out.append(nodes[out[-1]]["parent"])
    return out[::-1]


class SiteTerms:
    """单站各候选配置的分项系数（与 roll_core.Site 的口径逐项一致）。"""

    def __init__(self, s):
        self.s, self.cfg = s, s.cfg
        nc = len(s.cfg)
        C = np.array(s.cfg, dtype=float).reshape(nc, len(s.js))
        self.U = np.zeros((nc, T)); self.cash = np.zeros((nc, T))          # 购入年 y 的支出现值、净购置现金
        for y in range(T):
            if len(s.js):
                self.U[:, y] = C @ s.upv[:, y, 0]; self.cash[:, y] = C @ s.upv[:, y, 1]
        reg = C[:, ~s.swap].sum(1) if len(s.js) else np.zeros(nc)
        swp = C[:, s.swap].sum(1) if len(s.js) else np.zeros(nc)
        self.fix = mb.PILE_COST * (np.ceil(reg / mb.PILE_RATIO) + swp) + mb.SITE_COST * (C.sum(1) > 0)
        # 第 y0 年购入的设备在第 y 年的运维现金
        self.om = np.zeros((nc, T, T))
        for y0 in range(T):
            for y in range(y0, T):
                self.om[:, y, y0] = C @ np.array([om_year(j, y - y0 + 1) for j in s.js]) if len(s.js) else 0.0
        self.units = C.sum(1)
        self.leq = np.array([[rc.leq(a, b) for b in s.cfg] for a in s.cfg])     # leq[a, b]: 配置 a 包含于 b

    def serve(self, g):
        cov = np.zeros(len(self.cfg)); q = np.zeros(len(self.cfg))
        for k, c in enumerate(self.cfg):
            cov[k], q[k] = self.s.serve(c, D0[self.s.i] * g)
        return cov, q


TERMS = [SiteTerms(s) for s in SITES]
OFF = np.r_[0, np.cumsum([len(t.cfg) for t in TERMS])]       # 各站变量块在一个节点内的起始位置
NCFG = int(OFF[-1])


def solve_tree(nodes, fix_root=None, floor_from=1, hazard_first=True):
    """情景树上的随机规划。fix_root 给定时把 2027 年各站配置固定为该方案（用于计算期望值解的期望结果）。
    返回 (各节点各站配置下标, 期望净现值, 各节点的逐项支出)。"""
    nn = len(nodes)
    nu = NCFG * nn
    nv = nu + nn                                             # 末尾 nn 个变量为各节点年末结转额度
    var = lambda si, k, n: n * NCFG + OFF[si] + k
    obj = np.zeros(nv)
    R, Cc, V, lo, hi = [], [], [], [], []                    # 稀疏约束三元组
    nrow = 0

    def add(cols, vals, l, h):
        nonlocal nrow
        R.extend([nrow] * len(cols)); Cc.extend(cols); V.extend(vals); lo.append(l); hi.append(h); nrow += 1

    child = {n["id"]: [m["id"] for m in nodes if m["parent"] == n["id"]] for n in nodes}
    spend = [dict() for _ in range(nn)]; buy = [dict() for _ in range(nn)]; om0 = dict()

    def acc(d, col, val):
        if val != 0.0:
            d[col] = d.get(col, 0.0) + val

    for nd in nodes:
        n, y, g, pr = nd["id"], nd["stage"], nd["g"], nd["p"]
        years = [y] if y < T - 1 else list(range(T - 1, H))   # 该节点配置生效的评价年份
        for si, tm in enumerate(TERMS):
            i = tm.s.i
            cov, q = tm.serve(g)
            sav = sum(LAB[i] * LF[t] * q / (D0[i] * g) * dsc(t + 1) for t in years)
            for k in range(len(tm.cfg)):
                v = var(si, k, n)
                obj[v] += pr * (sav[k] - tm.U[k, y] - tm.fix[k] * dsc(y))
                for m in child[n]:                            # 子节点只为“增购部分”付费
                    ym, pm = nodes[m]["stage"], nodes[m]["p"]
                    obj[v] += pm * (tm.U[k, ym] + tm.fix[k] * dsc(ym))
                # 现金流：本节点的净购置、配套；以及本节点购入设备在本年及其后各年的运维
                acc(buy[n], v, tm.cash[k, y]); acc(spend[n], v, tm.cash[k, y] + tm.fix[k])
                for m in child[n]:
                    ym = nodes[m]["stage"]
                    acc(buy[m], v, -tm.cash[k, ym]); acc(spend[m], v, -tm.cash[k, ym] - tm.fix[k])
            add([var(si, k, n) for k in range(len(tm.cfg))], [1.0] * len(tm.cfg), 1.0, 1.0)      # 每站恰选一个配置
            if nd["parent"] >= 0:
                p = nd["parent"]
                for k in range(len(tm.cfg)):                 # 只增不减：子节点配置须包含父节点配置
                    sub = np.where(tm.leq[:, k])[0]
                    add([var(si, k, n)] + [var(si, a, p) for a in sub], [1.0] + [-1.0] * len(sub), -np.inf, 0.0)
                if hazard_first and HAZ[i] >= 4:             # 高危站点在 2027 年一次配置到位
                    for k in range(len(tm.cfg)):
                        add([var(si, k, n), var(si, k, 0)], [1.0, -1.0], 0.0, 0.0)
        # 运维现金：沿祖先链，第 y0 年购入的增量在第 y 年的运维
        for a in ancestors(nodes, n):
            y0 = nodes[a]["stage"]; pa = nodes[a]["parent"]
            for si, tm in enumerate(TERMS):
                for k in range(len(tm.cfg)):
                    acc(spend[n], var(si, k, a), tm.om[k, y, y0])
                    if n == 0:
                        acc(om0, var(si, k, a), tm.om[k, y, y0])
                    if pa >= 0:
                        acc(spend[n], var(si, k, pa), -tm.om[k, y, y0])
        if y >= floor_from:                                   # 场景覆盖率下限（按该节点的任务量与可达上限修正）
            inst = build_instance(demand_scale=g)
            _, floor, _ = reach_bound(inst)
            for gi in range(NG):
                cols, vals = [], []
                for si, tm in enumerate(TERMS):
                    if SCENE_ID[tm.s.i] == gi:
                        cov, _ = tm.serve(g)
                        cols += [var(si, k, n) for k in range(len(tm.cfg))]; vals += list(cov)
                add(cols, vals, floor[gi] * inst["D"][SCENE_ID == gi].sum() - 1e-6, np.inf)
    for nd in nodes:                                          # 年度额度、采购占比上限与结转
        n, y, p = nd["id"], nd["stage"], nd["parent"]
        cin = ([nu + p], [-1.0]) if p >= 0 else ([], [])
        add(list(spend[n]) + cin[0], list(spend[n].values()) + cin[1], -np.inf, QUOTA[y])
        add(list(buy[n]) + cin[0], list(buy[n].values()) + [mb.BUY_SHARE * v for v in cin[1]], -np.inf, mb.BUY_SHARE * QUOTA[y])
        add(list(spend[n]) + cin[0] + [nu + n], list(spend[n].values()) + cin[1] + [1.0], -np.inf, QUOTA[y])
    add(list(om0), list(om0.values()), -np.inf, mb.OM1_CAP)
    ub = np.ones(nv); lb = np.zeros(nv)
    for nd in nodes:
        ub[nu + nd["id"]] = QUOTA[nd["stage"]]
    if fix_root is not None:
        for si, tm in enumerate(TERMS):
            for k in range(len(tm.cfg)):
                ub[var(si, k, 0)] = 1.0 if k == fix_root[si] else 0.0
    A = sps.csr_matrix((V, (R, Cc)), shape=(nrow, nv))
    r = milp(-obj, constraints=LinearConstraint(A, np.array(lo), np.array(hi)),
             integrality=np.r_[np.ones(nu), np.zeros(nn)], bounds=Bounds(lb, ub), options={"mip_rel_gap": 0.0})
    if r.x is None:
        return None, None, None
    pick = np.zeros((nn, len(TERMS)), dtype=int)
    for n in range(nn):
        for si, tm in enumerate(TERMS):
            pick[n, si] = int(np.argmax(r.x[n * NCFG + OFF[si]: n * NCFG + OFF[si + 1]]))
    flows = [{"净购置": float(sum(v * r.x[c] for c, v in buy[n].items())),
              "支出合计": float(sum(v * r.x[c] for c, v in spend[n].items()))} for n in range(nn)]
    return pick, float(obj @ r.x), flows


def leaf_paths(nodes, pick):
    """把节点决策展开成每个叶子情景下各站的三年路径及其需求路径、概率。"""
    out = []
    for nd in nodes:
        if nd["stage"] == T - 1:
            chain = ancestors(nodes, nd["id"])
            g = [nodes[a]["g"] for a in chain]
            paths = [tuple(tm.cfg[pick[a, si]] for a in chain) for si, tm in enumerate(TERMS)]
            out.append({"leaf": nd["id"], "g": g, "p": nd["p"], "paths": paths})
    return out


def evaluate_policy(leaves):
    """逐情景核算（调用 roll_core.realize，与确定性模型同一口径）。"""
    rows = []
    for lf in leaves:
        r = rc.realize(lf["paths"], lf["g"])
        rows.append({"任务量路径": "→".join(f"{v:.1f}" for v in lf["g"]), "概率": lf["p"], "净现值": r["npv"],
                     "2027台数": int(r["units"][0]), "2028台数": int(r["units"][1]), "2029台数": int(r["units"][2]),
                     "2028覆盖率": r["cov"][1], "2029覆盖率": r["cov"][2], "三年支出": float(r["cash"].sum())})
    return pd.DataFrame(rows)


def stats(df):
    w = df["概率"].values; v = df["净现值"].values
    order = np.argsort(v); cw = np.cumsum(w[order])
    tail = order[: int(np.searchsorted(cw, 0.25 - 1e-12)) + 1]            # 最差 25% 情景的条件均值
    wt = w[tail].copy(); wt[-1] -= max(0.0, cw[len(tail) - 1] - 0.25)
    return {"期望净现值": float(w @ v), "最坏情景净现值": float(v.min()), "最差25%情景均值": float(wt @ v[tail] / wt.sum()),
            "期望三年支出": float(w @ df["三年支出"].values), "期望2029台数": float(w @ df["2029台数"].values)}


if __name__ == "__main__":
    tree = make_tree()
    leaves_g = [(nd["id"], [tree[a]["g"] for a in ancestors(tree, nd["id"])], nd["p"]) for nd in tree if nd["stage"] == T - 1]

    # ---------- 0. 核对：单路径“树”应与确定性多期规划的最优值一致 ----------
    chk = {}
    for nm, g in {"平稳": [1.0, 1.0, 1.0], "上行": [1.0, 1.1, 1.2], "下行": [1.0, 0.9, 0.8]}.items():
        _, v_tree, _ = solve_tree(single_path(g))
        _, v_path, _ = rc.solve_stage(g)
        chk[nm] = {"节点模型": v_tree, "路径模型": v_path}
        assert abs(v_tree - v_path) < 1e-4, (nm, v_tree, v_path)

    # ---------- 1. 随机规划解（RP） ----------
    pick, rp, flows = solve_tree(tree)
    L = leaf_paths(tree, pick)
    df_sp = evaluate_policy(L)
    assert abs(df_sp["概率"] @ df_sp["净现值"] - rp) < 1e-4

    # ---------- 2. 期望值解的期望结果（EEV）与完全信息解（WS） ----------
    ev_paths, _, _ = rc.solve_stage([1.0, 1.0, 1.0])
    root_ev = [TERMS[si].cfg.index(ev_paths[si][0]) for si in range(len(TERMS))]
    pick_ev, eev, _ = solve_tree(tree, fix_root=root_ev)
    ws_rows = []
    for leaf, g, p in leaves_g:
        _, v, _ = rc.solve_stage(g)
        ws_rows.append({"任务量路径": "→".join(f"{x:.1f}" for x in g), "概率": p, "净现值": v})
    ws = float(sum(r["概率"] * r["净现值"] for r in ws_rows))

    # ---------- 3. 对照策略在九个情景上的表现 ----------
    comp = {"随机规划": df_sp}
    for sn in ["滚动优化", "一次到位", "预留裕度", "等待降价", "按危险等级分三批"]:
        rows = []
        for leaf, g, p in leaves_g:
            r = rc.realize(rc.strategy(sn, g), g)
            rows.append({"任务量路径": "→".join(f"{x:.1f}" for x in g), "概率": p, "净现值": r["npv"],
                         "2027台数": int(r["units"][0]), "2028台数": int(r["units"][1]), "2029台数": int(r["units"][2]),
                         "2028覆盖率": r["cov"][1], "2029覆盖率": r["cov"][2], "三年支出": float(r["cash"].sum())})
        comp["确定性滚动" if sn == "滚动优化" else sn] = pd.DataFrame(rows)
    tab = pd.DataFrame({k: stats(v) for k, v in comp.items()}).T
    tab.index.name = "策略"
    for c in ("期望净现值", "最坏情景净现值"):                    # 与随机规划相比的差额，正文直接引用
        tab[c + "较随机规划"] = tab[c] - tab.loc["随机规划", c]
    tab["期望值与完全信息解的差距"] = ws - tab["期望净现值"]       # 随机规划一行即 EVPI
    tab.round(3).to_csv(f"{RES}/q4_sp_strategy.csv", encoding="utf-8-sig")
    allrows = pd.concat([v.assign(策略=k) for k, v in comp.items()])
    allrows["完全信息最优净现值"] = allrows["任务量路径"].map({r["任务量路径"]: r["净现值"] for r in ws_rows})
    allrows["与完全信息最优解的差距"] = allrows["完全信息最优净现值"] - allrows["净现值"]     # 随机规划一行按概率加权即 EVPI
    allrows.round(4).to_csv(f"{RES}/q4_sp_scenarios.csv", index=False, encoding="utf-8-sig")

    # ---------- 4. 节点预案：各节点的增购清单 ----------
    rows = []
    for nd in tree:
        n, p = nd["id"], nd["parent"]
        tot = 0
        for si, tm in enumerate(TERMS):
            now = tm.cfg[pick[n, si]]; prev = tm.cfg[pick[p, si]] if p >= 0 else tuple([0] * len(tm.s.js))
            for k, j in enumerate(tm.s.js):
                d = now[k] - prev[k]
                if d:
                    tot += d
                    rows.append({"节点": n, "年份": mb.YEARS[nd["stage"]], "父节点": p, "任务量系数": nd["g"], "到达概率": nd["p"],
                                 "站点": S.index[tm.s.i], "场景": S["场景"].iloc[tm.s.i], "危险等级": S["危险等级"].iloc[tm.s.i],
                                 "型号": P["型号"].iloc[j], "机型": P["机型"].iloc[j], "台数": int(d)})
    plan = pd.DataFrame(rows)
    plan.to_csv(f"{RES}/q4_sp_plan.csv", index=False, encoding="utf-8-sig")
    node_tab = []
    for nd in tree:
        n = nd["id"]
        units = int(sum(TERMS[si].units[pick[n, si]] for si in range(len(TERMS))))
        cov = sum(TERMS[si].serve(nd["g"])[0][pick[n, si]] for si in range(len(TERMS))) / (D0.sum() * nd["g"])
        add = int(plan.loc[plan["节点"] == n, "台数"].sum()) if len(plan) else 0
        node_tab.append({"节点": n, "年份": mb.YEARS[nd["stage"]], "父节点": nd["parent"], "任务量系数": nd["g"], "到达概率": nd["p"],
                         "当年增购": add, "累计台数": units, "任务覆盖率": cov, "当年净购置": flows[n]["净购置"],
                         "当年支出": flows[n]["支出合计"]})
    node_tab = pd.DataFrame(node_tab)
    node_tab.round(4).to_csv(f"{RES}/q4_sp_nodes.csv", index=False, encoding="utf-8-sig")

    # ---------- 5. 对情景概率的稳健性：2027 年决策是否改变 ----------
    prob_chk = {}
    for nm, pr in {"悲观(0.40,0.40,0.20)": (0.40, 0.40, 0.20), "基准(0.25,0.50,0.25)": PROB, "乐观(0.20,0.40,0.40)": (0.20, 0.40, 0.40),
                   "等概率(1/3,1/3,1/3)": (1 / 3, 1 / 3, 1 / 3)}.items():
        tr = make_tree(prob=pr)
        pk, v, _ = solve_tree(tr)
        prob_chk[nm] = {"期望净现值": v, "2027台数": int(sum(TERMS[si].units[pk[0, si]] for si in range(len(TERMS)))),
                        "2027决策与基准相同": bool(np.array_equal(pk[0], pick[0]))}

    # ---------- 6. 各场景需求独立波动时首批决策的表现（情景树之外的检验） ----------
    # 每个场景的任务量系数各自按与情景树相同的规则演化；策略为“2027 年执行随机规划的首批决策，
    # 以后每年按观测到的各场景任务量重解”，与事先知道整条路径的最优解比较
    rng = np.random.default_rng(SEED)
    first = [TERMS[si].cfg[pick[0, si]] for si in range(len(TERMS))]
    cN = [rc.to_cfg(s, rc.X0[s.i]) for s in SITES]
    het = []
    for m in range(N_HETERO):
        d1 = rng.choice([-STEP, 0.0, STEP], size=NG, p=PROB)
        d2 = rng.choice([-STEP, 0.0, STEP], size=NG, p=PROB)
        g = [np.ones(len(SITES)), np.round(1 + d1, 4)[SCENE_ID], np.round(1 + d1 + d2, 4)[SCENE_ID]]
        ws_paths, v_ws, _ = rc.solve_stage(g)
        r_pol = rc.realize(rc.rolling(g, first=first), g)
        r_one = rc.realize([(c, c, c) for c in cN], g)
        het.append({"路径": m, **{f"2028_{SCENES[k]}": 1 + d1[k] for k in range(NG)},
                    **{f"2029_{SCENES[k]}": 1 + d1[k] + d2[k] for k in range(NG)},
                    "完全信息净现值": v_ws, "首批加逐年重解净现值": r_pol["npv"], "一次到位净现值": r_one["npv"],
                    "首批加逐年重解_差距": v_ws - r_pol["npv"], "一次到位_差距": v_ws - r_one["npv"],
                    "2029台数": int(r_pol["units"][2]), "2029覆盖率": float(r_pol["cov"][2]),
                    "完全信息首批不同的站点数": int(sum(a[0] != b for a, b in zip(ws_paths, first)))})
    het = pd.DataFrame(het)
    het.round(4).to_csv(f"{RES}/q4_sp_hetero.csv", index=False, encoding="utf-8-sig")
    hetero = {"路径数": N_HETERO,
              "首批加逐年重解_差距均值": float(het["首批加逐年重解_差距"].mean()),
              "首批加逐年重解_差距95%分位": float(het["首批加逐年重解_差距"].quantile(0.95)),
              "首批加逐年重解_差距最大": float(het["首批加逐年重解_差距"].max()),
              "首批加逐年重解_差距最大占比": float((het["首批加逐年重解_差距"] / het["完全信息净现值"]).max()),
              "一次到位_差距均值": float(het["一次到位_差距"].mean()), "一次到位_差距最大": float(het["一次到位_差距"].max()),
              "完全信息首批与随机规划首批相同的路径占比": float((het["完全信息首批不同的站点数"] == 0).mean()),
              "完全信息首批不同的站点数_最大": int(het["完全信息首批不同的站点数"].max()),
              "2029台数范围": [int(het["2029台数"].min()), int(het["2029台数"].max())],
              "2029覆盖率_最小": float(het["2029覆盖率"].min())}

    root_units = int(node_tab.loc[0, "累计台数"])
    same_root = bool(np.array_equal(pick[0], np.array(root_ev)))
    save_json({
        "情景树": {"步长": STEP, "概率": list(PROB), "节点数": len(tree), "情景数": len(leaves_g), "0-1变量数": NCFG * len(tree)},
        "节点模型与路径模型核对": chk,
        "随机规划期望净现值_RP": rp, "期望值解的期望结果_EEV": eev, "完全信息期望净现值_WS": ws,
        "随机解价值_VSS": rp - eev, "完全信息价值_EVPI": ws - rp,
        "EVPI占RP比例": (ws - rp) / rp,
        "2027决策与确定性最优的第一阶段相同": same_root,
        "2027购置台数": root_units,
        "2027未购站点": [S.index[TERMS[si].s.i] for si in range(len(TERMS)) if TERMS[si].units[pick[0, si]] == 0],
        "策略比较": tab.round(3).to_dict(orient="index"),
        "概率稳健性": prob_chk,
        "场景异质检验": hetero,
        "完全信息解逐情景": ws_rows,
    }, "q4_sp_summary.json")

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    print(chk); print("RP %.2f  EEV %.2f  WS %.2f  VSS %.2f  EVPI %.2f" % (rp, eev, ws, rp - eev, ws - rp))
    print(tab.round(1).to_string()); print(node_tab.round(3).to_string()); print(plan.to_string()); print(df_sp.round(2).to_string())
    print(prob_chk); print(hetero)
