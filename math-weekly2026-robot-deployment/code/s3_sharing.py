# -*- coding: utf-8 -*-
"""站点独立假设的检验（转运半径测算）：允许邻近站点共享设备时的净现值最优方案。

附件 2 的字段说明指出站点坐标“支持部署图与转运半径测算”。本程序在 x_ij 整数规划的基础上增加共享变量：
驻在站点 i 的产品 j 每天可以派 n(i,d,j) 台到路程不超过 r、且该产品同样准入的站点 d，完成任务量 t(i,d,j)。
  路程      按经纬度换算的直角距离（东西向与南北向距离之和）。
  转运时间  每台派出设备每天往返一次，速度取产品移动速度与附件 3b 限速 1.0 m/s 中的较小者，从工时中扣除。
  台数上限  任一站点的驻站设备与派入设备之和不超过该站的台数上限。
  配套      有设备作业的站点（无论驻站还是派入）都计一次配套改造费；充电桩设在驻点，
            派往服务时段更长的站点而需要换电的设备独占一桩。
  调拨成本  每条启用的共享线路 i→d 计年调拨成本 c（附件没有给出，用来求盈亏平衡点）。
产能有两种核算口径：
  保守口径  一台设备的工作日按比例分给各站，在站点 d 的折算产能为 kappa(d,j)，各站占用比例与转运占用之和
            不超过 1；各站服务时段完全重叠时这样的安排仍然可行。
  乐观口径  一台设备每天有 16 h 的工作时间，在每个站点的作业时长不超过该站的服务时长，总时长（含转运）
            不超过 16 h；它忽略了各站服务时段的重叠，是共享收益的上界。

求解：共享只发生在连通的站点组内，各组之间只通过场景覆盖率下限和资金约束耦合（资金约束始终是松的，
在 audit() 中断言）。先逐组精确求解，若某个场景的下限不满足，就把涉及该场景的组合并后带下限重解，
直到全部下限成立；所得解对放松问题最优而对原问题可行，因而是原问题的最优解。为加快分支定界，
各站先剔除被同站另一款产品全面压制的产品（无损），并加入按需求量收紧的联动约束和只用于分支的
台数汇总变量，它们都不改变最优值。每个解都用 audit() 脱离求解器重新核算一遍。"""
import numpy as np
import pandas as pd
import scipy.sparse as sps
from scipy.optimize import Bounds, LinearConstraint, milp

import model_base as mb
from common import RES, SCENES, save_json
from opt_core import ADMIT, ANNUITY, NG, NS, SCENE_ID, SWAP, P, S, build_instance, evaluate_x, reach_bound

inst = build_instance()
D, KAP, EFF, U, SF = inst["D"], inst["kap"], inst["eff"], inst["U"], inst["sf"]
ROUTE = mb.site_dist(rect=True)                                            # 站点之间的路程（km）
ZONE = S["区域"].values.astype(object)
X0 = np.load(f"{RES}/q3_recommended_X.npy")
BASE = evaluate_x(inst, X0)
ANN_FLAT = sum((1 + mb.DISC) ** (-k) for k in range(1, mb.LIFE + 1))      # 等额年支出的现值系数
QCAP = mb.ETA * P["产能"].values                                           # 一台设备 16 h 的任务量
SPEED = np.minimum(P["速度"].values, mb.ROAD_SPEED)                        # 转运速度（m/s）
FLOOR = reach_bound(inst)[1]
GAIN = ANNUITY * inst["L"][:, None] / D[:, None] * EFF                     # 站点 d 由产品 j 完成一单的节约现值
TIE = 1e-3                                                                 # 线路与派出台数的微小惩罚：收益相同时少调拨


def trip_hours(i, d, j):
    """产品 j 在站点 i、d 之间往返一次的时间（h）。"""
    return 2 * ROUTE[i, d] * 1000 / SPEED[j] / 3600


def trip_share(i, d, j, mode):
    """往返一次占用一台设备工作日的比例。保守口径按两站中较短的服务时段折算。"""
    return trip_hours(i, d, j) / (mb.SHIFT_REF * (min(SF[i], SF[d]) if mode == "保守" else 1.0))


def neighbours(radius):
    """可共享的有向线路 (i, d)：路程不超过半径，且至少有一款产品在两站都准入。"""
    return {(i, d) for i in range(NS) for d in range(NS)
            if i != d and ROUTE[i, d] <= radius + 1e-9 and (ADMIT[i] & ADMIT[d]).any()}


def components(links):
    """按共享线路把站点分成连通组。"""
    lab = list(range(NS))

    def find(a):
        while lab[a] != a:
            a = lab[a]
        return a

    for i, d in links:
        lab[find(i)] = find(d)
    groups = {}
    for i in range(NS):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def useful_products(i, links):
    """站点 i 值得考虑的驻站产品：剔除被同站另一款产品全面压制者（无损）。产品 b 压制 a，是指 b 的全周期成本
    不高、换电情况相同、转运不慢，并且在本站和每个可达邻站都满足“a 准入则 b 准入，且 b 的产能、替代效率
    不低，b 不比 a 更需要换电”；此时把 a 逐台换成 b，方案仍可行而净现值不降。"""
    reach = [i] + sorted(d for (a, d) in links if a == i)
    cand = list(np.where(ADMIT[i])[0])

    def beats(b, a):
        if inst["lcc"][i, b] > inst["lcc"][i, a] + 1e-12 or SWAP[i, b] != SWAP[i, a] or SPEED[b] < SPEED[a]:
            return False
        return all((not ADMIT[d, a]) or (ADMIT[d, b] and KAP[d, b] >= KAP[d, a] and EFF[d, b] >= EFF[d, a]
                                         and SWAP[d, b] <= SWAP[d, a]) for d in reach)

    keep = []
    for a in cand:
        if not any(beats(b, a) and (not beats(a, b) or b < a) for b in cand if b != a):
            keep.append(a)
    return keep


def solve_block(sts, links, mode, link_cost, floor_scenes=()):
    """在站点集合 sts 内求净现值最优方案；floor_scenes 中的场景施加覆盖率下限（其站点须全部在 sts 内）。
    返回 x[(i,j)]（驻站台数）、own[(i,j)]（本站任务量）、away[(i,d,j)]=(任务量, 派出台数)。"""
    pairs = [(i, j) for i in sts for j in useful_products(i, links)]
    if not pairs:
        return {"x": {}, "own": {}, "away": {}, "obj": 0.0}
    trip = [(k, d) for k, (i, j) in enumerate(pairs) for d in sts
            if d == i or ((i, d) in links and ADMIT[d, j])]
    away = [m for m, (k, d) in enumerate(trip) if pairs[k][0] != d]
    aid = {m: n for n, m in enumerate(away)}
    lk = sorted({(pairs[trip[m][0]][0], trip[m][1]) for m in away})
    lid = {e: n for n, e in enumerate(lk)}
    pos = {i: n for n, i in enumerate(sts)}
    comp = [g for g in components({e for e in links if e[0] in pos and e[1] in pos}) if g[0] in pos]
    nx, nt, na, ns, nl, nc = len(pairs), len(trip), len(away), len(sts), len(lk), len(comp)
    # 变量依次为 x, t, n, y, z, e, v, w，以及两组只用于分支的汇总整数变量：各站驻站台数 s、各连通组台数 g
    ot, on, oy, oz, oe, ov, ow, os_, og = np.cumsum([nx, nt, na, ns, ns, nx, nx, nl, ns])
    nv = og + nc
    R, C, V, lo, hi = [], [], [], [], []

    def add(coef, l, h):
        r = len(lo)
        for c, v in coef:
            R.append(r); C.append(c); V.append(v)
        lo.append(l); hi.append(h)

    by_pair = {}
    for m, (k, _) in enumerate(trip):
        by_pair.setdefault(k, []).append(m)
    ub_e, ub_v = np.zeros(nx), np.zeros(nx)
    for k, (i, j) in enumerate(pairs):
        ms = by_pair[k]
        out = [m for m in ms if m in aid]
        ride = [(on + aid[m], trip_share(i, trip[m][1], j, mode)) for m in out]
        if mode == "保守":                                   # 各站占用比例与转运占用之和不超过台数
            add([(ot + m, 1.0 / KAP[trip[m][1], j]) for m in ms] + ride + [(k, -1.0)], -np.inf, 0.0)
        else:                                                # 16 h 工时预算；本站作业不超过本站服务时长
            add([(ot + m, 1.0 / QCAP[j]) for m in ms] + ride + [(k, -1.0)], -np.inf, 0.0)
            add([(ot + m, 1.0) for m in ms if m not in aid] + [(k, -KAP[i, j])], -np.inf, 0.0)
        for m in out:                                        # 派出的设备才能在邻站作业，派出台数不超过驻站台数
            add([(ot + m, 1.0), (on + aid[m], -KAP[trip[m][1], j])], -np.inf, 0.0)
            add([(on + aid[m], 1.0), (k, -1.0)], -np.inf, 0.0)
        long = [m for m in out if SWAP[trip[m][1], j] and not SWAP[i, j]]
        if long:                                             # 派往需要换电的站点：该款设备改为独占充电桩
            ub_e[k], ub_v[k] = U[i], 1.0
            for m in long:
                add([(on + aid[m], 1.0), (ov + k, -float(U[i]))], -np.inf, 0.0)
            add([(oe + k, 1.0), (k, -1.0), (ov + k, -float(U[i]))], -float(U[i]), np.inf)
    for i in sts:
        own = [k for k, (a, _) in enumerate(pairs) if a == i]
        come = [on + aid[m] for m in away if trip[m][1] == i]
        here = [ot + m for m, (_, d) in enumerate(trip) if d == i]
        if own or come:                                      # 驻站与派入设备之和不超过台数上限；有设备作业即需配套
            add([(k, 1.0) for k in own] + [(c, 1.0) for c in come] + [(oy + pos[i], -float(U[i]))], -np.inf, 0.0)
        add([(c, 1.0) for c in here] + [(oy + pos[i], -D[i])], -np.inf, 0.0)   # 覆盖不超过需求（未配套的站点为 0）
        reg = [k for k in own if not SWAP[i, pairs[k][1]]]
        if reg:
            add([(oz + pos[i], float(mb.PILE_RATIO))] + [(k, -1.0) for k in reg], 0.0, np.inf)     # 常规充电桩
            for k in reg:                                    # 加强：没有常规充电桩时这些设备完成不了任何任务
                for m in by_pair[k]:
                    add([(ot + m, 1.0), (oz + pos[i], -min(D[trip[m][1]], KAP[trip[m][1], pairs[k][1]] * U[i]))],
                        -np.inf, 0.0)
    for (i, d), n in lid.items():                            # 线路未启用则不能派出，也不能完成邻站任务
        ms = [m for m in away if pairs[trip[m][0]][0] == i and trip[m][1] == d]
        add([(on + aid[m], 1.0) for m in ms] + [(ow + n, -float(min(U[i], U[d])))], -np.inf, 0.0)
        add([(ot + m, 1.0) for m in ms] + [(ow + n, -D[d])], -np.inf, 0.0)
    for g in floor_scenes:                                   # 场景覆盖率下限
        add([(ot + m, 1.0) for m, (_, d) in enumerate(trip) if SCENE_ID[d] == g],
            FLOOR[g] * D[SCENE_ID == g].sum(), np.inf)
    for i in sts:                                            # 汇总变量的定义（不改变可行域，只让分支落在台数合计上）
        add([(k, 1.0) for k, (a, _) in enumerate(pairs) if a == i] + [(os_ + pos[i], -1.0)], 0.0, 0.0)
    for n, g in enumerate(comp):
        add([(os_ + pos[i], 1.0) for i in g] + [(og + n, -1.0)], 0.0, 0.0)
    c = np.zeros(nv)
    for k, (i, j) in enumerate(pairs):
        c[k] = inst["lcc"][i, j]
    for m, (k, d) in enumerate(trip):
        c[ot + m] = -GAIN[d, pairs[k][1]]
    c[on:oy] = TIE
    c[oy:oz] = mb.SITE_COST
    c[oz:oe] = mb.PILE_COST
    c[oe:ov] = mb.PILE_COST
    c[ow:os_] = (link_cost + TIE) * ANN_FLAT
    cap = [float(U[i]) for i, _ in pairs]
    ub = np.r_[cap, [D[d] for _, d in trip], [cap[trip[m][0]] for m in away], np.ones(ns),
               np.ceil(U[sts] / mb.PILE_RATIO), ub_e, ub_v, np.ones(nl), U[sts].astype(float),
               [float(U[g].sum()) for g in comp]]
    integ = np.r_[np.ones(nx), np.zeros(nt), np.ones(na + 2 * ns), np.zeros(nx), np.ones(nx + nl + ns + nc)]
    A = sps.csr_matrix((V, (R, C)), shape=(len(lo), nv))
    r = milp(c, constraints=LinearConstraint(A, np.array(lo), np.array(hi)), integrality=integ,
             bounds=Bounds(np.zeros(nv), ub), options={"mip_rel_gap": 0.0, "time_limit": 1800})
    assert r.status == 0, r.message
    obj = -r.fun + TIE * (r.x[on:oy].sum() + ANN_FLAT * r.x[ow:os_].sum())     # 去掉微小惩罚后的净现值
    sol = {"x": {}, "own": {}, "away": {}, "obj": float(obj)}
    for k, (i, j) in enumerate(pairs):
        if r.x[k] > 0.5:
            sol["x"][(i, j)] = int(round(r.x[k]))
    for m, (k, d) in enumerate(trip):
        i, j = pairs[k]
        if r.x[ot + m] > 1e-7:
            if d == i:
                sol["own"][(i, j)] = float(r.x[ot + m])
            else:
                sol["away"][(i, d, j)] = (float(r.x[ot + m]), int(round(r.x[on + aid[m]])))
    return sol


def audit(sol, mode, link_cost, radius):
    """脱离求解器核算一个共享方案：逐条检查可行性，并由台数、任务量重新计算净现值。"""
    X = np.zeros_like(X0)
    for (i, j), v in sol["x"].items():
        X[i, j] = v
    cover, used, come, piles_extra = np.zeros(NS), {}, np.zeros(NS), 0.0
    saving, hours = 0.0, 0.0
    for (i, j), t in sol["own"].items():
        cover[i] += t; saving += GAIN[i, j] * t
        used[(i, j)] = used.get((i, j), 0.0) + (t / KAP[i, j] if mode == "保守" else t / QCAP[j])
        assert t <= KAP[i, j] * X[i, j] + 1e-6
    for (i, d, j), (t, n) in sol["away"].items():
        assert ADMIT[d, j] and ROUTE[i, d] <= radius + 1e-9 and 1 <= n <= X[i, j] and t <= KAP[d, j] * n + 1e-6
        cover[d] += t; saving += GAIN[d, j] * t; come[d] += n; hours += n * trip_hours(i, d, j)
        used[(i, j)] = used.get((i, j), 0.0) + (t / KAP[d, j] if mode == "保守" else t / QCAP[j]) \
            + n * trip_share(i, d, j, mode)
    for (i, j), v in used.items():
        assert v <= X[i, j] + 1e-6, "设备工时超限"
    active = (X.sum(1) + come) > 0
    assert (cover <= D + 1e-6).all() and (X.sum(1) + come <= U).all()
    for g in range(NG):
        assert cover[SCENE_ID == g].sum() >= FLOOR[g] * D[SCENE_ID == g].sum() - 1e-6, "场景覆盖率下限"
    for (i, j), v in sol["x"].items():                       # 派往需换电站点的设备独占一桩
        if not SWAP[i, j] and any(SWAP[d, jj] for (a, d, jj) in sol["away"] if a == i and jj == j):
            piles_extra += v
    reg = np.array([X[i][~SWAP[i]].sum() for i in range(NS)])
    links = {(i, d) for (i, d, _) in sol["away"]}
    cost = float((inst["lcc"] * X).sum() + mb.SITE_COST * active.sum()
                 + mb.PILE_COST * (np.ceil(reg / mb.PILE_RATIO).sum() + piles_extra) + link_cost * ANN_FLAT * len(links))
    net, om1 = float((X * inst["net"][None, :]).sum()), float((X * inst["om1"][None, :]).sum())
    assert net <= mb.BUY_SHARE * mb.BUDGET and om1 <= mb.OM1_CAP          # 资金约束
    hosted = X.sum(1) > 0
    return {"净现值": saving - cost, "台数": int(X.sum()), "驻有设备的站点": int(hosted.sum()),
            "由邻站设备服务的站点": int(((cover > 1e-6) & ~hosted).sum()), "任务覆盖率": float(cover.sum() / D.sum()),
            "共享线路数": len(links), "派出台次": int(sum(n for _, n in sol["away"].values())),
            "日均转运时间_h": hours, "产能利用率": float(sum(used.values()) / max(X.sum(), 1)),
            "X": X, "cover": cover, "used": used}


def solve_sharing(radius, mode="保守", link_cost=0.0):
    """radius: 共享半径（km）；link_cost: 每条共享线路的年调拨成本（万元/年）。返回最优方案及其指标。"""
    links = neighbours(radius)
    blocks = [(sorted(g), ()) for g in components(links)]    # (站点组, 施加下限的场景)
    sols = [solve_block(b, links, mode, link_cost) for b, _ in blocks]
    while True:
        cover = np.zeros(NS)
        for s in sols:
            for (i, _), t in s["own"].items():
                cover[i] += t
            for (_, d, _), (t, _) in s["away"].items():
                cover[d] += t
        bad = [g for g in range(NG) if cover[SCENE_ID == g].sum() < FLOOR[g] * D[SCENE_ID == g].sum() - 1e-6]
        if not bad:
            break
        enforce = set(bad)                                   # 把涉及未达标场景的组并成一组，带下限重解
        for b, fs in blocks:
            if any(SCENE_ID[i] in bad for i in b):
                enforce |= set(fs)
        merge = [n for n, (b, fs) in enumerate(blocks) if any(SCENE_ID[i] in enforce for i in b)]
        union = sorted(i for n in merge for i in blocks[n][0])
        blocks = [bf for n, bf in enumerate(blocks) if n not in merge] + [(union, tuple(sorted(enforce)))]
        sols = [s for n, s in enumerate(sols) if n not in merge] + \
               [solve_block(union, links, mode, link_cost, tuple(sorted(enforce)))]
    sol = {key: {k: v for s in sols for k, v in s[key].items()} for key in ("x", "own", "away")}
    out = audit(sol, mode, link_cost, radius)
    assert abs(out["净现值"] - sum(s["obj"] for s in sols)) < 1e-3, "独立核算的净现值应与求解器的目标值一致"
    return out | {"半径": radius, "口径": mode, "线路年成本": link_cost, "候选线路数": len(links) // 2,
                  "最大站点组": max(len(b) for b, _ in blocks), "sol": sol}


COLS = ["净现值", "台数", "驻有设备的站点", "由邻站设备服务的站点", "任务覆盖率", "共享线路数", "派出台次", "日均转运时间_h",
        "产能利用率"]
REF = ("保守", 1.5)                                          # 基准情形：路程 1.5 km 以内（往返 50 min）、保守口径


def cost_scan(radius, mode):
    """线路年成本逐步提高（先每 3 万元一档，再在最后一档内逐万元加密），直到最优方案不再使用共享线路。"""
    out = {}

    def run(cost):
        if cost not in out:
            s = solve_sharing(radius, mode, float(cost))
            out[cost] = {"半径": radius, "线路年成本": cost, "每线路每日成本_元": cost * 1e4 / 365} \
                | {k: s[k] for k in COLS} | {"净现值增益": s["净现值"] - BASE["npv"]}
            print(f"半径 {radius:.1f} km，线路年成本 {cost:2d} 万元：{s['台数']} 台，{s['共享线路数']:2d} 条线路，"
                  f"净现值增益 {s['净现值'] - BASE['npv']:8.2f} 万元", flush=True)
        return out[cost]["共享线路数"]

    cost = 0
    while run(cost) > 0:
        cost += 3
    for c in range(cost - 2, cost):
        run(c)
    return pd.DataFrame([out[c] for c in sorted(out)])


def main():
    # ---------- 1. 不允许共享时应回到推荐方案 ----------
    chk = solve_sharing(0.0)
    assert abs(chk["净现值"] - BASE["npv"]) < 1e-4 and np.array_equal(chk["X"], X0)

    # ---------- 2. 转运半径测算：不同共享半径、两种口径下的最优方案（调拨成本为 0，即共享收益的上限） ----------
    rows, keep = [], {}
    for mode, rad in [("不共享", 0.0)] + [(m, r) for m in ["保守", "乐观"] for r in [1.0, 1.5, 2.0]]:
        s = chk if rad == 0 else solve_sharing(rad, mode)
        keep[(mode, rad)] = s
        rows.append({"半径": rad, "口径": mode, "往返时间_min": 2 * rad * 1000 / mb.ROAD_SPEED / 60,
                     "候选线路数": s["候选线路数"], "最大站点组": s["最大站点组"]}
                    | {k: s[k] for k in COLS}
                    | {"净现值增益": s["净现值"] - BASE["npv"], "增益占比": s["净现值"] / BASE["npv"] - 1,
                       "台数变化": s["台数"] - BASE["units"]})
        print(f"{mode}口径，半径 {rad:.1f} km：{s['台数']} 台，{s['共享线路数']:2d} 条线路，净现值 {s['净现值']:.2f} 万元"
              f"（{rows[-1]['增益占比'] * 100:+.2f}%）", flush=True)
    pd.DataFrame(rows).round(4).to_csv(f"{RES}/q3_sharing.csv", index=False, encoding="utf-8-sig")

    # ---------- 3. 调拨成本的盈亏平衡 ----------
    scan = pd.concat([cost_scan(rad, REF[0]) for rad in [1.0, REF[1]]], ignore_index=True)
    scan.round(3).to_csv(f"{RES}/q3_sharing_cost.csv", index=False, encoding="utf-8-sig")

    # ---------- 4. 基准情形下的共享组：由共享线路连成的站点组及其台数、利用率（供部署图使用） ----------
    ref = keep[REF]
    sid, pid = list(S.index), list(P.index)
    flow = pd.DataFrame([{"驻点": sid[i], "服务站点": sid[d], "产品": P.at[pid[j], "型号"], "派出台数": n,
                          "路程_km": ROUTE[i, d], "往返时间_h": trip_hours(i, d, j), "跨站任务量": t,
                          "驻点场景": SCENES[SCENE_ID[i]], "服务站点场景": SCENES[SCENE_ID[d]]}
                         for (i, d, j), (t, n) in sorted(ref["sol"]["away"].items())])
    flow.round(3).to_csv(f"{RES}/q3_sharing_links.csv", index=False, encoding="utf-8-sig")
    groups = sorted(components({(i, d) for (i, d, _) in ref["sol"]["away"]}), key=min)
    util_g = {}
    for n, g in enumerate(groups):                           # 共享组的产能利用率：组内设备被占用的工时比例
        units = ref["X"][g].sum()
        util_g[n] = sum(v for (i, _), v in ref["used"].items() if i in g) / units if units else np.nan
    host0 = X0.sum(1) > 0
    util0 = np.where(host0, BASE["cover"] / np.maximum(BASE["cap"], 1e-9), np.nan)
    pool = pd.DataFrame([{"共享组": n + 1, "站点": sid[i], "片区": ZONE[i], "场景": SCENES[SCENE_ID[i]], "任务量": D[i],
                          "共享方案台数": int(ref["X"][i].sum()), "推荐方案台数": int(X0[i].sum()),
                          "共享方案覆盖率": ref["cover"][i] / D[i], "推荐方案覆盖率": BASE["cover"][i] / D[i],
                          "共享组产能利用率": util_g[n], "推荐方案产能利用率": util0[i]}
                         for n, g in enumerate(groups) for i in sorted(g)])
    pool.round(4).to_csv(f"{RES}/q3_sharing_pools.csv", index=False, encoding="utf-8-sig")
    np.save(f"{RES}/q3_sharing_X.npy", ref["X"])
    grp = pool.groupby("共享组").agg(站点数=("站点", "size"), 共享=("共享方案台数", "sum"), 独立=("推荐方案台数", "sum"))
    single = X0.sum(1) == 1
    brk = {}
    for rad, d in scan.groupby("半径"):                      # 盈亏平衡点：仍有共享的最高成本与不再共享的最低成本
        on_, off = d[d["共享线路数"] > 0], d[d["共享线路数"] == 0]
        brk[f"{rad}"] = {"仍有共享的最高线路年成本": float(on_["线路年成本"].max()),
                         "不再共享的最低线路年成本": float(off["线路年成本"].min()),
                         "不再共享的最低线路成本_元每日": round(float(off["线路年成本"].min()) * 1e4 / 365, 0)}
    mid = scan[(scan["半径"] == REF[1]) & (scan["线路年成本"] == 6)].iloc[0]
    px, py, _ = mb.site_xy()
    centre = lambda w: np.array([(w * px).sum() / w.sum(), (w * py).sum() / w.sum()])       # 加权重心（km）
    c_need, c_n, c_sh = centre(D), centre(X0.sum(1).astype(float)), centre(ref["X"].sum(1).astype(float))
    multi = pool[pool.groupby("共享组")["站点"].transform("size") > 1]
    big = multi[multi["共享组"] == multi.groupby("共享组")["推荐方案台数"].sum().sub(
        multi.groupby("共享组")["共享方案台数"].sum()).idxmax()]                             # 减少台数最多的共享组
    save_json({
        "基准情形": {"半径_km": REF[1], "口径": REF[0], "往返时间_min": round(2 * REF[1] * 1000 / mb.ROAD_SPEED / 60, 1)},
        "转运速度上限_m每秒": mb.ROAD_SPEED,
        "推荐方案_产能利用率": round(chk["产能利用率"], 4),
        "推荐方案_单台站点数": int(single.sum()),
        "推荐方案_单台站点产能利用率中位数": round(float(np.median(util0[single])), 4),
        "推荐方案_利用率低于一半的站点数": int((util0[host0] < 0.5).sum()),
        "基准情形_净现值": round(ref["净现值"], 2), "基准情形_净现值增益": round(ref["净现值"] - BASE["npv"], 2),
        "基准情形_增益占比": round(ref["净现值"] / BASE["npv"] - 1, 5),
        "基准情形_台数": ref["台数"], "基准情形_台数变化": ref["台数"] - BASE["units"],
        "基准情形_驻有设备的站点": ref["驻有设备的站点"], "基准情形_由邻站设备服务的站点": ref["由邻站设备服务的站点"],
        "基准情形_任务覆盖率": round(ref["任务覆盖率"], 4), "基准情形_共享线路数": ref["共享线路数"],
        "基准情形_派出台次": ref["派出台次"], "基准情形_日均转运时间_h": round(ref["日均转运时间_h"], 2),
        "基准情形_产能利用率": round(ref["产能利用率"], 4),
        "基准情形_多站共享组数": int((grp["站点数"] > 1).sum()),
        "基准情形_共享组内台数": {"共享": int(grp.loc[grp["站点数"] > 1, "共享"].sum()),
                           "独立": int(grp.loc[grp["站点数"] > 1, "独立"].sum())},
        "基准情形_共享组产能利用率范围": [round(float(multi["共享组产能利用率"].min()), 4),
                             round(float(multi["共享组产能利用率"].max()), 4)],
        "重心距离_km": {"任务量与推荐方案设备": round(float(np.hypot(*(c_n - c_need))), 4),
                    "任务量与共享方案设备": round(float(np.hypot(*(c_sh - c_need))), 4)},
        "减少台数最多的共享组": {"片区": big["片区"].iloc[0], "站点": list(big["站点"]),
                       "独立台数": int(big["推荐方案台数"].sum()), "共享台数": int(big["共享方案台数"].sum()),
                       "驻点": list(big.loc[big["共享方案台数"] > 0, "站点"]),
                       "独立时产能利用率范围": [round(float(big["推荐方案产能利用率"].min()), 4),
                                      round(float(big["推荐方案产能利用率"].max()), 4)],
                       "共享时任务覆盖率": round(float((big["共享方案覆盖率"] * big["任务量"]).sum() / big["任务量"].sum()), 4)},
        "各情形净现值增益占比": {f"{r['口径']}_{r['半径']}": round(r["增益占比"], 5) for r in rows[1:]},
        "各情形台数": {f"{r['口径']}_{r['半径']}": r["台数"] for r in rows[1:]},
        "盈亏平衡": brk,
        "基准情形_线路年成本为6万元时": {k: (round(float(v), 4) if isinstance(v, float) else int(v)) for k, v in mid.items()},
        "等额年支出现值系数": round(ANN_FLAT, 4),
    }, "q3_sharing.json")


if __name__ == "__main__":
    main()
