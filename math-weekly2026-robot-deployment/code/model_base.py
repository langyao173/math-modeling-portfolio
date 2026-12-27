# -*- coding: utf-8 -*-
"""全文共用的口径函数：准入判定、有效产能、成本核算。"""
import re

import numpy as np
import pandas as pd

from common import load

P, S, F, H, PAR = load()

ETA = PAR["单台日均产能折算系数"]          # 0.92
SHIFT_REF = 16.0                            # 双班在岗时长（h），单班 8 h 即减半
LIFE = int(PAR["设备设计寿命"])             # 6 年
DISC = PAR["折现率"]
RESID = PAR["残值率"]
OM_GROW = PAR["运维成本年增系数"]
WARR_CUT = PAR["质保期内运维减免"]
PILE_COST = PAR["充电桩单价"]
PILE_RATIO = int(PAR["充电桩配比"])
SITE_COST = PAR["单站配套改造费"]
SUB_CAP = PAR["单台补贴上限"]
BUDGET = PAR["专项资金总额"]
BUY_SHARE = PAR["采购支出占比上限"]
OM1_CAP = PAR["首年运维预算上限"]
COVER_MIN = PAR["场景覆盖率下限"]
KWH = PAR["单台日均能耗"]
E_PRICE = PAR["电价"]
YEARS = [2027, 2028, 2029]
PRICE_F = {2027: PAR["技术降价系数（2027）"], 2028: PAR["技术降价系数（2028）"], 2029: PAR["技术降价系数（2029）"]}
SUB_R = {2027: PAR["2027 年购置补贴比例"], 2028: PAR["2028 年购置补贴比例"], 2029: PAR["2029 年购置补贴比例"]}
LABOR_F = {2027: 1.0, 2028: PAR["人力成本上涨系数（2028）"], 2029: PAR["人力成本上涨系数（2029）"]}
# 附件 3b 对与人员近距离接触的 R2 环境规定的速度上限（1.0 m/s），站点之间转运时按此限速
ROAD_SPEED = float(re.search(r"速度上限\s*([\d.]+)\s*m/s", H.at["R2", "应急与安全装置要求"]).group(1))

GATES = ["机型接受", "防护等级", "防爆认证", "TRL", "适配阈值", "负载", "自由度", "续航", "精度", "泛化"]


def gate_table():
    """逐（站点, 产品）给出 10 道准入关卡的通过情况，返回长表。"""
    acc = S["可接受机型"].str.split(";")
    rows = []
    for s in S.index:
        st = S.loc[s]
        hz = st["危险等级"]
        for r in P.index:
            pr = P.loc[r]
            rows.append({
                "站点": s, "产品": r, "机型": pr["机型"], "场景": st["场景"],
                "机型接受": pr["机型"] in acc[s],
                "防护等级": pr["IP"] >= H.at[hz, "IP下限"],
                "防爆认证": (H.at[hz, "需防爆"] == 0) or pr["Ex"] == 1,
                "TRL": pr["TRL"] >= H.at[hz, "最低TRL"],
                "适配阈值": F.at[s, r] >= st["适配阈值"],
                "负载": pr["负载"] >= st["最低负载"],
                "自由度": pr["自由度"] >= st["最低自由度"],
                "续航": pr["续航"] >= st["最低续航"],
                "精度": pr["精度"] <= st["最高精度"],
                "泛化": pr["泛化"] >= st["最低泛化"],
                "适配分": F.at[s, r],
            })
    G = pd.DataFrame(rows)
    G["准入"] = G[GATES].all(axis=1)
    return G


def admit_matrix():
    """36x48 的 0/1 准入矩阵（10 道关卡全部通过）。"""
    G = gate_table()
    return G.pivot(index="站点", columns="产品", values="准入").loc[S.index, P.index].astype(int)


def shift_factor(hours=None):
    """班次折算：产能为双班（在岗 16 h）标称值，服务时段不足 16 h 按比例折减，24 h 站点按双班计。"""
    h = S["时长"] if hours is None else hours
    return np.minimum(1.0, h / SHIFT_REF)


def eff_capacity(demand_scale=1.0, mode="prop"):
    """单台有效日产能矩阵 kappa[i, j]（单/日）。mode='prop' 比例折算；'binary' 仅 24 h 站点按双班、其余减半。"""
    if mode == "prop":
        sf = shift_factor().values
    else:
        sf = np.where(S["时长"].values >= 24, 1.0, 0.5)
    return ETA * np.outer(sf, P["产能"].values)


def unit_cost(year=2027, price_scale=1.0, sub_rate=None, sub_cap=None):
    """单台口径的成本分项（万元），返回 DataFrame：
    购置价、补贴、净购置、首年运维、寿命期运维现值、残值现值、全周期成本（不含站点配套）。"""
    rate = SUB_R[year] if sub_rate is None else sub_rate
    cap = SUB_CAP if sub_cap is None else sub_cap
    price = P["单价"] * PRICE_F[year] * price_scale
    sub = np.minimum(rate * price, cap)
    om_pv = pd.Series(0.0, index=P.index)
    om1 = pd.Series(0.0, index=P.index)
    for k in range(1, LIFE + 1):
        cut = np.where(k <= P["质保"], 1 - WARR_CUT, 1.0)
        om_k = P["年运维"] * OM_GROW ** (k - 1) * cut
        if k == 1:
            om1 = om_k.copy()
        om_pv += om_k / (1 + DISC) ** k
    resid_pv = RESID * price / (1 + DISC) ** LIFE
    out = pd.DataFrame({"购置价": price, "补贴": sub, "净购置": price - sub, "首年运维": om1,
                        "运维现值": om_pv, "残值现值": resid_pv})
    out["全周期"] = out["净购置"] + out["运维现值"] - out["残值现值"]
    return out


def energy_pv(sf):
    """单台寿命期能耗现值（万元），sf 为班次折算系数。"""
    yearly = KWH * sf * 365 * E_PRICE / 1e4
    return sum(yearly / (1 + DISC) ** k for k in range(1, LIFE + 1))


def need_swap():
    """续航短于服务时段一半的（站点, 产品）需独占一桩用于快充/换电。返回 36x48 布尔矩阵。"""
    return P["续航"].values[None, :] < (S["时长"].values[:, None] / 2)


def site_xy():
    """站点的平面坐标（km）：以全部站点的平均经纬度为原点，按当地纬度把经纬度差换算成东西向、南北向距离。"""
    lon0, lat0 = S["经度"].mean(), S["纬度"].mean()
    phi = np.radians(lat0)
    kx = 111.320 * np.cos(phi)                                 # 每度经度的千米数
    ky = 110.574 + 1.117 * np.sin(phi) ** 2                    # 每度纬度的千米数
    return (S["经度"].values - lon0) * kx, (S["纬度"].values - lat0) * ky, (lon0, lat0, kx, ky)


def site_dist(rect=False):
    """站点两两之间的距离矩阵（km）。rect=False 为直线距离；rect=True 为直角距离（东西向与南北向距离之和），
    用作站点之间路程的估计。"""
    x, y, _ = site_xy()
    dx, dy = np.abs(x[:, None] - x[None, :]), np.abs(y[:, None] - y[None, :])
    return dx + dy if rect else np.hypot(dx, dy)
