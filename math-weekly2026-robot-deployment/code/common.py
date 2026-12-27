# -*- coding: utf-8 -*-
"""公共模块：读取附件、统一口径、全局参数。

数据文件为组委会更正版附件。更正版把附件2的 J（危险等级）、L（服务时段）、T（可接受机型）
三列表头改正，K、M—S 八个数值列的表头仍与数据不符（核对过程见 s0_audit.py）。本模块按
核对后的含义依列位置命名（SITE_COLS），读入时再做一次取值域校验，全部后续程序只通过本模块取数。
"""
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "附件.xlsx")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
for _d in (RES, FIG):
    os.makedirs(_d, exist_ok=True)

SEED = 20261127

SCENES = ["工业巡检", "酒店商超服务", "养老陪护", "医疗辅助", "政务接待", "应急救援", "科普教育"]
SCENE_ABBR = {"工业巡检": "巡检", "酒店商超服务": "商超", "养老陪护": "养老", "医疗辅助": "医疗",
              "政务接待": "政务", "应急救援": "应急", "科普教育": "科普"}
TYPES = ["双足人形", "轮式双臂", "四足", "轮式单臂", "履带特种"]
HAZ = ["R1", "R2", "R3", "R4", "R5"]

# 附件2各数据列核对后的含义（按列位置，自A列起）
SITE_COLS = ["站点", "场景", "站点名称", "区域", "经度", "纬度", "面积", "任务量", "可替代人力",
             "危险等级", "人工成本", "服务时段", "台数上限",
             "最低负载", "最低自由度", "最低续航", "最高精度", "最低泛化", "适配阈值", "可接受机型"]
PROD_COLS = ["产品", "型号", "机型", "厂商", "自由度", "负载", "速度", "续航", "精度", "感知配置",
             "泛化", "防护等级", "防爆", "单价", "年运维", "质保", "TRL", "产能"]


def _hours(span):
    """服务时段文本 -> 小时数（跨夜时段自动补 24）。"""
    if "24" in span and "小时" in span:
        return 24.0
    m = re.match(r"(\d+):(\d+)-(\d+):(\d+)", span)
    a = int(m.group(1)) + int(m.group(2)) / 60
    b = int(m.group(3)) + int(m.group(4)) / 60
    return b - a if b > a else b - a + 24


def _check_sites(S, P):
    """附件2按列位置命名后的取值域校验：任何一项不成立都说明数据列的排列与本程序的口径不一致。"""
    assert set(S["危险等级"]) <= set(HAZ), "危险等级列取值应为 R1—R5"
    assert set(sum(S["可接受机型"].str.split(";").tolist(), [])) <= set(TYPES), "可接受机型列取值应为机型名称"
    assert S["人工成本"].sum() == 2498, "人工成本合计应等于说明页给出的 2498 万元/年"
    assert S["台数上限"].between(1, 10).all() and (S["台数上限"] == 3).any(), "台数上限应为小整数（默认值 3 台）"
    assert S["最低负载"].max() <= P["负载"].max() and S["最低自由度"].max() <= P["自由度"].max()
    assert S["最低续航"].max() <= P["续航"].max() and S["最高精度"].min() >= P["精度"].min()
    assert S["最低泛化"].between(0, 100).all() and S["适配阈值"].between(0, 100).all()


def load():
    """返回 (products, sites, fit, hazard, params)。fit 为 36x48 的 DataFrame，-1 表示不可行。"""
    P = pd.read_excel(DATA, sheet_name="01-附件1产品库", header=1)
    P.columns = PROD_COLS
    P["IP"] = P["防护等级"].str[2:].astype(int)
    P["Ex"] = (P["防爆"] == "是").astype(int)
    P["感知档"] = P["感知配置"].map(lambda s: 3 if "六维力控" in s else (2 if "力矩传感" in s else 1))
    P = P.set_index("产品")

    S = pd.read_excel(DATA, sheet_name="02-附件2站点需求", header=1)
    S.columns = SITE_COLS
    _check_sites(S, P)
    S["时长"] = S["服务时段"].map(_hours)
    S["危险级"] = S["危险等级"].str[1:].astype(int)
    S = S.set_index("站点")

    F = pd.read_excel(DATA, sheet_name="03-附件3适配矩阵", header=1).drop(columns=["场景类别"])
    F = F.set_index("站点编号")
    F.index.name = "站点"

    H = pd.read_excel(DATA, sheet_name="04-附件3b危险约束", header=1).set_index("危险等级")
    H["IP下限"] = H["最低防护等级"].str[2:].astype(int)
    H["需防爆"] = H["是否强制防爆认证"].str.startswith("是").astype(int)

    A = pd.read_excel(DATA, sheet_name="05-附件4政策参数", header=1)
    num = A[A["序号"].isin(["A", "B", "C"])]
    params = {r["参数名称"]: float(r["取值"]) for _, r in num.iterrows()}
    return P, S, F, H, params


def save_json(obj, name):
    with open(os.path.join(RES, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_np2py)


def _np2py(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
