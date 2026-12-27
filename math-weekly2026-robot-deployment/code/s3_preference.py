# -*- coding: utf-8 -*-
"""问题三（续）：依据需求偏好从 Pareto 前沿上选方案。
偏好用三类权重表达：成本（f2）、效益（f1 与 f4 各占一半）、场景均衡（f3）。
给定权重后取加权切比雪夫距离最小的前沿解；在权重单纯形上逐点计算，得到偏好相图。"""
import json
import os

import numpy as np
import pandas as pd

from common import RES, SCENES, save_json

front = pd.read_csv(os.path.join(RES, "q3_pareto_front.csv"), encoding="utf-8-sig")
X = np.load(os.path.join(RES, "q3_pareto_X.npy"))
picks = json.load(open(os.path.join(RES, "q3_summary.json"), encoding="utf-8"))["代表方案前沿编号"]
i_N = picks["N 净现值最优"]
f1, f2, f3, f4 = (front[c].values for c in ["f1_有效替代人力", "f2_全周期成本", "f3_基尼系数", "f4_危险度加权覆盖"])
npv, units = front["净现值"].values, front["台数"].values

# 满意度：各目标在前沿上的最差值记 0、最好值记 1
U = np.column_stack([(f1 - f1.min()) / np.ptp(f1), (f2.max() - f2) / np.ptp(f2), (f3.max() - f3) / np.ptp(f3), (f4 - f4.min()) / np.ptp(f4)])
RHO = 1e-3                                                   # 增广项系数，保证选出的解是 Pareto 最优解


def choose(a, b, c):
    """成本、效益、均衡三类权重 (a, b, c) 下的折中解：min max_k w_k (1 - u_k) + RHO * sum_k w_k (1 - u_k)。"""
    w = np.array([b / 2, a, c, b / 2])
    d = w[None, :] * (1.0 - U)
    return int(np.argmin(d.max(1) + RHO * d.sum(1)))


def describe(k):
    return {"前沿编号": int(k), "台数": int(units[k]), "有效替代人力": f1[k], "全周期成本": f2[k], "基尼系数": f3[k], "危险度加权覆盖": f4[k],
            "任务覆盖率": front["任务覆盖率"].values[k], "净现值": npv[k], "相对方案N的净现值差": npv[k] - npv[i_N],
            "与方案N配置不同的站点数": int((X[k] != X[i_N]).any(1).sum()),
            **{f"覆盖率_{g}": front[f"覆盖率_{g}"].values[k] for g in SCENES}}


# ---------- 1. 四种典型偏好 ----------
PROFILES = {"三者并重": (1 / 3, 1 / 3, 1 / 3), "成本优先": (0.6, 0.2, 0.2), "效益优先": (0.2, 0.6, 0.2), "均衡优先": (0.2, 0.2, 0.6)}
rows = []
for nm, (a, b, c) in PROFILES.items():
    rows.append({"偏好情景": nm, "w_成本": a, "w_效益": b, "w_均衡": c, **describe(choose(a, b, c))})
pref = pd.DataFrame(rows)
pref.round(4).to_csv(os.path.join(RES, "q3_preference.csv"), index=False, encoding="utf-8-sig")

# ---------- 2. 偏好相图：权重单纯形上的网格 ----------
STEP = 0.02
grid = []
for a in np.arange(STEP, 1.0, STEP):
    for b in np.arange(STEP, 1.0 - a + 1e-9, STEP):
        c = 1.0 - a - b
        if c < STEP - 1e-9:
            continue
        k = choose(a, b, c)
        grid.append({"w_成本": a, "w_效益": b, "w_均衡": c, "前沿编号": k, "台数": int(units[k]), "全周期成本": f2[k], "净现值": npv[k],
                     "任务覆盖率": front["任务覆盖率"].values[k], "净现值损失": npv[i_N] - npv[k]})
grid = pd.DataFrame(grid)
grid.round(5).to_csv(os.path.join(RES, "q3_preference_map.csv"), index=False, encoding="utf-8-sig")

# ---------- 3. 方案 N 隐含的偏好权重：使四项加权遗憾相等的权重 ----------
r = np.maximum(1.0 - U[i_N], 1e-9)
w_imp = (1.0 / r) / (1.0 / r).sum()                          # 次序 f1, f2, f3, f4
near = grid["净现值损失"] <= 0.01 * npv[i_N]
save_json({
    "网格步长": STEP, "网格点数": int(len(grid)),
    "净现值损失不超过0.5%的权重占比": float((grid["净现值损失"] <= 0.005 * npv[i_N]).mean()),
    "净现值损失不超过1%的权重占比": float(near.mean()),
    "净现值损失不超过2%的权重占比": float((grid["净现值损失"] <= 0.02 * npv[i_N]).mean()),
    "最大净现值损失": float(grid["净现值损失"].max()), "最大净现值损失占比": float(grid["净现值损失"].max() / npv[i_N]),
    "选中方案台数分布": {int(k): float(v) for k, v in grid["台数"].value_counts(normalize=True).sort_index().items()},
    "选中36至38台的权重占比": float(grid["台数"].between(36, 38).mean()),
    "被选中的不同方案数": int(grid["前沿编号"].nunique()),
    "净现值损失不超过1%区域的权重范围": {c: [float(grid.loc[near, c].min()), float(grid.loc[near, c].max())] for c in ["w_成本", "w_效益", "w_均衡"]},
    "方案N的满意度(f1,f2,f3,f4)": U[i_N].round(4).tolist(),
    "方案N隐含权重": {"成本": float(w_imp[1]), "效益": float(w_imp[0] + w_imp[3]), "均衡": float(w_imp[2]),
                 "f1": float(w_imp[0]), "f4": float(w_imp[3])},
    "典型偏好": pref.set_index("偏好情景")[["w_成本", "w_效益", "w_均衡", "台数", "全周期成本", "净现值", "相对方案N的净现值差",
                                    "与方案N配置不同的站点数"]].round(3).to_dict(orient="index"),
}, "q3_preference.json")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(pref.round(3).T.to_string())
print(open(os.path.join(RES, "q3_preference.json"), encoding="utf-8").read())
