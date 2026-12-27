"""问题一：组内剂量—反应的“无孪生”版本。

q1_design.py 中的组内证据用的是相对孪生的保留率与相对孪生的感官差距。这里不经过孪生，直接用 8 款低/无醇啤酒
自身的化合物水平与自身的感官得分计算 Spearman 秩相关，并以全部 8! 种置换给出精确的双侧 p 值，
用来核对“决定综合评价的是发酵产物的保留而不是酒精度”这一结论不依赖孪生的构造。
输出 q1/within_lna_raw.csv。
"""

import os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc
from q1_design import perm_spearman

ATTRS = ["overall", "body", "aftertaste"]


def run(out="q1"):
    D = fc.load_q1()
    chem, sens, style = D["chem"], D["sens"], D["style"]
    X = np.load(f"{out}/twins.npz")["Xc"]  # 统一 log10 尺度、未检测项已补全的化合物矩阵
    Y = D["Y"][sens].values.astype(float)
    il = np.where(style == "Low/No alcohol")[0]
    drivers = {
        "glycerol_level": X[il, chem.index("glycerol")],  # log10 浓度
        "abv": np.asarray(D["abv"], float)[il],
    }
    rows = []
    for a in ATTRS:
        y = Y[il, sens.index(a)]
        for k, x in drivers.items():
            rho, p = perm_spearman(x, y)
            rows.append(dict(attribute=a, driver=k, spearman=rho, p_exact=p, n=len(il)))
    R = pd.DataFrame(rows)
    R.round(4).to_csv(f"{out}/within_lna_raw.csv", index=False)
    return R


if __name__ == "__main__":
    print(run().to_string())
