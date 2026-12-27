"""问题二·缺陷预警的决策曲线（净收益）：把留出的缺陷概率当作“是否送检/复评”的依据，比较“按模型送检”“全部送检”“都不送检”。

净收益 NB(t) = TP/n − FP/n · t/(1 − t)：阈值 t 表示决策者愿意为查出一个真缺陷多送检 (1 − t)/t 个正常批次（Vickers 与 Elkin 的决策曲线）。
概率来自主实验的留出预测（Venn–Abers 校准后的“任一缺陷”概率，3 次重复 × 5 折拼成全体 250 款酒；缺失 70% 时再对 3 次缺失抽样平均）。
输出：q2/decision_curve.csv（阈值、场景、模型净收益、全部送检的净收益）与 q2/decision_curve.json（模型优于两种默认策略的阈值区间）。"""

import os, sys, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q2_eval as qe


def net_benefit(y, p, t):
    n = len(y)
    f = p >= t
    tp, fp = (f & (y == 1)).sum(), (f & (y == 0)).sum()
    return tp / n - fp / n * t / (1 - t)


def run(tag="main", reps=(0, 1, 2), out="q2", grid=np.round(np.arange(0.05, 0.605, 0.01), 2)):
    P = qe.prepare()
    y = P["E"][:, 0].astype(int)
    prev = float(y.mean())
    rows = []
    for rep in reps:
        parts = [dict(np.load(f"{out}/pred/{tag}_r{rep}f{f}.npz")) for f in range(5)]
        for nm in ("mcar00", "mcar70_d0", "mcar70_d1", "mcar70_d2"):
            _, G = qe.metrics_one(P, parts, nm)
            p = G["pfault"][:, 0]
            for t in grid:
                rows.append(dict(rep=rep, scenario=nm.split("_d")[0], threshold=float(t), nb_model=float(net_benefit(y, p, t))))
    D = pd.DataFrame(rows).groupby(["scenario", "threshold"], as_index=False).nb_model.mean()
    D["nb_all"] = prev - (1 - prev) * D.threshold / (1 - D.threshold)
    D["nb_none"] = 0.0
    D.round(6).to_csv(f"{out}/decision_curve.csv", index=False)
    info = dict(prevalence=prev, n=len(y))
    for sc, g in D.groupby("scenario"):
        gain = (g.nb_model - np.maximum(g.nb_all, 0)).values
        ts = g.threshold[gain > 1e-9].values
        ts5 = g.threshold[gain >= 0.005].values  # 净收益至少高出 0.005（每 200 批多查出 1 批）的阈值区间，排除两曲线贴合处的抖动
        info[sc] = dict(
            t_lo=float(ts.min()) if len(ts) else None,
            t_hi=float(ts.max()) if len(ts) else None,
            contiguous=bool(len(ts) and np.allclose(np.diff(ts), 0.01)),
            t_lo_005=float(ts5.min()) if len(ts5) else None,
            t_hi_005=float(ts5.max()) if len(ts5) else None,
            contiguous_005=bool(len(ts5) and np.allclose(np.diff(ts5), 0.01)),
            nb_at_prev=float(np.interp(prev, g.threshold, g.nb_model)),
            nb_max_gain=float((g.nb_model - np.maximum(g.nb_all, 0)).max()),
            t_max_gain=float(g.threshold.values[np.argmax((g.nb_model - np.maximum(g.nb_all, 0)).values)]),
        )
    json.dump(info, open(f"{out}/decision_curve.json", "w"), indent=1)
    return D, info


if __name__ == "__main__":
    D, info = run()
    print(json.dumps(info, indent=1))
