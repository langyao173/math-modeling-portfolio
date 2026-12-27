"""新批次质量预警：读入一张化合物表（列名同附件1，没测的项留空或整列缺省），输出风格判定、50 项感官评分及 90% 区间、缺陷风险概率与补测建议。

用法：
    python predict_batch.py 新批次.csv 输出目录            # 首次运行会在全部 250 款酒上训练并缓存模型（约一分钟）
    python predict_batch.py --demo 输出目录                # 用附件1中 6 款酒人为遮去检测项做演示（这 6 款酒不进训练库，演示为样本外预测）

模型：训练库为附件1/4 的 250 款酒；相关结构直接取附件2（部署时没有泄漏问题）；评分卡结构取附件3；
缺陷事件主口径为评审团 0–6 卡面均分任一缺陷项 ≥1.5（来自原研究公开的评审原始数据），并行口径为附件4标准化得分任一 >1。
"""

import os, sys, json, pickle
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc, q2_core as qc, q2_eval as qe

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "q2", "deploy_model.pkl")
LABELS = ["卡面均分任一≥1.5(主口径)", "标准化得分任一>1(仅附件口径)", "卡面均分任一≥1.0", "卡面均分任一≥2.0"]


def load_model(refit=False, exclude=None, P=None, augment=1, **kw):
    """模型配置与论文评估的主配置相同（树学习器做缺失增强，augment=1；收缩强度由训练库内的留出重构误差选定）。
    exclude: 不进入训练库的行号（演示时把被演示的酒留在库外，保证演示是样本外预测；此时不读写缓存，相关结构也只用库内样本重估）"""
    P = qe.prepare() if P is None else P
    if exclude is not None:
        tr = np.setdiff1d(np.arange(len(P["X"])), exclude)
        g, _ = qc.select_gamma(P["X"][tr], seed=20261204)
        m = qc.WarningModel(qc.latent_corr(P["X"][tr], gamma=g), P["sens"], fc.FAULTS, seed=20261204, augment=augment, gamma=g, **kw)
        m.fit(P["X"][tr], P["Y"][tr], P["code"][tr], P["Ef"][tr], len(P["styles"]))
        return m, P
    if os.path.exists(CACHE) and not refit:
        with open(CACHE, "rb") as f:
            m = pickle.load(f)
    else:
        g, _ = qc.select_gamma(P["X"], seed=20261204)
        Rp = fc.copula_corr(P["D"]["C2"], list(P["D"]["meta"].matrix2_name), gamma=g)  # 部署时相关结构取附件 2 原表
        m = qc.WarningModel(Rp, P["sens"], fc.FAULTS, seed=20261204, augment=augment, gamma=g, **kw).fit(
            P["X"], P["Y"], P["code"], P["Ef"], len(P["styles"])
        )
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with open(CACHE, "wb") as f:
            pickle.dump(m, f)
    return m, P


def alarm_level(p, base):
    return "红" if p >= 2 * base else "黄" if p >= base else "绿"


def predict(df, m=None, P=None):
    if m is None:
        m, P = load_model()
    chem, sens = P["chem"], P["sens"]
    X = df.reindex(columns=chem).apply(pd.to_numeric, errors="coerce").values.astype(float)
    r = m.predict(X)
    ids = df["batch"].astype(str).values if "batch" in df.columns else np.array([f"batch_{i + 1}" for i in range(len(df))])
    t40 = set(P["D"]["T40B"])
    base = float(P["E"][:, 0].mean())
    summ, long = [], []
    for i, b in enumerate(ids):
        top = np.argsort(-r["pstyle"][i])[:3]
        nxt = m.next_assays(X[i], chem)
        summ.append(
            dict(
                batch=b,
                n_measured=int(len(chem) - r["nmiss"][i]),
                missing_rate=float(r["nmiss"][i] / len(chem)),
                info_retention=float(r["info"][i]),
                style_top1=P["styles"][top[0]],
                style_top1_prob=float(r["pstyle"][i, top[0]]),
                style_top3="; ".join("%s %.2f" % (P["styles"][t], r["pstyle"][i, t]) for t in top),
                style_set_90="; ".join(P["styles"][c] for c in np.where(r["sset"][i])[0]),
                fault_prob=float(r["pfault"][i, 0]),
                fault_prob_low=float(r["p0"][i, 0]),
                fault_prob_high=float(r["p1"][i, 0]),
                fault_alarm=alarm_level(r["pfault"][i, 0], base),
                fault_prob_std_definition=float(r["pfault"][i, 1]),
                **{f"p_{f}": float(r["pk"][i, 0, q]) for q, f in enumerate(fc.FAULTS)},
                measure_next="; ".join(f"{n}" for n, _ in nxt),
            )
        )
        for j, s in enumerate(sens):
            long.append(
                dict(batch=b, attribute=s, in_40=s in t40, score=float(r["pred"][i, j]), lo90=float(r["lo"][i, j]), hi90=float(r["hi"][i, j]))
            )
    return pd.DataFrame(summ), pd.DataFrame(long), r


def completed_table(df, m, P):
    """各批次在正态分数空间中的取值：已测项为实测值的正态分数，未测项为相关结构给出的条件均值（长表：batch, field, measured, z）。"""
    chem = P["chem"]
    X = df.reindex(columns=chem).apply(pd.to_numeric, errors="coerce").values.astype(float)
    Zs = m.cp.scores(X)
    Zc = m.cp.complete(Zs)
    ids = df["batch"].astype(str).values if "batch" in df.columns else np.array([f"batch_{i + 1}" for i in range(len(df))])
    return pd.DataFrame(dict(batch=np.repeat(ids, len(chem)), field=np.tile(chem, len(ids)), measured=(~np.isnan(Zs)).ravel().astype(int), z=Zc.ravel()))


def demo(P, seed=7):
    """从附件1取 6 款酒：完整、随机缺 30%/50%/70%、只测 23 项常规指标、没测酒花香气物"""
    rng = np.random.default_rng(seed)
    chem = P["chem"]
    pick = rng.choice(len(P["X"]), 6, replace=False)
    rows = []
    for k, (i, kind) in enumerate(zip(pick, ["full", 0.3, 0.5, 0.7, "blk_routine23", "blk_no_hops"])):
        x = P["X"][i].copy()
        if isinstance(kind, float):
            x[rng.random(len(x)) < kind] = np.nan
        elif kind != "full":
            x[P["blocks"][kind]] = np.nan
        rows.append(dict(batch=f"demo{k + 1}_beer{int(P['D']['X'].beer.values[i])}_{kind}", **dict(zip(chem, x))))
    return pd.DataFrame(rows), pick


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--demo":
        P = qe.prepare()
        df, pick = demo(P)
        m, P = load_model(exclude=pick, P=P)
        out = args[1] if len(args) > 1 else "."
        os.makedirs(out, exist_ok=True)
        df.to_csv(os.path.join(out, "demo_input.csv"), index=False)
        truth = pd.DataFrame(dict(batch=df.batch.values, true_style=P["D"]["style"][pick], fault_event=P["E"][pick, 0].astype(int)))
        truth.to_csv(os.path.join(out, "demo_truth.csv"), index=False, encoding="utf-8-sig")
        completed_table(df, m, P).round(4).to_csv(os.path.join(out, "batch_completed.csv"), index=False)
    else:
        m, P = load_model()
        df = pd.read_csv(args[0])
        out = args[1] if len(args) > 1 else "."
    os.makedirs(out, exist_ok=True)
    S, L, _ = predict(df, m, P)
    S.round(4).to_csv(os.path.join(out, "batch_summary.csv"), index=False, encoding="utf-8-sig")
    L.round(4).to_csv(os.path.join(out, "batch_sensory.csv"), index=False, encoding="utf-8-sig")
    print(S.round(3).T.to_string())
