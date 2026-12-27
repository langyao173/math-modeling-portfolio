"""问题二的外部参照：表格基础模型 TabPFN（v2）与 TabICLv2 在同一批外层折、同一批缺失掩码上的表现（公开权重，不调参）。

    python code/q2_pretrained_check.py bundle   # ① 打包：各折的训练上下文与各档查询 → q2/pretrained/fm_bundle.npz（不需要 torch）
    python q2_fm_run.py                         # ② 在带 GPU 的机器上跑两种基础模型 → fm_results.npz（用法见 code/q2_fm_run.py）
    python code/q2_pretrained_check.py          # ③ 汇总：读 q2/pretrained/fm_results.npz（不需要 torch）

口径与主评估一致：3 次重复 × 5 个外层折，每折 200 款酒作训练上下文、50 款作查询；输入是训练折内重估相关结构后的
补全正态分数（231 维），与本文三路学习器所用的输入相同；每档缺失率 3 次抽样，缺失掩码与主评估逐行相同。
  c00  完整输入
  nat  缺失项以空值直接交给模型（模型自带的缺失处理）
  cmp  缺失项先经本文的 Copula 条件均值补全
  aug  仍用模型自带的缺失处理，但训练上下文里加入一份按同样缺失率随机遮挡的训练库副本（与本文的缺失增强对等）
指标：40 项感官属性的平均 R² 与 22 类风格的准确率，都在一次重复的各折拼成全体 250 款酒后计算，再对重复与抽样取平均；
退化率相对各自的完整输入。并入融合时，凸权重一律在“其余四折”的完整输入留出预测上确定，再用于当前折；
三路的对照用同一做法，两者之差即并入带来的增益。权重文件不随支撑材料分发，下载方式见 README。"""
import os, sys, json, warnings
import numpy as np, pandas as pd
import fs_common as fc
import q2_eval as qe, q2_core as qc

OUT = "q2/pretrained"
RES = os.environ.get("FM_RESULTS", f"{OUT}/fm_results.npz")
REPS, RATES = (0, 1, 2), (30, 50, 70)
COMPS = ("c_et", "c_krr", "c_card")


def bundle(path=f"{OUT}/fm_bundle.npz"):
    """各折的训练上下文与查询：折、相关结构的收缩强度与缺失掩码都取自主评估，逐行缺失数逐一核对。"""
    P = qe.prepare()
    X, Y, n, D = P["X"], P["Y"], len(P["Y"]), qe.MAIN["draws"]
    QK = ["c00"] + [f"{a}{r}_d{d}" for a in ("nat", "cmp") for r in RATES for d in range(D)]
    B = dict(Y=Y.astype(np.float32), code=P["code"].astype(np.int16), t40=np.array(P["t40"], np.int16), QKEYS=np.array(QK))
    for rep in REPS:
        for f in range(5):
            z = np.load(f"q2/pred/main_r{rep}f{f}.npz")
            te = z["te"]
            tr = np.setdiff1d(np.arange(n), te)
            cp = qc.Completer(qc.latent_corr(X[tr], gamma=float(z["gamma"]))).fit(X[tr])
            Ztr = cp.complete(cp.scores(X[tr]))
            rng = np.random.default_rng(20261204 + 100 * rep + f)  # 与 q2_eval.run 相同的掩码序列
            Q = {"c00": cp.complete(cp.scores(X[te]))}
            for r in RATES:
                for d in range(D):
                    Xm = X[te].copy()
                    Xm[rng.random(Xm.shape) < r / 100] = np.nan
                    assert (np.isnan(Xm).sum(1) == z[f"mcar{r}_d{d}|nmiss"]).all()  # 与主评估存下的逐行缺失数一致
                    Zs = cp.scores(Xm)
                    Q[f"nat{r}_d{d}"], Q[f"cmp{r}_d{d}"] = Zs, cp.complete(Zs)
            k = f"r{rep}f{f}_"
            B[k + "tr"], B[k + "te"], B[k + "Ztr"] = tr.astype(np.int16), te.astype(np.int16), Ztr.astype(np.float32)
            B[k + "Q"] = np.stack([Q[q] for q in QK]).astype(np.float32)
            for r in RATES:  # “含缺失副本”的上下文所用的遮挡掩码
                B[k + f"M{r}"] = np.random.default_rng(7 + 1000 * rep + 10 * f + r).random(Ztr.shape) < r / 100
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(path, **B)
    print(f"{path}：{len(B)} 个数组，{os.path.getsize(path) / 1e6:.1f} MB")


def _load(P):
    assert os.path.exists(RES), f"找不到 {RES}（生成方式见 README 的“表格基础模型的对照”）"
    Z = np.load(RES)
    meta = dict(str(s).split("=", 1) for s in Z["meta"])
    t40 = np.array(P["t40"])

    def reg(model, rep, key):  # (n, 40) 的留出预测放回 (n, 50) 的列位置
        a = np.full(P["Y"].shape, np.nan)
        a[:, t40] = Z[f"{model}|r{rep}|{key}"]
        assert not np.isnan(a[:, t40]).any(), (model, rep, key)
        return a

    return reg, (lambda rep, key: Z[f"tabicl_cls|r{rep}|{key}"]), meta


def _main(P, rep):
    """主评估在一次重复上的留出预测：各情形的融合、三路分量与风格概率，以及每款酒所在的外层折。"""
    Y, n = P["Y"], len(P["Y"])
    SC = ["mcar00"] + [f"mcar{r}_d{d}" for r in RATES for d in range(qe.MAIN["draws"])]
    G = {s: {k: np.zeros_like(Y) for k in ("pred",) + COMPS} for s in SC}
    ST = {s: np.zeros((n, len(P["styles"]))) for s in SC}
    fold = np.zeros(n, int)
    for f in range(5):
        z = np.load(f"q2/pred/main_r{rep}f{f}.npz")
        fold[z["te"]] = f
        for s in SC:
            ST[s][z["te"]] = z[f"{s}|pstyle"]
            for k in G[s]:
                G[s][k][z["te"]] = z[f"{s}|{k}"]
    return G, ST, fold


def _weights(comps, Y, fold, t40):
    """每一折的凸权重：在其余四折的留出预测上确定。"""
    return [qc.convex_weights([c[fold != f][:, t40] for c in comps], Y[fold != f][:, t40]) for f in range(5)]


def _apply(W, comps, fold):
    out = np.zeros_like(comps[0])
    for f in range(5):
        i = fold == f
        out[i] = sum(w * c[i] for w, c in zip(W[f], comps))
    return out


def summary(B=2000, seed=0):
    """完整输入：基础模型单独使用的精度，以及各自作为第四路并入融合后的增益（对酒重抽样的 95% 区间）。"""
    P = qe.prepare()
    Y, t40 = P["Y"], np.array(P["t40"])
    n = len(Y)
    reg, _, meta = _load(P)
    r2v = lambda pr, s=slice(None): (1 - ((Y[s] - pr[s]) ** 2).sum(0) / ((Y[s] - Y[s].mean(0)) ** 2).sum(0))[t40]
    FM = {"tab": "tabpfn", "icl": "tabicl"}
    rows, keep = [], []
    for rep in REPS:
        G, _, fold = _main(P, rep)
        G = G["mcar00"]
        base = [G[k] for k in COMPS]
        three = _apply(_weights(base, Y, fold, t40), base, fold)
        row = dict(rep=rep, fuse=r2v(G["pred"]).mean(), et=r2v(G["c_et"]).mean(), krr=r2v(G["c_krr"]).mean(), card=r2v(G["c_card"]).mean(), three=r2v(three).mean())
        kp = dict(three=three, fuse=G["pred"])
        for tag, model in FM.items():
            T = reg(model, rep, "c00")
            W4 = _weights(base + [T], Y, fold, t40)
            four = _apply(W4, base + [T], fold)
            d = r2v(four) - r2v(three)
            row.update({tag: r2v(T).mean(), f"four_{tag}": r2v(four).mean(), f"gain_{tag}": d.mean(), f"n_up_{tag}": int((d > 0).sum()), f"w_{tag}": np.mean(W4, 0)[3]})
            kp[tag], kp[f"four_{tag}"] = T, four
        rows.append(row)
        keep.append(kp)
    R = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    bs = {f"{k}_{tag}": [] for tag in FM for k in ("gain", "alone")}
    for _ in range(B):  # 对酒重抽样；同一次抽样用于三个重复
        s = rng.integers(0, n, n)
        for tag in FM:
            bs[f"gain_{tag}"].append(np.mean([r2v(k[f"four_{tag}"], s).mean() - r2v(k["three"], s).mean() for k in keep]))
            bs[f"alone_{tag}"].append(np.mean([r2v(k[tag], s).mean() - r2v(k["fuse"], s).mean() for k in keep]))
    J = dict(n_rep=len(REPS), n_estimators=int(meta["n_estimators"]), **{k: float(R[k].mean()) for k in R.columns if k != "rep" and not k.startswith("n_up")})
    for tag in FM:
        J[f"n_up_{tag}_min"], J[f"n_up_{tag}_max"] = int(R[f"n_up_{tag}"].min()), int(R[f"n_up_{tag}"].max())
        J[f"gain_{tag}_lo"], J[f"gain_{tag}_hi"] = float(np.percentile(bs[f"gain_{tag}"], 2.5)), float(np.percentile(bs[f"gain_{tag}"], 97.5))
        J[f"{tag}_minus_fuse"] = float(R[tag].mean() - R.fuse.mean())
        J[f"{tag}_minus_fuse_lo"], J[f"{tag}_minus_fuse_hi"] = float(np.percentile(bs[f"alone_{tag}"], 2.5)), float(np.percentile(bs[f"alone_{tag}"], 97.5))
    R.round(4).to_csv("q2/pretrained_check.csv", index=False)
    json.dump(J, open("q2/pretrained_check.json", "w"), indent=1)
    print(R.round(4).to_string(index=False))
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in J.items()})


def summary_missing():
    """缺失输入：基础模型（自带缺失处理 / 含缺失副本 / 接本文补全）与本文三路融合，3 次重复 × 每档 3 次抽样，掩码逐行相同。"""
    P = qe.prepare()
    Y, t40, code = P["Y"], np.array(P["t40"]), P["code"]
    D = qe.MAIN["draws"]
    reg, cls, meta = _load(P)
    r2 = lambda pr: float((1 - ((Y - pr) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0))[t40].mean())
    acc = lambda p: float((p.argmax(1) == code).mean())
    rec = []
    for rep in REPS:
        G, ST, fold = _main(P, rep)
        add = lambda task, model, mode, rate, d, v: rec.append(dict(task=task, model=model, mode=mode, rep=rep, rate=rate, draw=d, value=v))
        # 第四路：基础模型（输入经本文补全）并入三路，权重在其余四折的完整输入留出预测上确定
        base0 = [G["mcar00"][k] for k in COMPS]
        W = {m: _weights(base0 + [reg(m, rep, "c00")], Y, fold, t40) for m in ("tabpfn", "tabicl")}
        for r, d in [(0, 0)] + [(r, d) for r in RATES for d in range(D)]:
            s, q = ("mcar00", "c00") if r == 0 else (f"mcar{r}_d{d}", f"{{}}{r}_d{d}")
            add("r2", "ours", "fusion", r, d, r2(G[s]["pred"]))
            add("acc", "ours", "fusion", r, d, acc(ST[s]))
            for mode in ("nat", "cmp", "aug"):
                for m in ("tabpfn", "tabicl"):
                    add("r2", m, mode, r, d, r2(reg(m, rep, q.format(mode))))
                add("acc", "tabicl", mode, r, d, acc(cls(rep, q.format(mode))))
            for m in ("tabpfn", "tabicl"):
                add("r2", f"ours+{m}", "fusion", r, d, r2(_apply(W[m], [G[s][k] for k in COMPS] + [reg(m, rep, q.format("cmp"))], fold)))
    L = pd.DataFrame(rec)
    L.round(5).to_csv("q2/pretrained_missing_by_rep.csv", index=False)
    rows = []
    for (task, model, mode), g in L.groupby(["task", "model", "mode"], sort=False):
        m = g.groupby("rate").value.mean()  # 对重复与抽样取平均
        byrep = g.groupby(["rep", "rate"]).value.mean().unstack()
        row = dict(task=task, model=model, mode=mode, **{f"m{r}": m[r] for r in (0,) + RATES})
        for r in RATES:
            row[f"d{r}"] = 100 * (m[0] - m[r]) / m[0]
            dr = 100 * (byrep[0] - byrep[r]) / byrep[0]  # 逐重复的退化率：给出三次重复之间的范围
            row[f"d{r}_lo"], row[f"d{r}_hi"] = dr.min(), dr.max()
        rows.append(row)
    R = pd.DataFrame(rows)
    S = pd.read_csv("q2/main_summary.csv").set_index("group")  # 本文一行应与主评估的汇总逐项相同
    for task, col in (("r2", "r2_t40"), ("acc", "acc")):
        o = R[(R.task == task) & (R.model == "ours")].iloc[0]
        assert abs(o.m0 - S.loc["mcar00", col]) < 1e-9 and all(abs(o[f"m{r}"] - S.loc[f"mcar{r}", col]) < 1e-9 for r in RATES), task
    R.round(4).to_csv("q2/pretrained_missing.csv", index=False)
    json.dump(dict(n_rep=len(REPS), n_draw=D, n_estimators=int(meta["n_estimators"]), device=meta.get("gpu", meta["device"]), torch=meta["torch"]), open("q2/pretrained_missing.json", "w"), indent=1)
    print(R.round(3).to_string(index=False))
    return R


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    os.chdir(fc.ROOT)
    if sys.argv[1:] == ["bundle"]:
        bundle()
    else:
        summary()
        summary_missing()
