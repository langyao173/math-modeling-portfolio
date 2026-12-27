"""表格基础模型在缺失输入下的对照实验（GPU 版）。只依赖 numpy、torch、tabpfn、tabicl 与同目录下的 fm_bundle.npz。

口径：3 次重复 × 5 个外层折；训练上下文是完整的 200 款酒；每档缺失率 3 次抽样，掩码与主评估逐行相同。
  c00       完整输入
  natR_dD   缺失项以空值直接交给模型（模型自带的缺失处理）
  cmpR_dD   缺失项先经本文的 Copula 条件均值补全
  augR_dD   模型自带的缺失处理，训练上下文加入一份按同样缺失率随机遮挡的训练库副本
模型：TabPFN v2 回归、TabICLv2 回归与 22 类风格分类；集成成员数取 8，其余为默认，不调参。
用法：先运行 python code/q2_pretrained_check.py bundle 得到 q2/pretrained/fm_bundle.npz，把它与本文件放到带 GPU 的机器的同一目录下，
      pip install tabpfn==10.3.0 tabicl==2.2.1 后运行（权重首次运行时自动下载并核对校验和）：
      python q2_fm_run.py                    全量；按折断点续跑
      FM_SMOKE=1 python q2_fm_run.py         冒烟测试（1 个重复的 1 折、2 项属性、1 个集成成员）
      FM_MODELS=tabpfn python q2_fm_run.py   只跑指定模型（逗号分隔，便于多个进程并行）；FM_REPS=2,1 只跑指定重复；全部跑完后任一次调用会合并结果
      得到的 fm_results.npz 放回 q2/pretrained/，再运行 python run_all.py q2post assets figs。
"""
import hashlib, os, sys, time, urllib.request, warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
SMOKE = os.environ.get("FM_SMOKE") == "1"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_smoke" if SMOKE else "out")
WDIR = os.environ.get("FM_WEIGHTS", os.path.join(HERE, "weights"))
os.makedirs(OUT, exist_ok=True), os.makedirs(WDIR, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NEST = 1 if SMOKE else 8
RATES, D = (30, 50, 70), 3
ALL = ("tabicl_cls", "tabicl", "tabpfn")
MODELS = tuple(m for m in os.environ.get("FM_MODELS", ",".join(ALL)).split(",") if m)
assert set(MODELS) <= set(ALL), MODELS
WEIGHTS = {
    "tabpfn-v2-regressor.ckpt": ("https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/main/tabpfn-v2-regressor.ckpt", "2ab5a07d5c41dfe6"),
    "tabicl-regressor-v2-20260212.ckpt": ("https://huggingface.co/jingang/TabICL/resolve/main/tabicl-regressor-v2-20260212.ckpt", "0db9cb538f114e79"),
    "tabicl-classifier-v2-20260212.ckpt": ("https://huggingface.co/jingang/TabICL/resolve/main/tabicl-classifier-v2-20260212.ckpt", "bdc7dbd5e4ff21f8"),
}


def weight(name):
    path = os.path.join(WDIR, name)
    url, sha = WEIGHTS[name]
    if not os.path.exists(path):
        print("下载权重", name, flush=True)
        urllib.request.urlretrieve(url, path)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert h.startswith(sha), f"{name} 校验和不符：{h[:16]}"
    return path


def make(model):
    if model == "tabpfn":
        from tabpfn import TabPFNRegressor

        return TabPFNRegressor(model_path=weight("tabpfn-v2-regressor.ckpt"), device=DEV, n_estimators=NEST, random_state=0, ignore_pretraining_limits=True)
    if model == "tabicl":
        from tabicl import TabICLRegressor

        return TabICLRegressor(model_path=weight("tabicl-regressor-v2-20260212.ckpt"), allow_auto_download=False, device=DEV, n_estimators=NEST, random_state=0)
    from tabicl import TabICLClassifier

    return TabICLClassifier(model_path=weight("tabicl-classifier-v2-20260212.ckpt"), allow_auto_download=False, device=DEV, n_estimators=NEST, random_state=0)


def main():
    B = np.load(os.path.join(HERE, "fm_bundle.npz"))
    Y, code, t40, QK = B["Y"].astype(np.float64), B["code"].astype(int), B["t40"].astype(int), [str(k) for k in B["QKEYS"]]
    n, nq, ncls = len(Y), len(QK), int(code.max()) + 1
    AK = [f"aug{r}_d{d}" for r in RATES for d in range(D)]
    reps = (0,) if SMOKE else (0, 1, 2)
    run_reps = tuple(int(x) for x in os.environ["FM_REPS"].split(",")) if os.environ.get("FM_REPS") else reps
    assert set(run_reps) <= set(reps), run_reps
    folds = (0,) if SMOKE else range(5)
    targets = t40[:2] if SMOKE else t40
    print(f"设备 {DEV}（{torch.cuda.get_device_name(0) if DEV == 'cuda' else 'CPU'}），集成成员 {NEST}，torch {torch.__version__}", flush=True)
    t_all = time.time()
    for model in MODELS:
        est = make(model)
        cls = model == "tabicl_cls"
        for rep in run_reps:
            path = os.path.join(OUT, f"{model}_r{rep}.npz")
            shape = (n, ncls) if cls else (n, len(t40))
            S = {k: np.full(shape, np.nan, np.float32) for k in QK + AK}
            done = set()
            if os.path.exists(path):
                Z = np.load(path)
                S = {k: Z[k] for k in QK + AK}
                done = set(int(x) for x in Z["done_folds"])
            t0 = time.time()
            for f in folds:
                if f in done:
                    continue
                k = f"r{rep}f{f}_"
                tr, te, Ztr, Q = B[k + "tr"].astype(int), B[k + "te"].astype(int), B[k + "Ztr"].astype(np.float64), B[k + "Q"].astype(np.float64)
                stack = Q.reshape(nq * len(te), -1)
                ctxs = {}
                for r in RATES:
                    Zm = Ztr.copy()
                    Zm[B[k + f"M{r}"]] = np.nan
                    ctxs[r] = np.vstack([Ztr, Zm])
                augq = {r: np.vstack([Q[QK.index(f"nat{r}_d{d}")] for d in range(D)]) for r in RATES}
                if cls:
                    y = code[tr]
                    m = est.fit(Ztr, y)
                    p = m.predict_proba(stack)
                    for i, key in enumerate(QK):
                        S[key][te] = 0
                        S[key][np.ix_(te, m.classes_)] = p[i * len(te) : (i + 1) * len(te)]
                    for r in RATES:
                        m = est.fit(ctxs[r], np.concatenate([y, y]))
                        p = m.predict_proba(augq[r])
                        for d in range(D):
                            S[f"aug{r}_d{d}"][te] = 0
                            S[f"aug{r}_d{d}"][np.ix_(te, m.classes_)] = p[d * len(te) : (d + 1) * len(te)]
                else:
                    for q, j in enumerate(t40):
                        if j not in targets:
                            continue
                        y = Y[tr, j]
                        p = est.fit(Ztr, y).predict(stack)
                        for i, key in enumerate(QK):
                            S[key][te, q] = p[i * len(te) : (i + 1) * len(te)]
                        for r in RATES:
                            p = est.fit(ctxs[r], np.concatenate([y, y])).predict(augq[r])
                            for d in range(D):
                                S[f"aug{r}_d{d}"][te, q] = p[d * len(te) : (d + 1) * len(te)]
                done.add(int(f))
                np.savez_compressed(path, done_folds=np.array(sorted(done)), **S)
                print(f"[{model}] 重复 {rep} 折 {f} 完成；本重复已用 {time.time() - t0:.0f} s，总计 {time.time() - t_all:.0f} s", flush=True)
    # 合并为一个结果文件（各模型的各次重复都跑完才合并）
    R = {}
    for model in ALL:
        for rep in reps:
            path = os.path.join(OUT, f"{model}_r{rep}.npz")
            if not os.path.exists(path) or len(np.load(path)["done_folds"]) != len(list(folds)):
                print(f"{model} 的重复 {rep} 尚未跑完，暂不合并", flush=True)
                return
            Z = np.load(path)
            for key in QK + AK:
                R[f"{model}|r{rep}|{key}"] = Z[key]
    R["meta"] = np.array([f"device={DEV}", f"gpu={torch.cuda.get_device_name(0) if DEV == 'cuda' else 'none'}", f"n_estimators={NEST}", f"torch={torch.__version__}"])
    out = os.path.join(HERE, "fm_results_smoke.npz" if SMOKE else "fm_results.npz")
    np.savez_compressed(out, **R)
    print(f"全部完成，用时 {time.time() - t_all:.0f} s；结果 {out}（{os.path.getsize(out) / 1e6:.1f} MB）", flush=True)


if __name__ == "__main__":
    main()
