"""独立复现核对：在一个新进程里把问题一全链条重跑到 repro/q1，把问题二主评估与方法对照各一个外层折重跑到 repro/q2，
再与已有结果逐文件、逐数组比较，结果写入 repro/report.json。用法： python code/reproduce_check.py"""

import os, sys, json, time, glob, warnings
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc


def cmp_csv(a, b):
    A, B = pd.read_csv(a), pd.read_csv(b)
    if A.shape != B.shape or list(A.columns) != list(B.columns):
        return dict(same_shape=False, max_abs_diff=float("inf"), n_numeric=0, text_equal=False)
    num = [c for c in A.columns if pd.api.types.is_numeric_dtype(A[c]) and pd.api.types.is_numeric_dtype(B[c])]
    txt = [c for c in A.columns if c not in num]
    d = np.abs(A[num].values.astype(float) - B[num].values.astype(float)) if num else np.zeros((0, 0))
    nanmis = int((np.isnan(A[num].values.astype(float)) != np.isnan(B[num].values.astype(float))).sum()) if num else 0
    same_txt = all(
        (A[c].astype(object).where(A[c].notna(), "").astype(str).values == B[c].astype(object).where(B[c].notna(), "").astype(str).values).all()
        for c in txt
    )  # 缺失值视为相等
    return dict(
        same_shape=True,
        max_abs_diff=float(np.nanmax(d)) if d.size and np.isfinite(d).any() else 0.0,
        n_numeric=int(d.size),
        nan_mismatch=nanmis,
        text_equal=bool(same_txt),
    )


def json_diff(x, y):
    """两个 JSON 对象中数值的最大绝对差；结构或非数值内容不同时返回 inf"""
    if isinstance(x, dict) and isinstance(y, dict) and x.keys() == y.keys():
        return max([json_diff(x[k], y[k]) for k in x] or [0.0])
    if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        return max([json_diff(u, v) for u, v in zip(x, y)] or [0.0])
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        return abs(x - y)
    return 0.0 if x == y else float("inf")


def compare(out="repro", main_q1="q1", main_q2="q2", t_q1=None, t_q2=None):
    files = sorted(os.path.basename(f) for f in glob.glob(f"{main_q1}/*.csv"))
    per = {f: cmp_csv(f"{main_q1}/{f}", f"{out}/q1/{f}") for f in files}
    js = {
        f: json_diff(json.load(open(f"{main_q1}/{f}", encoding="utf-8")), json.load(open(f"{out}/q1/{f}", encoding="utf-8")))
        for f in ("shift_info.json", "scheme_grid.json", "extrapolation_check.json", "bitter_check.json")
    }
    q1 = dict(
        n_files=len(files) + len(js),
        max_abs_diff=max(max(v["max_abs_diff"] for v in per.values()), max(js.values())),
        n_numeric_cells=int(sum(v["n_numeric"] for v in per.values())),
        all_text_equal=bool(all(v["text_equal"] and v["same_shape"] for v in per.values())),
        nan_mismatch=int(sum(v.get("nan_mismatch", 0) for v in per.values())),
        json_max_abs_diff=js,
        seconds=t_q1,
        per_file={k: v["max_abs_diff"] for k, v in per.items()},
    )
    diffs = {}
    for tag in ("main", "imp"):  # 主评估与方法对照各重跑一个外层折（第 1 次重复的第 1 折）
        A, B = np.load(f"{main_q2}/pred/{tag}_r0f0.npz"), np.load(f"{out}/q2/pred/{tag}_r0f0.npz")
        keys = sorted(A.files)
        assert keys == sorted(B.files)
        diffs.update({f"{tag}:{k}": (float(np.nanmax(np.abs(A[k].astype(float) - B[k].astype(float)))) if A[k].size else 0.0) for k in keys})
    q2 = dict(
        n_arrays=len(diffs),
        n_identical=int(sum(v == 0 for v in diffs.values())),
        max_abs_diff=max(diffs.values()),
        seconds=t_q2,
        worst={k: v for k, v in sorted(diffs.items(), key=lambda kv: -kv[1])[:5]},
    )
    rep = dict(q1=q1, q2=q2, python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__)
    json.dump(rep, open(f"{out}/report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return rep


def run(out="repro", main_q1="q1", main_q2="q2"):
    os.chdir(fc.ROOT)
    warnings.filterwarnings("ignore")
    import shutil
    import q1_shift
    import q1_decomp
    import q1_design
    import q1_dose_raw
    import q1_bitter
    import q2_eval

    shutil.rmtree(out, ignore_errors=True)  # 复现目录每次清空重建（q2_eval.run 遇到已有的预测文件会跳过）
    t0 = time.time()
    q1_shift.run(out=f"{out}/q1")
    q1_decomp.run(out=f"{out}/q1")
    q1_design.run(out=f"{out}/q1")
    q1_dose_raw.run(out=f"{out}/q1")
    q1_bitter.run(out=f"{out}/q1")
    t_q1 = time.time() - t0
    t0 = time.time()
    q2_eval.run(tag="main", reps=(0,), folds=(0,), out=f"{out}/q2", verbose=False, **q2_eval.MAIN)
    q2_eval.run(tag="imp", reps=(0,), folds=(0,), out=f"{out}/q2", verbose=False, **q2_eval.IMP)
    t_q2 = time.time() - t0
    return compare(out, main_q1, main_q2, t_q1, t_q2)


if __name__ == "__main__":
    rep = run()
    print(json.dumps({"q1": {k: v for k, v in rep["q1"].items() if k != "per_file"}, "q2": rep["q2"]}, ensure_ascii=False, indent=1))
