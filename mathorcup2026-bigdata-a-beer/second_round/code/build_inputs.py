"""由公开的逐人评审记录生成逐酒的评分卡（0–6）均分与评审人数，并核对官方附件的 SHA-256。
输入：data/public/Raw sensory data anonymized.csv（Schreurs 等公开于 Zenodo，doi:10.5281/zenodo.23624915，CC BY 4.0）
      data/public/raw_to_competition_mapping.csv（公开数据的酒序号 -> 题目附件的酒号；初赛阶段由数值复现附件 4 确定）
输出：data/derived/raw_panel_means.csv、data/derived/panel_counts.csv"""

import os, sys, json, hashlib
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc


def run(verbose=True):
    X = pd.read_csv(f"{fc.DATA}/1.csv")
    Y = pd.read_csv(f"{fc.DATA}/4.csv")
    sens = [c for c in Y.columns if c not in fc.META]
    R = pd.read_csv(f"{fc.PUBLIC}/Raw sensory data anonymized.csv", encoding="latin-1").rename(
        columns={"A_ester_fruity": "A_esters_fruity", "F_ester_fruity": "F_esters_fruity"}
    )  # 公开文件中两列的拼写与附件 4 不同
    mp = pd.read_csv(f"{fc.PUBLIC}/raw_to_competition_mapping.csv").set_index("raw_beer_id").beer
    R["beer"] = R.beer_name.map(mp)
    assert R.beer.notna().all() and R.beer.nunique() == len(X) and all(s in R.columns for s in sens)
    M = R.groupby("beer")[sens].mean().reindex(X.beer.values)
    M.index.name = "beer"
    os.makedirs(fc.DERIVED, exist_ok=True)
    M.to_csv(f"{fc.DERIVED}/raw_panel_means.csv")
    C = R.groupby("beer").agg(records=("taster", "size"), distinct_tasters=("taster", "nunique")).reindex(X.beer.values)
    C.index.name = "beer"
    C.to_csv(f"{fc.DERIVED}/panel_counts.csv")
    info = dict(
        records=int(len(R)),
        beers=int(R.beer.nunique()),
        records_per_beer_min=int(C.records.min()),
        records_per_beer_max=int(C.records.max()),
        records_per_beer_median=float(C.records.median()),
        sha256={
            f: hashlib.sha256(open(f"{fc.DATA}/{f}", "rb").read()).hexdigest()
            for f in ["1.csv", "2.csv", "3.xlsx", "4.csv", "5.csv", "6.csv", "7.csv", "8.xlsx"]
        },
    )
    cpath = os.path.join(fc.ROOT, "contract", "data_contract.json")
    if os.path.exists(cpath):  # 附件若与建模时不是同一份文件，在这里就报错
        ref = json.load(open(cpath, encoding="utf-8"))["sha256"]
        assert ref == info["sha256"], "官方附件的 SHA-256 与 contract/data_contract.json 记录的不一致"
    if verbose:
        print(json.dumps({k: v for k, v in info.items() if k != "sha256"}, ensure_ascii=False))
    return M, C, info


if __name__ == "__main__":
    run()
