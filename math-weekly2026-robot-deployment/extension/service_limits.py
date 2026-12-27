"""Can any local procurement policy retain every normal service floor?"""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import opt_core as model


def bounds():
    inst = model.build_instance()
    makers = model.P["厂商"].to_numpy()
    floors = model.reach_bound(inst)[1]
    rows = []
    # A planner who knows the failure in advance, has no budget constraint,
    # and fills every slot with the highest-capacity surviving admissible unit.
    for d in (0, 1, 2):
        for failed in combinations(sorted(set(makers)), d):
            valid = inst["admit"] & ~np.isin(makers, failed)[None, :]
            capacity = np.where(valid, inst["kap"], 0).max(axis=1) * inst["U"]
            served = np.minimum(capacity, inst["D"])
            for g, target in enumerate(floors):
                ids = model.SCENE_ID == g
                ceiling = served[ids].sum() / inst["D"][ids].sum()
                rows.append(dict(failed="+".join(failed) or "none", count=d, sector=g,
                                 target=target, ceiling=ceiling, impossible=ceiling + 1e-8 < target))
    df = pd.DataFrame(rows)
    assert len(df) == 79 * model.NG and not df[df["count"] == 0].impossible.any()
    summary = df.groupby(["count", "failed"]).impossible.sum().reset_index()
    print(summary.groupby("count").impossible.agg(["size", "max", "sum"]))
    print(summary.query("impossible > 0").groupby("count").size())
    print(df[df.impossible].groupby(["count", "sector"]).ceiling.agg(["min", "size"]))
    df.to_csv(ROOT / "results/extension/service_limits.csv", index=False,
              float_format="%.10g", lineterminator="\n")


if __name__ == "__main__":
    bounds()
