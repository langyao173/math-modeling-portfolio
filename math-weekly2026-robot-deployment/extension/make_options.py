"""Build the decision table from the corrected competition workbook (optional)."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import opt_core as model


def build():
    inst = model.build_instance()
    vendors = model.P["厂商"].to_numpy()
    floors = model.reach_bound(inst)[1]
    rows, interactions, service, products = [], [], [], []
    # A configuration dominated in normal operation may have a better fallback.
    for i, options in enumerate(model.station_configs(inst, keep_all=True)):
        g = model.SCENE_ID[i]
        target = floors[g] * inst["D"][model.SCENE_ID == g].sum()
        factor = model.ANNUITY * inst["L"][i] / inst["D"][i]
        for k, option in enumerate(options):
            row = dict(site=i, option=k, scene=g, units=option["n"],
                       share_of_target=option["cover"] / target,
                       purchase=option["net"] / (model.mb.BUY_SHARE * model.mb.BUDGET),
                       maintenance=option["om1"] / model.mb.OM1_CAP,
                       first_year=(option["net"] + option["om1"] + option["fix"]) / model.mb.BUDGET,
                       normal=factor * option["qcover"] - option["cost"])
            capacity = dict.fromkeys(sorted(set(vendors)), 0.)
            for j, n in option["x"].items():
                capacity[vendors[j]] += inst["kap"][i, j] * n / target
                products.append(dict(site=i, option=k, product=j, supplier=vendors[j], units=n))
            service.append(dict(site=i, option=k, ceiling=inst["D"][i] / target, **capacity))
            for v in sorted(set(vendors)):
                left = {j: n for j, n in option["x"].items() if vendors[j] != v}
                _, effective, _ = model.serve(inst, i, left)
                row[v] = factor * effective - option["cost"]
            # Both outages can remove the same spare capacity. Record only
            # nonadditive terms for supplier pairs present at the same site.
            for a, b in combinations(sorted({vendors[j] for j in option["x"]}), 2):
                left = {j: n for j, n in option["x"].items() if vendors[j] not in (a, b)}
                _, effective, _ = model.serve(inst, i, left)
                delta = factor * effective - option["cost"] - row[a] - row[b] + row["normal"]
                if abs(delta) > 1e-9:
                    interactions.append(dict(site=i, option=k, pair=a + "+" + b, delta=delta))
            rows.append(row)
    df = pd.DataFrame(rows)
    assert len(df) == 2488 and df.site.nunique() == 36
    df.to_csv(ROOT / "extension/options.csv", index=False, float_format="%.14g", lineterminator="\n")
    pd.DataFrame(products).to_csv(ROOT / "extension/products.csv", index=False, lineterminator="\n")
    pd.DataFrame(interactions).to_csv(ROOT / "extension/interactions.csv", index=False,
                                      float_format="%.14g", lineterminator="\n")
    pd.DataFrame(service).to_csv(ROOT / "extension/service_terms.csv", index=False,
                                 float_format="%.14g", lineterminator="\n")


if __name__ == "__main__":
    build()
