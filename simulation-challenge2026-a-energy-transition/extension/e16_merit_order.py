"""Locate coal-gas merit-order reversals at an interior price mixture."""
from functools import lru_cache
import json

import numpy as np
import pandas as pd

from e5_robust_priorities import trajectories, SM, OUT, model, frozen, throughput
from e9_scenario_cuts import BASE
from e14_blend import ACTION
from e15_repair import REPAIR

POLICIES = {"reference": BASE, "two_prices": ACTION, "repaired": REPAIR}
THRESHOLD = (600-300)/(.82-.37)


def annual():
    data = model.load_data(SM)
    protocol = json.loads((SM/"config/v6_annual_experiments.json").read_text("utf-8"))
    params = model.calibrate(data, protocol["calibration_end"])
    bench = json.loads((SM/"data/benchmarks_2025.json").read_text("utf-8"))
    _, _, k, *_ = frozen._observations(data, 2024)
    prior, updated = [throughput(k, tag, bench) for tag in ("native", "observed 2025")]
    # The lowest emissions saving in the extension's nine-price panel.
    w, v = 14/16, 7/16
    increments = prior + np.array([w, v])*(updated-prior)

    @lru_cache(maxsize=None)
    def paths(weight):
        series = trajectories(data, params, bench, increments, ("policy", w, v, 1.5),
                              POLICIES.values(), mechanisms={"market_price_rule": weight})
        frames = {a: f.set_index("year") for a, f in series}
        total = frames[BASE].net_co2_mt.sum()
        result = {}
        for name, a in POLICIES.items():
            row = frames[a].loc[2053]
            result[name] = dict(weight=weight, policy=name, carbon=row.carbon_price_cny_t,
                                spread=.45*row.carbon_price_cny_t-300,
                                coal_twh=row.coal_generation_twh, gas_twh=row.gas_generation_twh,
                                net_2053_mt=row.net_co2_mt, cumulative_mt=frames[a].net_co2_mt.sum(),
                                saving_mt=total-frames[a].net_co2_mt.sum())
        return result

    return paths


def main():
    paths = annual()
    weights = [i/256 for i in range(65)]
    panel = [paths(w)[name] for w in weights for name in POLICIES]
    brackets = []
    for name in POLICIES:
        crossings = [(l, r) for l, r in zip(weights, weights[1:])
                     if paths(l)[name]["carbon"] < THRESHOLD < paths(r)[name]["carbon"]]
        for left, right in crossings:
            for _ in range(20):
                mid = (left+right)/2
                if paths(mid)[name]["carbon"] < THRESHOLD:
                    left = mid
                else:
                    right = mid
            for side, w in [("before", left), ("after", right)]:
                brackets.extend(dict(crossing=name, side=side, **paths(w)[k]) for k in POLICIES)
            print(name, left, right, flush=True)
    for key, frame in [("slice", panel), ("thresholds", brackets)]:
        pd.DataFrame(frame).to_csv(OUT/f"e16_{key}.csv", index=False, float_format="%.17g", lineterminator="\n")


if __name__ == "__main__":
    main()
