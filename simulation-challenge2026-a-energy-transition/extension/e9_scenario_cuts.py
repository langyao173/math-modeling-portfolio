"""Robust investment over the first three exact construction regimes.

Any failed constraint, or any carbon loss above an incumbent's worst loss,
excludes an action. Keep one such witness per action and evaluate the winning
action on the whole finite grid. New midpoints are evaluated after selection.
"""
from itertools import product
import json

import numpy as np
import pandas as pd

from e6_supply_floors import SM, OUT, BASE, SETTINGS, model, frozen, throughput, simulate, candidates


FIELDS = ["power_shortage", "fuel_shortage", "spending_tn", "cumulative_net_mt"]
TOL = np.array([1e-6, 1e-6, 1e-8])
AXES = ["cell", "wind_persistence", "solar_persistence"]


def menu():
    levels = [1+i/16 for i in range(9)]
    thermal = [1, 1.25, 1.5, 1.75]
    refined = [(v, 2., 1., f, c, g) for v, f, c, g in product(levels, levels, thermal, thermal)]
    return sorted(set(candidates()).union(refined))


def evaluator(lags, *, mechanisms=None):
    data = model.load_data(SM)
    protocol = json.loads((SM/"config/v6_annual_experiments.json").read_text("utf-8"))
    params = model.calibrate(data, protocol["calibration_end"])
    bench = json.loads((SM/"data/benchmarks_2025.json").read_text("utf-8"))
    _, _, k, *_ = frozen._observations(data, 2024)
    prior, updated = [throughput(k, tag, bench) for tag in ("native", "observed 2025")]
    runs = {}

    def evaluate(action, scenario):
        cell, w, v = scenario
        key = (action, scenario)
        if key not in runs:
            increments = prior + np.array([w, v])*(updated-prior)
            result, = simulate(data, params, bench, increments, ("policy", w, v, lags.at[cell]), [action],
                               mechanisms=mechanisms)
            runs[key] = np.array([result[f] for f in FIELDS])
        return runs[key]

    def difference(a, s):
        return evaluate(a, s)-evaluate(BASE, s)

    return difference, runs


def main():
    previous = pd.read_csv(OUT/"e8_grid.csv")
    difference, runs = evaluator(previous.groupby("cell").lag.first())

    def record(a, s, y):
        return dict(zip(SETTINGS + AXES + FIELDS, (*a, *s, *y)))

    def fails(y):
        return (y[:3] > TOL).any()

    # Warm start from two observable failures of the coarse policies.
    levels = [i/16 for i in range(17)]
    scenarios = list(product(range(3), levels, levels))
    cuts = []
    for rule, field in [("shared", "cumulative_net_mt"), ("cell_specific", "fuel_shortage")]:
        rows = previous.query("rule==@rule and cell==2")
        cuts.append(tuple(rows.loc[rows[field].idxmax(), AXES]))
    cuts += list(product([1, 2, 0], [0., 1.], [0., 1.]))
    options = menu()
    active = set(options)
    witness = {}
    rounds, panels = [], []
    used = set()

    def screen(s):
        if s in used:
            return
        used.add(s)
        for a in sorted(active):
            y = difference(a, s)
            if fails(y) or (a != BASE and y[-1] >= 0):
                active.remove(a)
                witness[a] = record(a, s, y)
            elif a not in witness or y[-1] > witness[a]["cumulative_net_mt"]:
                witness[a] = record(a, s, y)
        print("constraint", s, "active", len(active), "simulations", len(runs), flush=True)

    for s in cuts:
        screen(s)
    while True:
        best = min(active, key=lambda a: (witness[a]["cumulative_net_mt"], a))
        bound = witness[best]["cumulative_net_mt"]
        y = np.vstack([difference(best, s) for s in scenarios])
        worst = np.argmax(y, axis=0)
        ceiling = y[worst[-1], -1]
        feasible = not fails(y.max(axis=0))
        rounds.append(dict(zip(SETTINGS, best), cuts=len(used), bound=bound,
                           feasible=feasible, maximum=ceiling, simulations=len(runs)))
        panels.extend(dict(round=len(rounds), **record(best, s, row)) for s, row in zip(scenarios, y))
        if feasible and ceiling <= bound:
            break
        before = len(used)
        for pos in worst:
            screen(scenarios[pos])
        assert len(used) > before
    # One witness per menu action suffices for the lower bound. The full
    # selected panel gives a matching upper bound and all supply constraints.
    assert len(witness) == len(options)
    for r in witness.values():
        delta = np.array([r[f] for f in FIELDS])
        assert fails(delta) or delta[-1] >= ceiling
    print("optimum", best, ceiling, len(options), len(runs), flush=True)
    centers = [(i+.5)/16 for i in range(16)]
    shifted = [record(best, s, difference(best, s)) for s in product(range(3), centers, centers)]
    for key, records in [("bounds", rounds), ("witnesses", [witness[a] for a in options]),
                         ("panels", panels), ("midpoints", shifted)]:
        table = pd.DataFrame(records)
        table.to_csv(OUT/f"e9_{key}.csv", index=False, float_format="%.15g", lineterminator="\n")
    print(pd.DataFrame(shifted).groupby("cell")[FIELDS].max().to_string())


if __name__ == "__main__":
    main()
