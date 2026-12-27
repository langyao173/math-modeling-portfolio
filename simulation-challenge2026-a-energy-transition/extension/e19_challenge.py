"""Test the chosen allocations away from the design grid and through 2070.

The Sobol points are an independent numerical challenge to two selected
policies. They do not represent a distribution of future economies.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import qmc

from e15_repair import REPAIR
from e17_annual import annual, original, METRICS, priority
from e18_timing import OUT, YEARS, settings, batch, AXES, FIELDS, TOL, rules, violations

# Fixed after exploratory search and before the new scenario draw.
SEED = 1209147
DEPTH = 14
FREE = np.array([.95, 2.5, 1.1, 2.5, .25, 1.625, 1., 1., 1., .25, .25, 1.25])


def policies():
    ids = json.loads((OUT/"e18_policies.json").read_text(encoding="utf8"))
    j = ids["staged"]["id"]
    selected = rules([j], "staged")[0]
    reverse = np.concatenate([selected[16:36], selected[:16], selected[:10]])
    return dict(constant=rules([ids["constant"]["id"]], "constant")[0], staged=selected,
                separate_constant=np.repeat(FREE[None], YEARS, axis=0), mean=rules([j], "constant")[0],
                reversed=reverse, previous=priority(REPAIR))


def draw():
    points = qmc.Sobol(3, scramble=True, seed=SEED).random_base2(DEPTH)
    return np.column_stack([np.repeat(np.arange(11), len(points)), np.tile(points, (11, 1))])


def describe(policy, end, cases, ref, y, panel):
    fail = (y[:, :3] > TOL).any(axis=1)
    margin = (violations(y, ref, cases) > 0).any(axis=1)
    for cell in [-1, *range(11)]:
        ids = np.arange(len(cases)) if cell < 0 else np.flatnonzero(cases[:, 0] == cell)
        row = dict(policy=policy, through=end+2024, cell=cell, cases=len(ids),
                   violations=fail[ids].sum(), margin_misses=margin[ids].sum(),
                   adverse_carbon=(y[ids, -1] > 0).sum(), mean_saving_mt=-y[ids, -1].mean())
        for i, field in enumerate(FIELDS):
            m = ids[y[ids, i].argmax()]
            row[field] = y[m, i]
            row[field+"_row"] = m
        panel.append(row)
    print(policy, end+2024, fail.sum(), margin.sum(), y.max(0), flush=True)


def main():
    p = settings()
    cases = draw()
    panel, path_rows, extreme = [], [], []
    options = policies()
    for end in (36, YEARS):
        reference = np.ones((YEARS, 12))
        ref = batch(p, cases, reference[None], end)
        for name, rule in options.items():
            y = batch(p, cases, rule[None], end)-ref
            describe(name, end, cases, ref, y, panel)
            check = set(map(int, y.argmax(0)))
            if end == 36:
                check |= set(map(int, violations(y, ref, cases).argmax(0)))
            for j in sorted(check):
                case = cases[j]
                paths = []
                for side, a in [("reference", reference), ("candidate", rule)]:
                    path = original(case, a, end)
                    np.testing.assert_allclose(annual(p, case, a, end), path, rtol=0, atol=1e-7)
                    paths.append(path)
                    for k, row in enumerate(path):
                        path_rows.append(dict(policy=name, side=side, through=end+2024, row=j,
                                              year=k+2025, **dict(zip(METRICS, row))))
                delta = (paths[1]-paths[0]).sum(0)
                np.testing.assert_allclose(y[j], delta[:4], rtol=0, atol=1e-7)
                extreme.append(dict(policy=name, through=end+2024, row=j, **dict(zip(AXES, case)),
                                    **dict(zip(FIELDS, delta[:4]))))
    for tag, a in [("challenge", panel), ("extremes", extreme), ("paths", path_rows)]:
        pd.DataFrame(a).to_csv(OUT/f"e19_{tag}.csv", float_format="%.15g", lineterminator="\n", index=False)


if __name__ == "__main__":
    main()
