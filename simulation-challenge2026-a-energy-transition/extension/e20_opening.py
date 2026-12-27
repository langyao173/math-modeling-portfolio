"""Can an opening investment rule avoid borrowing service or emissions from later years?"""
from itertools import product

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.stats import qmc

from e17_annual import YEARS, settings, annual, original
from e18_timing import GRID, OUT, TOL, MARGIN, AXES, FIELDS
from e19_challenge import policies

# Two opening years. Other supply priorities, biomass and storage are unchanged.
OPEN = np.array(list(product([.8, .85, .9], [.4, .5, .6], [.25, .5, .75],
                             [1.25, 1.5, 1.75], [.5, .75, 1.], [1.75, 2., 2.25],
                             [1.25, 1.5, 1.75])))
TECH = ["coal", "gas", "nuclear", "hydro", "wind", "solar", "gas_supply"]
COLUMNS = ["prefix_"+k for k in FIELDS]+["terminal_"+k for k in FIELDS]+["power_margin", "fuel_margin"]
LIMIT = np.r_[TOL, 1e-6, TOL, np.inf, TOL[:2]]
BASE = policies()["staged"]


def make(wait, ids):
    a = np.repeat(BASE[None], len(ids), axis=0)
    a[:, :wait] = 1.
    a[:, wait:wait+2, [0, 1, 2, 3, 4, 5, 11]] = OPEN[ids, None, :]
    return a


@njit(parallel=True, cache=True)
def compare(p, cases, options, end=36):
    """Maxima through any date, final differences and delayed-service constraints."""
    assert min(len(cases), len(options)) == 1
    reference = np.ones((YEARS, 12))
    t = np.empty((max(len(cases), len(options)), 10))
    for k in prange(len(t)):
        c = cases[k % len(cases)]
        x = annual(p, c, reference, end)
        y = annual(p, c, options[k % len(options)], end)
        for i in range(4):
            maximum = -np.inf
            amount = 0.
            for h in range(end):
                amount += y[h, i]-x[h, i]
                maximum = max(maximum, amount)
            t[k, i] = maximum
            t[k, i+4] = amount
            if i < 2:
                t[k, i+8] = amount+(MARGIN*x[:, i].sum() if c[0] > 0 else 0.)
    return t


def delay(start, cell):
    return int(cell >= 6) if start == "conditional" else int(start == "wait")


def evaluate(cases, start, j, end=36):
    if start == "unchanged":
        return compare(settings(), cases, BASE[None], end)
    blocks = np.empty((len(cases), len(COLUMNS)))
    for long in (0, 1):
        idx = np.flatnonzero((cases[:, 0] >= 6) == long)
        blocks[idx] = compare(settings(), cases[idx], make(delay(start, long*6), [j]), end)
    return blocks


def search(start):
    p = settings()
    active = np.arange(len(OPEN))
    witness = np.full(len(OPEN), -1)
    summary = np.full((len(OPEN), len(COLUMNS)), -np.inf)
    seen = set()
    candidates = {}

    def add(k):
        nonlocal active
        if k in seen or len(active) == 0:
            return
        seen.add(k)
        options = make(delay(start, GRID[k, 0]), active)
        t = compare(p, GRID[k:k+1], options)
        fail = (t > LIMIT).any(axis=1)
        update = fail | (t[:, 7] > summary[active, 7])
        witness[active[update]] = k
        summary[active[update]] = t[update]
        active = active[~fail]

    for k in np.flatnonzero(((GRID[:, 1:] == 0) | (GRID[:, 1:] == 1)).all(axis=1)):
        add(k)
    print(start, "after corners", len(active), flush=True)
    while len(active):
        j = int(active[summary[active, 7].argmin()])
        if j in candidates:
            break
        t = evaluate(GRID, start, j)
        candidates[j] = t.max(axis=0)
        for col in [7, *np.flatnonzero(candidates[j] > LIMIT)]:
            add(int(t[:, col].argmax()))
        if (candidates[j] <= LIMIT).all():
            active = active[summary[active, 7] <= candidates[j][7]+1e-7]
    assert (witness >= 0).all()
    fail = (summary > LIMIT).any(axis=1)
    winner = int(active[summary[active, 7].argmin()]) if len(active) else -1
    if winner == -1:
        assert fail.all()
    else:
        value = candidates[winner]
        assert (value <= LIMIT).all() and np.all(fail | (summary[:, 7] >= value[7]-1e-7))
    print(start, "winner", winner, "full scans", len(candidates), flush=True)
    table = pd.DataFrame(OPEN, columns=TECH)
    table["start"], table["id"], table["scenario"] = start, np.arange(len(OPEN)), witness
    table["violation"], table["selected"] = fail, table.id == winner
    table[COLUMNS] = summary
    return winner, table


def report(cases, start, j, sample, end, rows, dates):
    t = evaluate(cases, start, j, end)
    excess = t > LIMIT
    row = dict(sample=sample, through=2024+end, start=start, id=j, scenarios=len(cases),
               failures=excess.any(axis=1).sum(), carbon_debt=excess[:, 3].sum(),
               service_or_spending=excess[:, :3].any(axis=1).sum(), **dict(zip(COLUMNS, t.max(axis=0))))
    print(sample, end, start, j, row["failures"], t[:, 3].max(), -t[:, 7].max(), flush=True)
    rows.append(row)
    for k in np.unique(t.argmax(axis=0)):
        c = cases[k]
        a = BASE if start == "unchanged" else make(delay(start, c[0]), [j])[0]
        paths = []
        for b in [np.ones_like(a), a]:
            series = original(c, b, end)
            np.testing.assert_allclose(annual(settings(), c, b, end), series, atol=1e-7, rtol=0)
            paths.append(series)
        delta = np.cumsum(paths[1][:, :4]-paths[0][:, :4], axis=0)
        np.testing.assert_allclose(delta.max(0), t[k, :4], atol=1e-7, rtol=0)
        for h, line in enumerate(delta):
            dates.append(dict(sample=sample, through=2024+end, start=start, id=j, scenario=k,
                              **dict(zip(AXES, c)), year=h+2025, **dict(zip(FIELDS, line))))


def main():
    winners = {"unchanged": -1}
    tables, rows, dates = [], [], []
    for start in ["immediate", "wait", "conditional"]:
        j, table = search(start)
        tables.append(table)
        if j >= 0:
            winners[start] = j
    pd.concat(tables).to_csv(OUT/"e20_witnesses.csv", index=False, float_format="%.15g", lineterminator="\n")
    points = qmc.Sobol(3, seed=879421, scramble=True).random_base2(15)
    sample = np.column_stack([np.repeat(np.arange(11), len(points)), np.tile(points, (11, 1))])
    for start, j in winners.items():
        report(GRID, start, j, "design", 36, rows, dates)
        for end in (36, YEARS):
            report(sample, start, j, "challenge", end, rows, dates)
    for tag, values in [("summary", rows), ("prefixes", dates)]:
        pd.DataFrame(values).to_csv(OUT/f"e20_{tag}.csv", index=False, float_format="%.15g", lineterminator="\n")


if __name__ == "__main__":
    main()
