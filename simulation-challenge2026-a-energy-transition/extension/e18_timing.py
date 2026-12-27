"""Compare timing with the same 36-year mean order multipliers.

A policy selects one of two levels for each of eight technologies before
and after 2040. Its paired stationary comparator uses each technology's
time average. The two families therefore have exactly the same size.
"""
from itertools import product
import json

import numpy as np
import pandas as pd

from e17_annual import OUT, YEARS, settings, batch
from e9_scenario_cuts import FIELDS, TOL

# Rounded design points from exploratory searches. A priority acts on desired
# orders. It does not override lead times, build limits or the funding cap.
EARLY = np.array([.75, 1., 1., 1.25, .25, 2., 1., 1., 1., .25, .25, 3.5])
LATE = np.array([.25, 3.5, 1.25, 3.75, .25, .675, 1., 1., 1., .375, .5, .9])
SWITCH = 16
AXES = ["cell", "wind", "solar", "smooth"]
MARGIN = .01
GRID = np.array(list(product(range(11), np.arange(17)/16, np.arange(17)/16, np.arange(9)/8)))


def combinations():
    differing = np.flatnonzero(EARLY != LATE)
    assert len(differing) == 8
    switches = np.array(list(product([False, True], repeat=8)))
    options = np.tile(EARLY, (len(switches), 1))
    options[:, differing] = np.where(switches, LATE[differing], EARLY[differing])
    return options


LEVELS = combinations()


def rules(ids, family):
    ids = np.asarray(ids)
    a, b = LEVELS[ids//256], LEVELS[ids % 256]
    if family == "constant":
        return np.repeat(((SWITCH*a+(36-SWITCH)*b)/36)[:, None, :], YEARS, axis=1)
    assert family == "staged"
    out = np.empty((len(ids), YEARS, 12))
    out[:, :SWITCH] = a[:, None]
    out[:, SWITCH:] = b[:, None]
    return out


def violations(change, ref, cases):
    """Retain the old constraints and add a 1% shortage margin under delay."""
    over = change[:, :3]-TOL
    over[:, :2] += MARGIN*(cases[:, :1] > 0)*ref[:, :2]
    return over


def search(family, cases, ref):
    """Race all options. One violated constraint or binding lower bound per rival."""
    p = settings()
    n = len(LEVELS)**2
    worst = np.full(n, -np.inf)
    at = np.full(n, -1, dtype=int)
    differences = np.zeros((n, 4))
    stop = np.zeros(n, dtype=bool)
    eligible = np.arange(n)
    completed = set()
    used, log = set(), []
    position = {tuple(c): j for j, c in enumerate(cases)}

    def screen(k):
        nonlocal eligible
        if k in used:
            return
        used.add(k)
        rows = cases[k:k+1]
        fixed = ref[k:k+1]
        delta = batch(p, rows, rules(eligible, family))-fixed
        fail = (violations(delta, fixed, rows) > 0).any(axis=1)
        update = fail | (delta[:, -1] > worst[eligible])
        ids = eligible[update]
        at[ids] = k
        differences[ids] = delta[update]
        worst[ids] = delta[update, -1]
        stop[eligible[fail]] = True
        eligible = eligible[~fail]
        log.append([len(used), k, len(eligible), len(completed)])
        if len(used) <= 5 or len(used) % 25 == 0:
            print(family, len(used), len(eligible), len(completed), flush=True)

    for cell in [5, 10, 0, 1, 3, 6, 9, 2, 4, 7, 8]:
        for u, v, z in product([0., 1.], repeat=3):
            screen(position[cell, u, v, z])
    while len(eligible):
        j = int(eligible[worst[eligible].argmin()])
        if j in completed:
            break
        y = batch(p, cases, rules([j], family))-ref
        over = violations(y, ref, cases)
        completed.add(j)
        # Select new cuts using the winning candidate, then apply each to all survivors.
        cuts = [int(y[:, -1].argmax())]
        cuts.extend(int(over[:, i].argmax()) for i in range(3) if over[:, i].max() > 0)
        for k in cuts:
            screen(k)
        if not stop[j]:
            assert np.isclose(worst[j], y[:, -1].max(), atol=1e-7, rtol=0)
            incumbent = worst[j]
            # A single observed loss higher than this incumbent excludes the rival.
            eligible = eligible[worst[eligible] <= incumbent+1e-7]
    assert len(eligible) and j in completed and np.all(at >= 0)
    delta = batch(p, cases, rules([j], family))-ref
    assert violations(delta, ref, cases).max() <= 0
    assert np.all(stop | (worst >= delta[:, -1].max()-1e-7))
    tied = []
    for k in eligible:
        if worst[k] <= worst[j]+1e-7:
            check = delta if k == j else batch(p, cases, rules([k], family))-ref
            if (violations(check, ref, cases) <= 0).all() and check[:, -1].max() <= worst[j]+1e-7:
                tied.append(int(k))
    print(family, j, len(used), len(completed), delta.max(axis=0), tied, flush=True)
    np.savez_compressed(OUT/f"e18_{family}.npz", witness=at, delta=differences, violation=stop,
                        winner=j, winner_delta=delta)
    pd.DataFrame(log, columns=["round", "scenario", "survivors", "full_scans"]).to_csv(
        OUT/f"e18_{family}_cuts.csv", index=False, lineterminator="\n")
    chosen = rules([j], family)[0]
    return {"id": j, "first": chosen[0].tolist(), "second": chosen[SWITCH].tolist(),
            "minimum_saving_mt": -float(delta[:, -1].max()), "cuts": len(used), "search_scans": len(completed),
            "feasible_ties": tied}


def main():
    ref = batch(settings(), GRID, np.ones((1, YEARS, 12)))
    pd.DataFrame(np.column_stack([GRID, ref]), columns=AXES+FIELDS).to_csv(
        OUT/"e18_grid.csv", float_format="%.16g", lineterminator="\n", index_label="scenario")
    solution = {k: search(k, GRID, ref) for k in ("constant", "staged")}
    (OUT/"e18_policies.json").write_text(json.dumps(solution, indent=2)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
