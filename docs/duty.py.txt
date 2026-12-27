"""Half-hour dispatch rights and control-independent lower bounds on missed minutes."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from tail_control import simulate
from tail_experiment import GRID, GAIN, KEYS, OUT, ROOT, blocks, save


def capacity(a, duration=30, budget=4.5, terms=180):
    """Upper bound on absolute response per unit gain, by minute for a start at zero."""
    m = np.arange(60)
    power = np.clip(.35*np.minimum(m+1, duration-m), 0., 1.)
    # Bound the sum of the most recent k magnitudes and then sum by parts.
    total = np.zeros(60)
    bound = np.zeros(60)
    for j in range(terms):
        extra = np.minimum(power[(m-2-j) % 60], 2*budget+j*budget/60-total)
        total += extra
        bound += extra*a**j
    return bound+a**terms/(1-a)


def unrestricted_capacity(a):
    """Periodic amplitude envelope without an effort limit."""
    t = np.arange(60)
    power = np.clip(.35*np.minimum(t+1, 30-t), 0., 1.)
    weights = a**((t[:, None]-t[None, :]-2) % 60)
    return weights @ power/(1-a**60)


def floors(args, gain, credit=True):
    x, _, a, theta = args
    limit = (capacity(a) if credit else unrestricted_capacity(a))*gain
    count = np.zeros(60, dtype=int)
    for j, column in enumerate(x[:, 1:].T, 1):
        z = np.sort(np.abs(column))
        threshold = theta+limit[(j-np.arange(60)) % 60]+1e-8
        count += len(z)-np.searchsorted(z, threshold, side="right")
    return count


def sweep(folder, tune, picks=None):
    selected = pd.read_csv(OUT/"tail_selection.csv").set_index(KEYS).setting
    rows = []
    with ThreadPoolExecutor(6) as pool:
        for source, lag, args, forecasts, _, days in blocks(folder, tune):
            policy = GRID[int(selected.loc[source, lag])]
            gains = {g: np.full(len(days), float(g)) for g in GAIN}
            lower = {g: floors(args, g) for g in GAIN}
            relaxed = {g: floors(args, g, False) for g in GAIN}
            starts = list(product(GAIN, range(60)))
            if not tune:
                s = int(picks.loc[source, lag])
                starts = [(g, m) for g, m in starts if g == 14 or m in (0, s)]

            def run(item):
                g, m = item
                values, _ = simulate(*args, *forecasts, gains[g], 4.5, policy,
                                     True, True, 1., m, 30)
                v = values.sum(axis=0)
                assert relaxed[g][m] <= lower[g][m] <= v[0]
                return source, lag, g, m, len(days), lower[g][m], *v[:3], relaxed[g][m]

            rows.extend(pool.map(run, starts))
            print("Selection" if tune else "Test", source, lag, flush=True)
    return pd.DataFrame(rows, columns=KEYS+["gain", "start", "hours", "floor",
                                            "minutes", "area", "effort", "unlimited_floor"])


def main(folder):
    validation = sweep(folder, True)
    score = validation.groupby(KEYS+["start"], as_index=False).agg(
        worst=("minutes", "max"), total=("minutes", "sum"), effort=("effort", "sum"))
    picks = score.sort_values(KEYS+["worst", "total", "effort", "start"]).drop_duplicates(KEYS)
    save("duty_training", validation)
    save("duty_choice", picks)
    test = sweep(folder, False, picks.set_index(KEYS).start)
    test = test.merge(picks[KEYS+["start"]].rename(columns={"start": "selected"}), on=KEYS, validate="m:1")
    save("duty_test", test)
    fields = ["hours", "floor", "unlimited_floor", "minutes", "area", "effort"]
    print("Activate at the hour")
    print(test[test.start == 0].groupby("gain")[fields].sum().round(2))
    print("Use historical choice")
    print(test[test.start == test.selected].groupby("gain")[fields].sum().round(2))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/"data/selected")
