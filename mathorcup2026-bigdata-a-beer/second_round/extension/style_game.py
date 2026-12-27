"""One assay against unknown style partitions. Integer payoffs and rational strategies."""
from fractions import Fraction as F
import json
from math import lcm

import numpy as np
import pandas as pd
from scipy.optimize import linprog
import sympy as sp

from stock import RESULTS, write
from style_partitions import inputs, partitions


def by_split(v, splits):
    s = v[splits[:, 0]].copy()
    for col in splits.T[1:]:
        s += v[col]
    return s


def overview(frame, splits):
    reference = {k: by_split(frame[k].to_numpy(dtype=np.int16), splits)
                 for k in ["routine", "sequential", "plate"]}
    summary, hist = [], []
    for policy, series in frame.items():
        score = by_split(series.to_numpy(dtype=np.int16), splits)
        count = np.bincount(score)
        record = dict(policy=policy, mean=score.mean(), minimum=score.min(), maximum=score.max())
        for pct in (5, 25, 50, 75, 95):
            record[f"q{pct}"] = np.searchsorted(count.cumsum(), (pct*len(score)+99)//100)
        for k, base in reference.items():
            record[f"above_{k}"] = np.count_nonzero(score > base)
            record[f"equal_{k}"] = np.count_nonzero(score == base)
            record[f"below_{k}"] = np.count_nonzero(score < base)
        summary.append(record)
        hist.extend(dict(policy=policy, hits=i, partitions=z) for i, z in enumerate(count) if z)
    write(pd.DataFrame(summary), "partition_scores")
    write(pd.DataFrame(hist), "partition_counts")


def recover(matrix, x, value):
    """Recover a basic strategy from tight equalities, then check it separately."""
    active = np.flatnonzero(x > 1e-9)
    tight = matrix[abs(matrix@x-value) < 1e-7][:, active]
    rows = np.unique(tight, axis=0)
    system = sp.Matrix([[1]*len(active)+[0]]+[list(map(int, row))+[-1] for row in rows])
    pivots = system.T.rref()[1]
    basis = system[list(pivots), :]
    assert basis.is_square
    point = basis.inv()[:, 0]
    p = {int(i): F(v) for i, v in zip(active, point[:-1]) if v}
    assert all(v > 0 for v in p.values()) and sum(p.values()) == 1
    return p, F(point[-1])


def solve_game(frame, splits):
    """Maximise worst expected hits. Generate only binding partition constraints."""
    h = frame.to_numpy(dtype=np.int32)
    n = h.shape[1]
    initial = h.mean(0).argmax()
    rows = [int(by_split(h[:, initial], splits).argmin())]
    while True:
        small = h[splits[rows]].sum(axis=1)
        fit = linprog(np.r_[np.zeros(n), -1.], A_ub=np.c_[-small, np.ones(len(rows))],
                      b_ub=np.zeros(len(rows)), A_eq=[np.r_[np.ones(n), 0]], b_eq=[1.],
                      bounds=[(0, None)]*n+[(None, None)], method="highs-ds")
        if not fit.success:
            raise RuntimeError(fit.message)
        p, v = fit.x[:-1], fit.x[-1]
        scores = by_split(h@p, splits)
        worst = int(scores.argmin())
        if scores[worst] >= v-1e-8:
            break
        assert worst not in rows
        rows.append(worst)

    # The finite saddle point can be checked in both directions using integers.
    player, value = recover(small, p, v)
    opponent, bound = recover(small.T, -fit.ineqlin.marginals, v)
    assert value == bound
    scale = lcm(value.denominator, *(w.denominator for w in player.values()))
    batch = [sum(int(w*scale)*int(row[j]) for j, w in player.items()) for row in h]
    dtype = np.int64 if 5*max(map(abs, batch)) < 2**63 else object
    assert min(by_split(np.array(batch, dtype=dtype), splits)) == value*scale
    upper = [sum(w*int(small[i, j]) for i, w in opponent.items()) for j in range(n)]
    assert max(upper) == value
    pure = {name: int(by_split(h[:, j], splits).min()) for j, name in enumerate(frame.columns)}
    return dict(value=str(value), decimal=float(value), best_pure=max(pure.values()),
                best_pure_policies=[k for k, v in pure.items() if v == max(pure.values())],
                policy={frame.columns[j]: str(w) for j, w in player.items()},
                adversary=[dict(batches=splits[rows[i]].tolist(), weight=str(w))
                           for i, w in opponent.items()], constraints=len(rows))


def main():
    data = inputs()
    batches, splits, _ = partitions(data[-1])
    hits = pd.read_csv(RESULTS/"holdout_hits.csv.gz", index_col="batch")
    assert np.array_equal(hits.index, np.arange(len(hits)))
    assert np.array_equal(np.bincount(splits.ravel()), batches.query("batch>=0").partitions)
    assert hits.shape == (2803, 240) and hits.min().min() >= 0 and hits.max().max() <= 10
    overview(hits, splits)
    games = {}
    for cost in (5, 10, 15, 20, 25):
        fixed = hits.filter(regex=f"^field[0-9]+_{cost}$")
        assert fixed.shape[1] == 47
        games[f"hits_{cost}"] = solve_game(fixed, splits)
        games[f"gain_{cost}"] = solve_game(fixed.sub(hits.routine, axis=0), splits)
        for name in ("hits", "gain"):
            record = games[f"{name}_{cost}"]
            print(name, cost, record["best_pure"], record["value"], record["policy"], flush=True)
    (RESULTS/"games.json").write_text(json.dumps(games, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
