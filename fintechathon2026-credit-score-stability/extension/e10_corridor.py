"""First-batch scores that preserve all attainable second-batch promises in a band."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from e7_two_periods import GAP, ONE, ROOT, batches
from e9_development import quota

R = ONE//100
OUT = ROOT/"results/extension"


def limits(p, g, top):
    """Cutoffs consistent with the scores that cannot move."""
    lo = p[~g & ~top].max(initial=0)
    hi = p[~g & top].min(initial=ONE)-GAP
    if lo > hi:
        raise ValueError("The fixed scores preclude the prescribed separation")
    return int(lo), int(hi)


def individual(old, p, g, top):
    """Relax the first cutoff separately for each row, keeping forced exceptions."""
    lo, hi = limits(p, g, top)
    a, b = np.where(top, lo+GAP, 0), np.where(top, ONE, hi)
    left, right = np.maximum(a, old-R), np.minimum(b, old+R)
    forced = g & (left > right)
    left = np.where(g, np.where(forced, a, left), p)
    right = np.where(g, np.where(forced, b, right), p)
    return left, right, int(forced.sum())


def preserve(left, right, band):
    """Keep every attainable upper and lower assignment throughout the band."""
    a, b = band
    low = np.where(right < a+GAP-R, left, np.maximum(left, np.minimum(right, b+GAP-R)))
    high = np.where(left > b+R, right, np.minimum(right, np.maximum(left, a+R)))
    return low, high


def commit(old, p, g, top, band=None):
    """Use only first-batch inputs and an optional forecast interval."""
    left, right, count = individual(old, p, g, top)
    if band is not None:
        left, right = preserve(left, right, band)
    lo = left[~top].max(initial=0)
    hi = right[top].min(initial=ONE)-GAP
    if lo > hi or (left > right).any():
        raise ValueError("No common cutoff attains all individual bounds")
    x = np.clip(p, left, right)
    # Absolute movement is convex in the common cutoff. Its slope starts at
    # minus the unprotected count and increases once at each projected score.
    rank = int((~top).sum())-1
    t = int(np.clip(np.partition(x-GAP*top, rank)[rank], lo, hi)) if rank >= 0 else int(lo)
    x = np.where(top, np.maximum(x, t+GAP), np.minimum(x, t))
    assert np.all(x[~g] == p[~g]) and np.sum(g & (np.abs(x-old) > R)) == count
    assert np.all(np.where(top, x >= t+GAP, x <= t))
    return x, count, t


def respond(x, p, g, top, parent):
    """Choose the second cutoff after observing the second group."""
    lo, hi = limits(p, g, top)
    v = x[parent]
    upper = np.sort(v[g & top]+R-GAP)
    lower = np.sort(v[g & ~top]-R)
    cuts = np.unique(np.clip(np.r_[lo, lower], lo, hi))
    losses = np.searchsorted(upper, cuts)+len(lower)-np.searchsorted(lower, cuts, side="right")
    idx = losses.argmin()
    t = cuts[idx]
    a, b = np.where(top, t+GAP, 0), np.where(top, ONE, t)
    left, right = np.maximum(a, v-R), np.minimum(b, v+R)
    y = np.where(g & (left <= right), np.clip(p, left, right), np.clip(p, a, b))
    assert np.all(y[~g] == p[~g]) and np.sum(g & (np.abs(y-v) > R)) == losses[idx]
    return int(losses[idx])


def inputs(paths):
    """E9 fold quotas and the previously examined E8 historical cohort."""
    data = {}
    for case, pred, links in (("development", *paths[:2]), ("historical", *paths[2:])):
        meta = pd.read_parquet(pred)
        edges = pd.read_parquet(links)
        for side in ("before", "after"):
            ids = edges["row_"+side].to_numpy(int)
            np.testing.assert_array_equal(meta.row_id.to_numpy()[ids], edges["row_id_"+side])
            np.testing.assert_array_equal(meta.fold.to_numpy()[ids], edges.fold)
        folds = sorted(meta.loc[meta.fold.ge(0), "fold"].unique())
        n = np.array([[(meta.fold.eq(f) & meta.phase.eq(j)).sum() for f in folds] for j in (0, 1)])
        slots = np.stack([quota(sizes) for sizes in n])
        for name in ("base_reference", "strong_S"):
            for j, f in enumerate(folds):
                sub = edges[edges.fold.eq(f)]
                np.testing.assert_array_equal(sub.phase_after.value_counts().sort_index(), n[:, j])
                values = batches(meta, sub, name, slots[:, j])
                parent = values[-1]
                assert len(np.unique(parent)) == len(parent)
                data[case, name, int(f)] = values
    return data


def forecast(data, key):
    """Estimate the shift from other development folds of this model only."""
    shifts = []
    for k, (_, p, y, g, h, top, above, _) in data.items():
        if k[0] == "development" and k[1] == key[1] and k != key:
            lo = limits(p, g, top)[0]
            shifts.extend(z-lo for z in limits(y, h, above))
    _, p, _, g, _, top, _, _ = data[key]
    return limits(p, g, top)[0]+(min(shifts)+max(shifts))//2


def hindsight(case, model, fold):
    name = "e9_development" if case == "development" else "e8_frontier"
    df = pd.read_csv(OUT/(name+".csv"))
    sub = df[(df.model == model) & (df.ungated_changes == 0)]
    if case == "development":
        sub = sub[sub.fold == str(fold)]
    return int(sub.exceptions.item())


def main(paths):
    data = inputs(paths)
    rows = []
    for key, (old, p, y, g, h, top, above, parent) in data.items():
        centre = forecast(data, key)
        x0, forced, t0 = commit(old, p, g, top)
        optimum = hindsight(*key)
        for half in (None, 0, R//4, R//2, 3*R//4, R-GAP//2):
            band = None if half is None else (centre-half, centre+half)
            x, count, t = commit(old, p, g, top, band)
            assert count == forced and t == t0
            lo, hi = limits(y, h, above)
            covered = band is not None and band[0] <= lo and hi <= band[1]
            total = count+respond(x, y, h, above, parent)
            assert total >= optimum and (not covered or total == optimum)
            rows.append(dict(cohort=key[0], model=key[1], fold=key[2],
                             halfwidth_ticks="myopic" if half is None else half,
                             covered=covered if band is not None else "", first=count,
                             exceptions=total, hindsight=optimum, changed=int(np.sum(x != x0)),
                             displacement_ticks=int(np.abs(x-x0).sum()),
                             from_raw_ticks=int(np.abs(x-p).sum())))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"e10_corridor.csv", index=False, lineterminator="\n")
    print(table.groupby(["cohort", "model", "halfwidth_ticks"], sort=False)
          [["exceptions", "hindsight", "changed", "displacement_ticks"]].sum().to_string())


if __name__ == "__main__":
    main(list(map(Path, sys.argv[1:])))
