"""Directional policies, the hindsight movement benchmark and the pooled curves."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from e10_corridor import R, GAP, ONE, OUT, individual, commit, forecast, inputs, respond, limits, hindsight
from e11_insurance import exposures, depth


def oracle(x, left, right, y, h, above, parent):
    """Minimise second failures, moved rows, then distance with the future visible."""
    lo, hi = limits(y, h, above)
    low, high = left[parent][h & ~above], right[parent][h & above]
    lower, upper = x[parent][h & ~above], x[parent][h & above]
    events = np.r_[lo, hi, low-R, high+R-GAP, lower-R, upper+R-GAP]
    cuts = np.unique(np.clip(np.r_[events, events-1, events+1], lo, hi))
    best = None
    for t in cuts:
        needed = (t+GAP-R > high).sum()+(t+R < low).sum()
        up = (t+GAP-R-upper)[t+GAP-R <= high].clip(min=0)
        down = (lower-t-R)[t+R >= low].clip(min=0)
        proposal = int(needed), int(np.count_nonzero(up)+np.count_nonzero(down)), int(up.sum()+down.sum())
        if best is None or proposal < best:
            best = proposal
    return best


def directional(value):
    """Gains from protecting each side on one completed calibration fold."""
    old, p, y, g, h, top, above, parent = value
    x, _, t = commit(old, p, g, top)
    full, _, u = commit(old, p, g, top, limits(y, h, above))
    assert t == u
    base = respond(x, y, h, above, parent)
    return np.array([base-respond(v, y, h, above, parent)
                     for v in (np.minimum(full, x), np.maximum(full, x))])


def policies(paths):
    data = inputs(paths)
    train = {k: directional(v) for k, v in data.items() if k[0] == "development"}
    rows = []
    for key, (old, p, y, g, h, top, above, parent) in data.items():
        gains = sum(v for k, v in train.items() if k != key and k[1] == key[1])
        a, b = gains > 0
        mode = ("neither", "lower", "raise_score", "both")[int(a)+2*int(b)]
        centre = forecast(data, key)
        left, right, _ = individual(old, p, g, top)
        x, forced, t = commit(old, p, g, top)
        opt = hindsight(*key)
        # For the hindsight comparator keep the current cutoff and the first minimum.
        low, high = np.maximum(left, np.where(top, t+GAP, 0)), np.minimum(right, np.where(top, ONE, t))
        lost, n, distance = oracle(x, low, high, y, h, above, parent)
        assert lost+forced == opt
        for half in (0, R//4, R//2, 3*R//4, R-GAP//2):
            band = centre-half, centre+half
            full, _, u = commit(old, p, g, top, band)
            assert u == t
            down, up = np.minimum(full, x), np.maximum(full, x)
            chosen = dict(neither=x, lower=down, raise_score=up, both=full)
            for name, v in chosen.items():
                assert np.sum(g & (np.abs(v-old) > R)) == forced
                count = forced+respond(v, y, h, above, parent)
                rows.append(dict(cohort=key[0], model=key[1], fold=key[2], halfwidth_ticks=half,
                                 rule=name, selected=name == mode, calibration_lower=int(gains[0]),
                                 calibration_raise=int(gains[1]), exceptions=count, hindsight=opt,
                                 changed=int(np.sum(x != v)), displacement_ticks=int(np.abs(x-v).sum()),
                                 exposure=depth(exposures(v, left, right, band)),
                                 hindsight_changed=n, hindsight_displacement_ticks=distance))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"e12_direction.csv", index=False, lineterminator="\n")
    print(table[table.selected & table.halfwidth_ticks.eq(R//2)].to_string(index=False))


def pool():
    """The tie break uses the cap vector, never the observed second-period performance."""
    df = pd.read_csv(OUT/"e11_insurance.csv")
    rows = []
    for (cohort, model, priority), group in df.groupby(["cohort", "model", "priority"]):
        def rank(x):
            return (x[0], x[1], x[2]) if priority == "count" else (x[1], x[2])
        best = {0: (0, 0, (), 0)}
        for _, sub in group.groupby("fold", sort=True):
            nxt = {}
            for v in sub.itertuples():
                for cap, (n, d, split, errors) in best.items():
                    k = cap+v.cap
                    x = n+v.changed, d+v.displacement_ticks, split+(v.cap,), errors+v.exceptions
                    if k not in nxt or rank(x) < rank(nxt[k]):
                        nxt[k] = x
            best = nxt
        for cap, (n, d, split, errors) in sorted(best.items()):
            rows.append(dict(cohort=cohort, model=model, priority=priority, cap=cap, changed=n,
                             displacement_ticks=d, allocation=" ".join(map(str, split)), exceptions=errors))
    pd.DataFrame(rows).to_csv(OUT/"e12_pooled.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    policies(list(map(Path, sys.argv[1:])))
    pool()
