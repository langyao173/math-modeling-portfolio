"""Minimum possible instability at a fixed top-k list. Output only aggregate counts."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/code"))
import capacity_guard as cg

DELTA = 1e-9  # strict protected/unprotected separation in probability units


def frontier(base, previous, gate, protected):
    """For each permitted exception count, minimise the largest remaining absolute change."""
    a = np.r_[np.sort(previous[protected & gate]), 1.]
    b = np.r_[np.sort(previous[~protected & gate])[::-1], 0.]
    low = max(base[~protected & ~gate], default=0.)
    high = min(base[protected & ~gate], default=1.)-DELTA
    if low > high:
        raise ValueError("The fixed scores outside the gate preclude the requested separation.")
    curve = []
    for m in range(int(gate.sum())+1):
        i = np.arange(max(0, m-len(b)+1), min(m+1, len(a)))
        j = m-i
        r = np.maximum(0., np.maximum(low+DELTA-a[i], b[j]-high))
        r = np.maximum(r, (b[j]+DELTA-a[i])/2)
        h = r.argmin()
        radius = r[h]
        t = max(low, b[j[h]]-radius)
        assert t <= min(high, a[i[h]]+radius-DELTA)+1e-12
        curve.append((m, radius, int(i[h]), t))
        if radius == 0:
            break
    return curve


def select(base, previous, gate, protected, radius, curve):
    """Attain the minimum exception count by projection. No outcome labels are used."""
    m, _, i, _ = next(row for row in curve if row[1] <= radius)
    a = np.r_[np.sort(previous[protected & gate]), 1.]
    b = np.r_[np.sort(previous[~protected & gate])[::-1], 0.]
    low = max(base[~protected & ~gate], default=0.)
    high = min(base[protected & ~gate], default=1.)-DELTA
    left = max(low, b[m-i]-radius)
    right = min(high, a[i]+radius-DELTA)
    center = .5*(base[protected].min()+base[~protected].max())
    t = np.clip(center,left,right)
    z = np.clip(base, previous-radius, previous+radius)
    y = np.where(protected, np.maximum(z, t+DELTA), np.minimum(z, t))
    q = np.where(gate, y, base)
    assert q[protected].min() >= q[~protected].max()+DELTA-1e-12
    assert np.sum(gate & (np.abs(q-previous) > radius+1e-12)) == m
    return q, m


def analyse(folder):
    meta = pd.read_parquet(folder / "predictions.parquet")
    edges = pd.read_parquet(folder / "edges.parquet")
    assert meta.fold.eq(0).all()
    results, records = [], []
    for model in ["base_reference", "strong_S"]:
        raw = meta[model].to_numpy()
        prior, _ = cg.apply_sequence(raw, meta, edges)
        if model == "base_reference":
            np.testing.assert_array_equal(prior, meta.guard10)
        for phase in (0,1):
            e = edges.loc[edges.phase_after == phase].sort_values("row_after")
            now = e.row_after.to_numpy(int)
            np.testing.assert_array_equal(now, np.flatnonzero(meta.phase == phase))
            previous = prior[e.row_before.to_numpy(int)]
            base = raw[now]
            k = int(np.ceil(len(now)*.10))
            order = cg.order(base, meta.iloc[now].row_id.to_numpy())
            top = np.zeros(len(now),bool)
            top[order[:k]] = True
            for name, gate in [("seven_05", e.seven_05.to_numpy(bool)), ("all", np.ones(len(now),bool))]:
                info = dict(base_model=model, phase=phase, gate=name, rows=len(now), top=k, protected_updates=gate.sum())
                curve = frontier(base, previous, gate, top)
                # A separate threshold enumeration provides a finite check for each radius.
                for radius in [.0025,.005,.01,.02,.04]:
                    new, m = select(base, previous, gate, top, radius, curve)
                    a, b = previous[gate & top], previous[gate & ~top]
                    lo = max(base[~gate & ~top], default=0.)
                    hi = min(base[~gate & top], default=1.)-DELTA
                    trial = np.clip(np.r_[lo, hi, a+radius-DELTA, b-radius],lo,hi)
                    errors = (trial[:,None] > a+radius-DELTA+1e-12).sum(1)
                    errors += (trial[:,None] < b-radius-1e-12).sum(1)
                    assert m == errors.min()
                    np.testing.assert_equal(np.sort(cg.order(new,meta.iloc[now].row_id.to_numpy())[:k]),
                                            np.flatnonzero(top))
                    results.append(dict(**info, radius_pp=radius*100, minimum_exceptions=m,
                                        fixed_history_exceptions=int((gate & (np.abs(prior[now]-previous) > radius+1e-12)).sum()),
                                        no_exceptions_radius_pp=curve[0][1]*100))
                # Sample the curve at pooled counts to avoid exporting individual histories.
                for m, radius, _, _ in curve:
                    if m % 10 == 0 or radius == 0:
                        records.append(dict(**info, exceptions=m, minimum_radius_pp=radius*100))
    return pd.DataFrame(results), pd.DataFrame(records)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Provide the directory containing predictions.parquet and edges.parquet")
    summary, radii = analyse(Path(sys.argv[1]))
    for name, frame in [("exceptions",summary),("radii",radii)]:
        frame.to_csv(ROOT / f"results/extension/e5_{name}.csv", index=False,
                     float_format="%.4f", lineterminator="\n")
    print(summary[summary.radius_pp == 1].round(3).to_string(index=False))
