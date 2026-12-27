"""Two-period curves on three development folds with an aggregate edit budget."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from e8_frontier import ROOT, ONE, batches, frontier, support


def quota(sizes):
    """Largest remainders with the same fold tie order as capacity_guard."""
    ideal = .1 * np.asarray(sizes)
    q = np.floor(ideal).astype(int)
    missing = int(np.ceil(.1 * sum(sizes))) - int(q.sum())
    q[np.argsort(-(ideal-q), kind="stable")[:missing]] += 1
    return q


def combine(curves):
    # Independent folds share one integer edit budget. Keep only nondominated sums.
    states = [(0, 0)]
    for curve in curves:
        options = sorted((i+j, a+b) for i, a in states for j, b in curve)
        states = []
        for point in options:
            if not states or point[1] < states[-1][1]:
                states.append(point)
    return states


def main(predictions, transitions):
    meta = pd.read_parquet(predictions)
    edges = pd.read_parquet(transitions)
    for side in ["before", "after"]:
        ids = edges["row_"+side].to_numpy(int)
        np.testing.assert_array_equal(meta.row_id.to_numpy()[ids], edges["row_id_"+side])
        np.testing.assert_array_equal(meta.fold.to_numpy()[ids], edges.fold)
    folds = sorted(meta.loc[meta.fold.ge(0), "fold"].unique())
    n = np.array([[(meta.fold.eq(f) & meta.phase.eq(t)).sum() for f in folds] for t in (0,1)])
    quotas = np.stack([quota(sizes) for sizes in n])
    rows = []
    for name in ("base_reference", "strong_S"):
        curves = []
        for j, f in enumerate(folds):
            segment = edges[edges.fold.eq(f)]
            np.testing.assert_array_equal(segment.phase_after.value_counts().sort_index(), n[:, j])
            result = frontier(*batches(meta, segment, name, quotas[:, j]), ONE//100)
            curves.append(result)
        for label, counts, curve in zip([*folds, "joint"], [*quotas.T, quotas.sum(axis=1)],
                                        [*curves, combine(curves)], strict=True):
            for e, u in curve:
                status, low, high = support(curve, e, u)
                rows.append(dict(model=name, fold=label, slots_first=counts[0], slots_second=counts[1],
                                 exceptions=e, ungated_changes=u, status=status, price_from=low, price_to=high))
    table = pd.DataFrame(rows)
    table.to_csv(ROOT/"results/extension/e9_development.csv", index=False, lineterminator="\n")
    print(table.groupby(["model","fold"], sort=False).size())
    print(table[table.fold.eq("joint")].to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
