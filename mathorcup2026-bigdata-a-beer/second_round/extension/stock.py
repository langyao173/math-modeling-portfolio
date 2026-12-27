"""Information retained by a fixed assay order at every possible stopping depth."""
from itertools import combinations, permutations

import numpy as np
import pandas as pd

from acquire import AssayModel, OUT, ROOT, style_split

RESULTS = OUT/"stock"
TRIPLES = np.array(list(combinations(range(47), 3)))
ORDERS = np.array(list(permutations(range(3))))
MASKS = (1 << TRIPLES.astype(np.int64)).sum(axis=1)


def inputs():
    # S1 of the first-round public workbook supplies the same field ranks.
    book = ROOT.parent/"data/external/schreurs2024_supplementary.xlsx"
    frame = pd.read_excel(book, sheet_name="Supplementary File S1").set_index("beer")
    meta = pd.read_csv(ROOT/"data/derived/chemical_metadata.csv").set_index("index_file1")
    meta = meta[meta.calibrated_sheet_available]
    x = frame[meta.field].to_numpy(float)
    folder = ROOT/"data/public"
    raw = pd.read_csv(folder/"Raw sensory data anonymized.csv", encoding="latin-1")
    mp = pd.read_csv(folder/"raw_to_competition_mapping.csv").set_index("raw_beer_id").beer
    faults = ["dms", "diacetyl", "X4vg", "t2n", "stale_hops"]
    y = raw.groupby(raw.beer_name.map(mp))[faults].mean().loc[frame.index].to_numpy()
    folds = pd.read_csv(ROOT/"contract/folds.csv").set_index("beer").loc[frame.index]
    routine = meta.calibrated.eq("yes").to_numpy()
    assert x.shape == (250, 70) and routine.sum() == 23 and (y.max(1) >= 1.5).sum() == 59
    assert np.isfinite(x[:, routine]).all()
    return meta, routine, x, y, folds, frame.tasting_category_fine.to_numpy()


def splits(folds, styles):
    for layout in ("original", "style"):
        for rep in range(3):
            group = (folds[f"rep{rep}"].to_numpy() if layout == "original"
                     else style_split(styles, rep))
            for f in range(5):
                train, test = np.flatnonzero(group != f), np.flatnonzero(group == f)
                assert len(test) == 50
                yield dict(layout=layout, repeat=rep, fold=f), train, test


def residual_law(model, routine):
    # Remove information in the routine block. The common shift due to the
    # observed routine values cancels from the contrast between the two classes.
    delta = model.means[1]-model.means[0]
    cov = model.cov
    projection = np.linalg.solve(cov[np.ix_(routine, routine)], cov[np.ix_(routine, ~routine)])
    conditional = cov[np.ix_(~routine, ~routine)]-cov[np.ix_(~routine, routine)]@projection
    d = delta[~routine]-delta[routine]@projection
    return d, (conditional+conditional.T)/2


def levels(d, cov):
    first = d*d/cov.diagonal()
    # Add a second observation after conditioning it on the first.
    i, j = np.triu_indices(len(d), k=1)
    second = np.zeros_like(cov)
    slope = cov[i, j]/cov[i, i]
    second[i, j] = first[i]+(d[j]-slope*d[i])**2/(cov[j, j]-slope*cov[i, j])
    second += second.T
    block = cov[TRIPLES[:, :, None], TRIPLES[:, None, :]]
    weights = np.linalg.solve(block, d[TRIPLES, None]).squeeze(-1)
    third = np.sum(d[TRIPLES]*weights, axis=1)
    return first, second, third


def ratios(level):
    first, second, third = level
    i, j, k = TRIPLES[:, ORDERS].transpose(2, 0, 1)
    q1 = first[i]/first.max()
    q2 = second[i, j]/second.max()
    q3 = third/third.max()
    return np.minimum(np.minimum(q1, q2), q3[:, None])


def indices(q):
    triple, ordering = np.unravel_index(q.argmax(), q.shape)
    return TRIPLES[triple, ORDERS[ordering]]


def profile(level, path):
    first, second, third = level
    i, j, _ = path
    pos, = np.flatnonzero(MASKS == sum(1 << int(t) for t in path))
    return np.array([first[i], second[i, j], third[pos]])


def myopic(level):
    first, second, third = level
    i = first.argmax()
    j = second[i].argmax()
    candidates = ((MASKS >> i) & (MASKS >> j) & 1).astype(bool)
    triple = TRIPLES[np.argmax(np.where(candidates, third, -1))]
    k, = set(triple)-{i, j}
    return [i, j, k]


def solve():
    meta, routine, x, y, folds, styles = inputs()
    fields = meta.index.to_numpy()[~routine]
    values, rows, laws = [], [], []
    for key, tr, te in splits(folds, styles):
        model = AssayModel(x[tr], y[tr].max(1, keepdims=True))
        d, cov = residual_law(model, routine)
        law = levels(d, cov)
        maxima = np.array([a.max() for a in law])
        q = ratios(law)
        best, greedy = indices(q), myopic(law)
        minimum = min(profile(law, best)/maxima)
        assert abs(minimum-q.max()) < 1e-12
        row = dict(**key, test_rows=" ".join(map(str, te)), ratio=minimum,
                   greedy_ratio=min(profile(law, greedy)/maxima))
        for r in range(3):
            row[f"max_{r+1}"] = maxima[r]
            row[f"chosen_{r+1}"] = profile(law, best)[r]
            row[f"field_{r+1}"] = fields[best[r]]
            row[f"greedy_{r+1}"] = fields[greedy[r]]
        rows.append(row)
        laws.append((d, cov))
        values.append(q)
    RESULTS.mkdir(exist_ok=True)
    write(pd.DataFrame(rows), "orders")
    d, cov = zip(*laws)
    np.savez_compressed(RESULTS/"laws.npz", d=d, cov=cov, fields=fields)
    write(meta[~routine][["field", "chemical_name_short", "missing_n"]].reset_index(), "fields")
    return np.stack(values), fields, ~np.isnan(x[:, ~routine]).any(0)


def write(frame, stem):
    frame.to_csv(RESULTS/(stem+".csv"), index=False, float_format="%.13g", lineterminator="\n")


if __name__ == "__main__":
    q, fields, complete = solve()
    print("Number of ordered triples", q.shape[1]*q.shape[2])
    print("All three optima attained", np.count_nonzero(q.max((1, 2)) > 1-1e-11))
    print("Worst fraction with one global order", q.min(0).max())
