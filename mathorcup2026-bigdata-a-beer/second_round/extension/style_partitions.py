"""Every five-way split of 22 whole styles into batches of 50.

A policy fitted on the complement of a batch has the same decisions in each
partition containing that batch. Solve the batch once. Reuse only its hits.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import os

import numpy as np
import pandas as pd
from scipy.special import softmax

from acquire import AssayModel, MASS
from stock import inputs, RESULTS, write, levels, residual_law, ratios, TRIPLES
from stock_review import start, run, top, training_menu


def partitions(styles):
    names, inverse, size = np.unique(styles, return_inverse=True, return_counts=True)
    count = len(names)

    def batches(space, pos, mask):
        if not space:
            yield mask
            return
        for j in range(pos, count):
            if size[j] <= space:
                yield from batches(space-size[j], j+1, mask | (1 << j))

    masks = sorted(batches(50, 0, 0))
    ids = {m: i for i, m in enumerate(masks)}
    contains = [[m for m in masks if m >> j & 1] for j in range(count)]
    priority = sorted(range(count), key=lambda i: len(contains[i]))

    def complete(remain, depth):
        if depth == 1:
            yield (ids[remain],)
            return
        # In any completion, exactly one batch contains this pivot style.
        pivot = next(i for i in priority if remain >> i & 1)
        for m in contains[pivot]:
            if m & remain == m:
                for tail in complete(remain ^ m, depth-1):
                    yield (ids[m], *tail)

    raw = np.fromiter(chain.from_iterable(complete((1 << count)-1, 5)), dtype=np.int16).reshape(-1, 5)
    active, multiplicity = np.unique(raw, return_counts=True)
    remap = np.full(len(masks), -1, dtype=np.int16)
    remap[active] = np.arange(len(active))
    rows = []
    for i, mask in enumerate(masks):
        members = np.flatnonzero(mask & (1 << np.arange(count)))
        rows.append(dict(batch=remap[i], mask=mask, partitions=0 if remap[i] < 0 else multiplicity[remap[i]],
                         styles=" | ".join(names[members])))
    return pd.DataFrame(rows), remap[raw], inverse


def fixed_screens(model, batch, routine, positive):
    """Evaluate all 47 one-assay policies. No repeat tests on the same beer.

    A beer still available for testing has exactly its routine score. Compute
    all possible first updates at once and reveal only the dispatched entries.
    """
    observed, _, prior, signals = batch
    observed = observed.copy()
    mu, cov = model.means[:, routine], model.cov
    solve = np.linalg.solve(cov[np.ix_(routine, routine)], mu.T)
    weights = softmax(np.log(model.prior)+(observed[:, routine]@solve)
                      -.5*np.sum(mu*solve.T, axis=1), axis=1)
    projection = np.linalg.solve(cov[np.ix_(routine, routine)], cov[np.ix_(routine, ~routine)])
    scale = np.sqrt(cov.diagonal()[~routine]-(cov[np.ix_(routine, ~routine)]*projection).sum(0))
    locations = model.means[:, ~routine]-mu@projection
    shifts = (locations[1:]-locations[0])/scale
    u = (observed[:, ~routine]-observed[:, routine]@projection-locations[0])/scale
    post_signal = np.einsum("ij,ijk->ik", weights[:, 1:],
                            np.exp(shifts*u[:, None, :]-.5*shifts**2))
    returned = post_signal/(post_signal+weights[:, :1])
    returned = np.where(np.isfinite(u), returned, prior[:, None])
    signal = signals[:, ~routine]
    scores = np.broadcast_to(prior[:, None], signal.shape[:2]).copy()
    available = np.ones_like(scores, bool)
    ix = np.arange(scores.shape[1])
    hits = []
    for _ in range(5):
        order = np.sort(scores, axis=0)[::-1]
        c = np.where(scores >= order[9], order[10], order[9])
        signed = (1-c[:, :, None])*signal-((1-scores)*c)[:, :, None]
        flip = np.where(scores >= c, -1., 1.)
        gain = np.maximum(0, signed*flip[:, :, None])@MASS
        selected = np.argsort(-np.where(available, gain, -np.inf), axis=0, kind="stable")[:5]
        available[selected, ix] = False
        scores[selected, ix] = returned[selected, ix]
        review = np.argsort(-scores, axis=0, kind="stable")[:10]
        hits.append(positive[review].sum(0))
    return np.array(hits)


def evaluate(args):
    masks, inverse, routine, fields, x, y, styles = args
    extra = np.flatnonzero(~routine)
    results = []
    compare = {"three": (53, 138, 145), "four": (53, 138, 145, 146),
               "nine": (17, 20, 51, 53, 108, 119, 138, 145, 146)}
    inside = {k: np.isin(fields[extra][TRIPLES], stock).all(1) for k, stock in compare.items()}
    for mask in masks:
        held = mask & (1 << inverse) != 0
        assert held.sum() == 50
        binary, order, robust, _ = training_menu(x[~held], y[~held], routine, styles[~held])
        profile = ratios(levels(*residual_law(binary, routine))).max(1)
        info = dict(unlimited=profile.max(), **{k: profile[t].max() for k, t in inside.items()})
        model = AssayModel(x[~held], y[~held])
        batch = start(model, routine, x[held])
        positive = y[held].max(1) >= 1.5
        fixed = fixed_screens(model, batch, routine, positive)
        hits = {"routine": positive[top(batch[2])].sum()}
        for label, width, seq in [("sequential", 1, None), ("plate", 5, None),
                                  ("local", 5, order), ("robust", 5, robust)]:
            final, _ = run(model, routine, batch, width, seq, width == 5)
            hits[label] = positive[top(final)].sum()
        for j, assay in enumerate(fields[extra]):
            for r in range(5):
                hits[f"field{assay}_{5*r+5}"] = fixed[r, j]
        results.append((hits, info))
    return results


def fit(table, inverse, data, jobs):
    meta, routine, x, y, _, styles = data
    masks = table.loc[table.batch >= 0, "mask"].tolist()
    args = [(masks[i:i+20], inverse, routine, meta.index.to_numpy(), x, y, styles)
            for i in range(0, len(masks), 20)]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for i, group in enumerate(workers.map(evaluate, args)):
            rows.extend(group)
            if i % 10 == 0:
                print(len(rows), "of", len(masks), flush=True)
    hits, info = (pd.DataFrame(block).rename_axis("batch").reset_index() for block in zip(*rows))
    hits.to_csv(RESULTS/"holdout_hits.csv.gz", index=False, lineterminator="\n",
                compression={"method": "gzip", "mtime": 0})
    write(info, "holdout_information")
    return hits.set_index("batch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true", help="Train and dispatch for each extendible batch")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    data = inputs()
    table, splits, inverse = partitions(data[-1])
    print(len(table), "batches,", (table.batch >= 0).sum(), "extendible,", len(splits), "partitions")
    write(table, "style_batches")
    assert len(splits) == 1362350 and table.partitions.sum() == 5*len(splits)
    if args.fit:
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
        fit(table, inverse, data, args.jobs)


if __name__ == "__main__":
    main()
