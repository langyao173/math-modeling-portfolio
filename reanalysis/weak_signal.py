"""A controlled reduction of disagreement at a smooth continuation."""
import numpy as np
import pandas as pd

from batch_game import OUT, YEARS, Batch, board, measure
from early_result import alignment
from future_boards import unknown


def one_date(date, p):
    continuation = unknown(1)
    m = p.mean(axis=1, keepdims=True)
    score = [sum(alignment(a, b) for j, b in enumerate(p) if j != i) for i, a in enumerate(p)]
    for eps in (1., .5, .25, .125, .0625, .03125):
        pairs = m+eps*(p-m)
        hi, lo, _, _, _ = measure(Batch(pairs), continuation, 0.)
        for i, first in enumerate(pairs):
            rest = Batch(np.delete(pairs, i, axis=0))
            # After the first outcome the optimal simultaneous strategy for
            # the remaining games can be chosen separately in each branch.
            shifts = np.log(first[1]/first[0])
            values = np.array([measure(rest, continuation, x)[:2] for x in shifts])
            upper, lower = np.log(first[0] @ np.exp(values))
            yield date, i, eps, eps**2*score[i]/4, lo-upper, hi-lower


def main():
    rows = []
    for year in YEARS:
        _, p, days = board(year)
        for date, group in days:
            if len(group) > 2:
                rows.extend(one_date(date, p[group]))
    df = pd.DataFrame(rows, columns=["date", "position", "epsilon", "quadratic", "lower", "upper"])
    df.to_csv(OUT/"small_disagreements.csv", index=False, float_format="%.14g", lineterminator="\n")
    error = np.maximum(abs(df.lower-df.quadratic), abs(df.upper-df.quadratic))/df.quadratic
    print(error.groupby(df.epsilon).agg(["median", "max"]))


if __name__ == "__main__":
    main()
