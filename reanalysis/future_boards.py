"""Sharp continuation when tomorrow's expert triples can be arbitrary.

Today's boards and future batch sizes are known. No future forecast or
outcome enters the current update. The fully fixed board is a separate game.
"""
import numpy as np
import pandas as pd

from batch_game import Batch, OUT, YEARS, board, measure, terminal


def unknown(m):
    if not m:
        return terminal()
    def bound(x):
        return m*np.logaddexp(0., x/m)
    def lower(x):
        return bound(x), np.exp(-np.logaddexp(0., -x/m))
    return lower, bound


def rolling(year):
    games, forecasts, days = board(year)
    remaining = [len(ix) for _, ix in days]+[0]
    guarantee = max(remaining)*np.log(2.)
    x = regret0 = 0.
    rows, predictions = [], []
    for j, (date, ix) in enumerate(days):
        future = max(remaining[j+1:])
        batch = Batch(forecasts[ix])
        _, lo, _, hi, q = measure(batch, unknown(future), x)
        # Check the simultaneous bound against all possible outcomes today.
        lower, upper = regret0+lo, regret0+hi
        assert upper <= guarantee+1e-8 and -1e-10 <= upper-lower <= 1e-6
        guarantee = upper
        for i, triple in zip(ix, q):
            predictions.append((year, date, i, *triple))
        y = games.y.to_numpy()[ix]
        x += np.log(forecasts[ix, 1, y]/forecasts[ix, 0, y]).sum()
        regret0 += np.log(forecasts[ix, 0, y]/q[np.arange(len(q)), y]).sum()
        close = regret0+unknown(future)[1](x)
        assert close <= upper+1e-8
        rows.append((year, date, len(ix), future, lower, upper, close, regret0+max(0., x)))
        guarantee = close
    return rows, predictions


if __name__ == "__main__":
    totals, guesses = [], []
    for year in YEARS:
        rows, predictions = rolling(year)
        totals.extend(rows)
        guesses.extend(predictions)
    dates = pd.DataFrame(totals, columns=["year", "date", "matches", "remaining_max", "lower",
                                         "upper", "after_result", "regret"])
    probs = pd.DataFrame(guesses, columns=["year", "date", "match", "home", "draw", "away"])
    for label, values in [("continuation", dates), ("realtime", probs)]:
        values.to_csv(OUT/f"minimax_{label}.csv", index=False, float_format="%.14g", lineterminator="\n")
    print(dates.groupby("year").agg(opening=("upper", "first"), last=("upper", "last"),
                                    regret=("regret", "last"), maximum=("regret", "max")))
