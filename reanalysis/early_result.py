"""A local approximation to the value of observing one result first."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from batch_game import Batch, OUT, YEARS, board, bracket, stage, terminal


def alignment(p, q):
    """Comonotone covariance of the two matches' local likelihood ratios."""
    def marginals(forecasts):
        mix = forecasts.mean(axis=0)
        score = (forecasts[1]-forecasts[0])/mix
        order = np.argsort(score)
        return score[order], mix[order].cumsum()[:2]
    z, v = marginals(p)
    w, u = marginals(q)
    cuts = np.r_[0., np.sort(np.r_[v, u]), 1.]
    t = .5*(cuts[:-1]+cuts[1:])
    return np.diff(cuts) @ (z[np.searchsorted(v, t)]*w[np.searchsorted(u, t)])


def refine(item):
    """Refine only candidates whose original bounds overlap the date's best."""
    year, j, options = item
    _, p, days = board(year)
    batches = [Batch(p[ix]) for _, ix in days]
    eps = {2018: 1.e-6, 2022: 1.e-7, 2026: 2.e-6}[year]
    suffix = terminal()
    for batch in reversed(batches[j+1:]):
        suffix, _ = stage(batch, suffix, eps)
    date, group = days[j]
    results = []
    for match in options:
        v = suffix
        rest = group[group != match]
        for batch in (Batch(p[rest]), Batch(p[[match]]), *reversed(batches[:j])):
            v, _ = stage(batch, v, eps)
        results.append((year, match, eps, *bracket(v)))
    print(date, [(m, round(a, 8), round(b, 8)) for _, m, _, a, b in results], flush=True)
    return results


def study():
    table = pd.read_csv(OUT/"release.csv")
    data = table[table.games > 2].copy()
    jobs = []
    for (year, date), sub in data.groupby(["year", "date"]):
        options = sub.loc[sub.lower <= sub.upper.min(), "match"].tolist()
        if len(options) > 1:
            jobs.append((year, int(sub.day.iloc[0]), options))

    with ProcessPoolExecutor(max_workers=6) as pool:
        for result in pool.map(refine, jobs):
            for year, match, eps, lo, hi in result:
                key = data.year.eq(year) & data.match.eq(match)
                data.loc[key, ["tolerance", "lower", "upper"]] = eps, lo, hi
    for year in YEARS:
        _, p, days = board(year)
        for date, group in days:
            if len(group) < 3:
                continue
            for i in group:
                key = data.year.eq(year) & data.match.eq(i)
                data.loc[key, "tv"] = .5*np.abs(p[i, 1]-p[i, 0]).sum()
                data.loc[key, "covariance"] = sum(alignment(p[i], p[j]) for j in group if i != j)
    dates = data.groupby("date")
    data["optimal"] = data.lower <= dates.upper.transform("min")
    data["largest_tv"] = data.tv == dates.tv.transform("max")
    data["largest_covariance"] = data.covariance == dates.covariance.transform("max")
    print(data[data.optimal].groupby("year")[["largest_tv", "largest_covariance"]].sum())
    data.to_csv(OUT/"within_day.csv", index=False, float_format="%.14g", lineterminator="\n")


if __name__ == "__main__":
    study()
