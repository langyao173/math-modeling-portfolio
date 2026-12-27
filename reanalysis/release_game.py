"""Move one result ahead of its match day on the frozen two-expert boards."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from batch_game import Batch, OUT, YEARS, board, bracket, stage, terminal
from tournament import STUDY


@lru_cache(maxsize=1)
def suffixes(year):
    """Reuse the unchanged days after a proposed release."""
    _, p, days = board(year)
    batches = [Batch(p[i]) for _, i in days]
    suffix = [None]*len(days)+[terminal()]
    with np.load(OUT/f"minimax_{year}.npz") as saved:
        for j in range(len(days)-1, -1, -1):
            suffix[j], _ = stage(batches[j], suffix[j+1], saved=saved[days[j][0]])
    return p, days, batches, suffix


def release(item):
    year, j, match, tolerance = item
    p, days, batches, suffix = suffixes(year)
    date, group = days[j]
    rest = group[group != match]
    v = suffix[j+1]
    for batch in (Batch(p[rest]), Batch(p[[match]]), *reversed(batches[:j])):
        v, _ = stage(batch, v, tolerance)
    return year, date, j, match, len(group), tolerance, *bracket(v)


def sequential(year):
    _, p, _ = board(year)
    v = terminal()
    for row in p[::-1]:
        v, _ = stage(Batch(row[None, :]), v, 4e-6)
    return year, *bracket(v)


def experiment(year, pool):
    _, _, days = board(year)
    tasks = [(year, j, int(match), 1e-4) for j, (_, group) in enumerate(days)
             if len(group) > 1 for match in (group[:1] if len(group) == 2 else group)]
    results = list(pool.map(release, tasks))
    table = pd.DataFrame(results, columns=["year", "date", "day", "match", "games",
                                           "tolerance", "lower", "upper"])
    for eps in (1e-5, 2e-6):
        overlap = table.index[table.lower <= table.upper.min()]
        if len(overlap) < 2 and table.loc[overlap[0], "tolerance"] <= 1e-5:
            break
        tasks = [(year, int(r.day), int(r.match), eps) for r in table.loc[overlap].itertuples()]
        for i, values in zip(overlap, pool.map(release, tasks), strict=True):
            table.loc[i] = values
    # In a pair, observing either result permits every joint distribution by
    # factorisation. Both orders therefore have exactly the same game value.
    duplicates = table[table.games == 2].copy()
    duplicates["match"] += 1
    table = pd.concat([table, duplicates], ignore_index=True).sort_values("match")
    data = pd.read_csv(STUDY/"data/external/international_results.csv")
    games = data[(data.tournament == "FIFA World Cup") & data.date.str.startswith(str(year))]
    games = games.sort_values("date", kind="stable").reset_index(drop=True)
    table = table.join(games[["date", "home_team", "away_team"]], on="match", rsuffix="_check")
    assert table.date.eq(table.date_check).all()
    table = table.drop(columns="date_check")
    table["contender"] = table.lower <= table.upper.min()
    print(table[table.contender].to_string(index=False), flush=True)
    return table


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        full = [pool.submit(sequential, year) for year in YEARS]
        frames = []
        for year in YEARS:
            frames.append(experiment(year, pool))
            pd.concat(frames).to_csv(OUT/"release.csv", index=False, float_format="%.14g", lineterminator="\n")
        bounds = pd.DataFrame([future.result() for future in full], columns=["year", "lower", "upper"])
        print(bounds.to_string(index=False))
        bounds.to_csv(OUT/"sequential.csv", index=False, float_format="%.14g", lineterminator="\n")
