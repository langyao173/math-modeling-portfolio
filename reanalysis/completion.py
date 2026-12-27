"""How often does a cut through shortage cells overstate the necessary reserve?"""
from fractions import Fraction

import numpy as np
import pandas as pd

from capacity import OUT, scenarios
from dependence import frontier, risk, shared_table


N, M = 277, 128
BUDGET = Fraction(N*M, 10)
LOW = BUDGET/(N*M//10)
HIGH = Fraction(17068, 15405)


def witnesses():
    """Each nested mask is a one-year shortage event with an explicit interval."""
    reached = LOW
    for j, e in [(1, 116), (1, 111), (2, 90), (10, 83), (12, 81)]:
        lo = max(BUDGET/(27*(M-j)+e), (BUDGET-27*M)/e)
        hi = (BUDGET-27*M+N*j)/(250*j+e)
        assert lo <= reached < hi and e*hi < M and 28*hi < N
        # Row levels M-j, e and 0, column levels -k and a strict threshold of zero.
        rows = np.zeros(N, dtype=int)
        rows[:27], rows[27] = M-j, e
        bad = rows[:, None] > np.arange(M)
        f = risk(bad, hi, partial=True)
        d = risk(bad, hi)
        assert f == 27*min(M*hi.denominator, (M-j)*hi.numerator)+e*hi.numerator
        assert d <= BUDGET*hi.denominator < f
        yield dict(excluded_columns=j, extra_cells=e, start=str(lo), end=str(hi),
                   full_at_end=str(Fraction(d, hi.denominator)),
                   partial_at_end=str(Fraction(f, hi.denominator)))
        reached = hi
    assert reached == HIGH


def obstructions():
    """Only one family of residual cuts can bind just above HIGH."""
    possible = set()
    for i in range(1, N):
        for j in range(1, M):
            # A rectangle of i rows and all but j columns.
            if i*M <= j*N:
                continue
            limit = i*M-j*N+HIGH*(N-i)*j
            if limit <= BUDGET and limit < min(i*M, (M-j)*N):
                possible.add((i, j))
    assert possible == {(27, j) for j in range(1, 13)}
    cap = Fraction(N, 250)
    assert 80*cap < BUDGET-27*M
    assert 81*cap < M and (27+81)*cap < N
    assert 26*M+81*cap < 27*M-12*(N-250*HIGH)
    assert 27*M-12*(N-250*HIGH)+81*HIGH == BUDGET


def premiums(exact, shortcut):
    """For these samples the ordered plans agree. Only their expiry points differ."""
    assert len(exact) == len(shortcut)
    previous = Fraction(1)
    for i, (a, b) in enumerate(zip(exact, shortcut)):
        for key in ("pooled", "reserve1", "reserve2", "reserve3", "independent_bad"):
            assert a[key] == b[key]
        start, end = Fraction(b["end"]), Fraction(a["end"])
        assert previous < start <= end
        if start < end:
            assert LOW <= start < end <= HIGH
            higher = shortcut[i+1]
            yield dict(dog_units=a["dog_units"], start=str(start), end=str(end),
                       full=a["pooled"], partial=higher["pooled"],
                       excess=higher["pooled"]-a["pooled"])
        previous = end


if __name__ == "__main__":
    obstructions()
    windows = list(witnesses())
    a, b, *_ = scenarios()
    assert (len(a), len(b)) == (N, M)
    table = pd.read_csv(OUT/"capacity_shared.csv")
    gaps = []
    for d in (1, 2, 4):
        full = table[table.dog_units == d].to_dict("records")
        paths = a[:, None, :]+b[None, :, :]*d
        points = frontier(paths, full[-1]["pooled"], partial=True)
        rows = list(premiums(full, shared_table(points, d)))
        print(d, len(rows), "intervals with excess reserve",
              max((r["excess"] for r in rows), default=0)/1e8, "million units at most")
        gaps.extend(rows)
    for name, data in [("windows", windows), ("excess", gaps)]:
        pd.DataFrame(data).to_csv(OUT/f"capacity_{name}.csv", index=False, lineterminator="\n")
