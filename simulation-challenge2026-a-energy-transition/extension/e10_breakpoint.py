"""How far beyond a quarter's delay can one common priority still improve every case?"""
from itertools import product

import pandas as pd

from e9_scenario_cuts import OUT, AXES, SETTINGS, FIELDS, TOL, evaluator, menu


def main():
    witnesses = pd.read_csv(OUT/"e9_witnesses.csv")
    assert list(witnesses[SETTINGS].itertuples(index=False, name=None)) == menu()
    lags = pd.read_csv(OUT/"e7_choices.csv").query("scenario=='policy'").set_index("cell")
    difference, runs = evaluator(lags.representative)
    strict = ((witnesses[FIELDS[:3]] <= TOL).all(axis=1) & (witnesses.cumulative_net_mt < 0))
    active = set(witnesses.loc[strict, SETTINGS].itertuples(index=False, name=None))
    levels = [0., 1.] + [i/16 for i in range(1,16)]
    rows = []
    # All previous failures remain failures. A survivor must pass the full
    # original grid as well as each newly appended delay cell.
    for cell in [3, 0, 1, 2, *lags.index[4:]]:
        for w,v in product(levels, repeat=2):
            case = cell,w,v
            for a in sorted(active):
                y = difference(a, case)
                if (y[:3] > TOL).any() or y[-1] >= 0:
                    rows.append(dict(zip(SETTINGS+AXES+FIELDS, (*a, *case, *y))))
                    active.remove(a)
            if not active:
                break
        print(cell, len(active), len(runs), flush=True)
        if not active:
            break
    assert not active and len(rows)==strict.sum()
    print("first failing prefix ends at", lags.at[max(r["cell"] for r in rows),"upper"])
    pd.DataFrame(rows).to_csv(OUT/"e10_exclusions.csv", index=False, float_format="%.15g", lineterminator="\n")


if __name__ == "__main__":
    main()
