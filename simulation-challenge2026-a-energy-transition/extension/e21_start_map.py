"""Allow an arbitrary start date in each delay class for a shared opening policy."""
import numpy as np
import pandas as pd

from e20_opening import OPEN, GRID, OUT, LIMIT, COLUMNS, compare, make, settings, delay, evaluate


def main():
    p = settings()
    ids = np.arange(len(OPEN))
    witness = np.full((len(OPEN), 11, 2), -1, dtype=int)
    corners = np.flatnonzero(((GRID[:, 1:] == 0) | (GRID[:, 1:] == 1)).all(axis=1))
    for k in corners:
        cell = int(GRID[k, 0])
        for wait in [0, 1]:
            remaining = ids[witness[:, cell, wait] < 0]
            if len(remaining):
                y = compare(p, GRID[k:k+1], make(wait, remaining))
                witness[remaining[(y > LIMIT).any(axis=1)], cell, wait] = k
    ok = witness < 0
    counts = ok.sum(axis=0)
    # The two consecutive cells force opposite decisions even before optimisation.
    assert counts[5, 1] == counts[6, 0] == 0
    np.savez_compressed(OUT/"e21_corners.npz", first_failure=witness)
    pd.DataFrame(counts, columns=["immediate", "wait"]).to_csv(
        OUT/"e21_starts.csv", index_label="cell", lineterminator="\n")
    evidence = pd.read_csv(OUT/"e20_witnesses.csv").query("start=='conditional'").set_index("id")
    j = int(evidence.index[evidence.selected][0])
    winning = evaluate(GRID, "conditional", j)
    assert (winning <= LIMIT).all()
    limit = winning[:, 7].max()
    print("Best design value", limit, "surviving vectors", int(ok.any(axis=2).all(axis=1).sum()),
          "and policies", int(ok.sum(axis=2).prod(axis=1).sum()), flush=True)

    # To defeat every binary start map for the same vector it suffices
    # to have one cell with an adverse observation for each possible start.
    cuts = []
    for i in ids:
        blocked = np.flatnonzero(~ok[i].any(axis=1))
        k = int(evidence.at[i, "scenario"])
        cell = int(blocked[0]) if len(blocked) else int(GRID[k, 0])
        for wait in (0, 1):
            b = witness[i, cell, wait]
            option = make(wait, [i])
            if b == -1 and wait == delay("conditional", cell):
                b = k
            if b == -1:
                indices = np.flatnonzero(GRID[:, 0] == cell)
                y = compare(p, GRID[indices], option)
                failed = np.flatnonzero((y > LIMIT).any(axis=1))
                b = indices[failed[0] if len(failed) else y[:, 7].argmax()]
            cuts.append((int(i), cell, wait, int(b)))
    src = pd.DataFrame(cuts, columns=["id", "cell", "wait", "scenario"])
    y = np.empty((len(src), len(COLUMNS)))
    for (wait, k), block in src.groupby(["wait", "scenario"]):
        group = make(int(wait), block.id.to_numpy())
        y[block.index] = compare(p, GRID[k:k+1], group)
    src[COLUMNS] = y
    src["violation"] = (y > LIMIT).any(axis=1)
    assert (src.cell.to_numpy() == GRID[src.scenario, 0]).all()
    assert (src.groupby("id").cell.nunique() == 1).all()
    covered = src.violation | (y[:, 7] >= limit-1e-7)
    assert covered.all(), src.loc[~covered, ["id", "cell", "wait", "scenario"]]
    src.to_csv(OUT/"e21_choices.csv", index=False, float_format="%.15g", lineterminator="\n")
    print(len(cuts), "witnesses covering", len(OPEN)*2**11, "policies")


if __name__ == "__main__":
    main()
