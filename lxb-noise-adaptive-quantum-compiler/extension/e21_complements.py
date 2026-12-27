"""A short witness that two useful measurements can have zero individual value."""
import numpy as np
import pandas as pd

from e19_alarms import OUT, catalogue, inspect_cell, reduce_candidates
from e20_permutations import read_box


def main():
    loss = pd.read_csv(OUT/"e19_alarms.csv").set_index(["seed", "family"])
    leaves = pd.read_csv(OUT/"e19_leaves.csv", float_precision="round_trip")
    pairs = leaves.loc[leaves.method == "fixed"].groupby(["seed", "family"])
    rows = []
    for seed, family, data, _ in catalogue():
        entry = loss.loc[(seed, family)]
        if entry["none"]-entry.precise > 1e-8 or entry.precise-entry.fixed <= 1e-8:
            continue
        wires, scores, keep, raw = reduce_candidates(data)
        baseline = raw.min()
        # At one common reading, even the best possible route after that reading
        # faces the original loss on some completion of the remaining coordinates.
        high_mask = mid_mask = 0
        singles = []
        for j, wire in enumerate(wires):
            z = np.moveaxis(scores, j+1, 1).reshape(len(keep), 2, -1)
            a, b = z[:, 0], z[:, 1]
            for t, values in [(0., a), (1., b), (.5, (a+b)/2)]:
                floor = (values.max(0)-values).max(1).min()
                if floor >= baseline-1e-12:
                    singles.append(floor)
                    if t == 1.:
                        high_mask |= 1 << int(wire)
                    if t == .5:
                        mid_mask |= 1 << int(wire)
                    break
        assert len(singles) == len(wires)
        # The existing two-alarm rule is implementable with full information
        # on these two wires. Its value is an upper bound on the two-wire risk.
        used = set()
        risks = []
        for leaf in pairs.get_group((seed, family)).itertuples():
            box = read_box(leaf)
            used.update(box)
            active = {wires.index(k): interval for k, interval in box.items()}
            i, = np.flatnonzero(keep+1 == leaf.rank)
            risks.append(inspect_cell(scores, i, active)[0])
        assert len(used) == 2 and max(risks) < min(singles)-1e-8
        rows.append(dict(seed=seed, family=family, high=high_mask, middle=mid_mask,
                         none=baseline, single_lower=min(singles), first=min(used), second=max(used),
                         pair_upper=max(risks), guaranteed_gain=min(singles)-max(risks)))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"e21_complements.csv", index=False, float_format="%.17g", lineterminator="\n")
    print(len(frame), "pairs,", (frame.middle != 0).sum(), "using an interior reading")
    print(frame.guaranteed_gain.describe().to_string())


if __name__ == "__main__":
    main()
