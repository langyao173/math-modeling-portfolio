"""Exact averaging over readout permutations by conditional symmetric moments."""
import json
from math import comb

import numpy as np
import pandas as pd

from e19_alarms import OUT, catalogue, inspect_cell, reduce_candidates


def moments(z):
    """Condition on two different ordered locations in a random permutation."""
    n = len(z)
    m = np.zeros((n, n, n+1))
    for i, j in zip(*np.triu_indices(n, 1)):
        a = m[i, j]
        a[0] = 1.
        for y in np.delete(z, [i, j]):
            a[1:] += y*a[:-1]
        a[:n-1] /= [comb(n-2, k) for k in range(n-1)]
        m[j, i] = a
    first = np.zeros_like(m)
    first[:, :, 1:] = z[:, None, None]*m[:, :, :-1]
    both = np.zeros_like(m)
    both[:, :, 1:] = z[None, :, None]*first[:, :, :-1]
    return m, first-m, both-first-first.transpose(1, 0, 2)+m


def coefficients(data, n):
    """Sum monomial coefficients by degree, then by one or two marked wires."""
    total = np.zeros((n+1, len(data)))
    marked = np.zeros((n, n+1, len(data)))
    paired = np.zeros((n, n, n+1, len(data)))
    for i, (wires, table) in enumerate(data):
        coeff = table.copy()
        for axis in range(len(wires)):
            v = np.moveaxis(coeff, axis, 0)
            v[1] -= v[0]
        terms = np.indices(coeff.shape).reshape(len(wires), -1).T
        degree = terms.sum(1)
        rows = np.zeros((coeff.size, n))
        rows[:, wires] = terms
        for k in range(len(wires)+1):
            active = rows[degree == k]
            weights = coeff.ravel()[degree == k]
            total[k, i] = weights.sum()
            marked[:, k, i] = weights@active
            paired[:, :, k, i] = active.T@(weights[:, None]*active)
    return total, marked, paired


def joint(data, z, kernels):
    """Entry r,s,x,y,i includes the probability of the two observed labels."""
    n = len(z)
    base, single, double = kernels
    total, marked, paired = coefficients(data, n)
    const = np.einsum("xyk,ki->xyi", base, total, optimize=True)
    add = np.einsum("xyk,rki->rxyi", single, marked, optimize=True)
    out = np.einsum("xyk,rski->rsxyi", double, paired, optimize=True)
    out += const[None, None]
    out += add[:, None]
    out += add.transpose(0, 2, 1, 3)[None, :]
    out /= n*(n-1)
    # Reading the same wire twice reveals the same permutation label.
    for r in range(n):
        marginal = out[r, (r+1) % n].sum(axis=1)
        idx = np.arange(n)
        out[r, r] = 0.
        out[r, r, idx, idx] = marginal
    sums = out.sum(axis=(2, 3))
    assert abs(sums-sums[0, 0]).max() < 1e-11 and out.min() > -1e-11
    return out


def choice(values):
    """Break numerical ties by the first index or index tuple."""
    return np.unravel_index(np.round(values, 13).argmax(), values.shape)


def best_trees(cube, z, per_wire=None):
    """Optimise both thresholds, with a branch-specific second threshold."""
    n = len(z)
    idx = np.arange(n)
    # Discrete readings within a tie cannot be told apart.
    cuts = np.r_[0, np.flatnonzero(np.diff(z) > 0)+1, n]
    limits = np.r_[0., (z[cuts[1:-1]-1]+z[cuts[1:-1]])/2, 1.]
    ranges = list(zip(limits[:-1], limits[1:]))
    cdf = np.pad(cube.cumsum(2).cumsum(3), ((0, 0), (0, 0), (1, 0), (1, 0), (0, 0)))
    grid = cdf[:, :, cuts, :, :][:, :, :, cuts, :]
    low = grid[:, :, 1:-1]
    high = grid[:, :, -1:]-low
    gain = []
    for side in (low, high):
        before = side[:, :, :, 1:-1]
        after = side[:, :, :, -1:]-before
        gain.append(before.max(-1)+after.max(-1))
    small, large = gain
    fixed = small.max(-1)+large.max(-1)
    adaptive = small.max((1, 3))+large.max((1, 3))
    split = low[:, 0, :, -1].max(-1)+high[:, 0, :, -1].max(-1)
    exact = np.diff(grid[:, 0, :, -1], axis=1).max(-1).sum(-1)

    if per_wire is not None:
        for r in range(n):
            per_wire.append(dict(wire=r, binary=split[r].max(), precise=exact[r]))
    r, = choice(exact)
    yield "precise", exact[r], [{r: interval} for interval in ranges]
    yield "none", grid[0, 0, -1, -1].max(), [{}]
    r, u = choice(split)
    t = limits[u+1]
    yield "one", split[r, u], [{r: (0., t)}, {r: (t, 1.)}]
    for name in ("repeat", "fixed", "adaptive"):
        if name == "repeat":
            r, u = choice(fixed[idx, idx])
            s = r
        elif name == "fixed":
            r, s, u = choice(fixed)
        else:
            r, u = choice(adaptive)
        cut = limits[u+1]
        cells = []
        for branch, data in zip([(0., cut), (cut, 1.)], gain):
            if name == "adaptive":
                s, v = choice(data[r, :, u])
            else:
                v, = choice(data[r, s, u])
            t = limits[v+1]
            for a, b in ((0., t), (t, 1.)):
                if r == s:
                    a, b = max(a, branch[0]), min(b, branch[1])
                    if a < b:
                        cells.append({r: (a, b)})
                else:
                    cells.append({r: branch, s: (a, b)})
        yield name, adaptive[r, u] if name == "adaptive" else fixed[r, s, u], cells


def integrate(cube, z, box):
    """Lower endpoints are included. The rightmost bin includes one."""
    (r, (a, b)), (s, (c, d)) = list(box.items())+[(0, (0., 1.))]*(2-len(box))
    ix = (z >= a) & ((z < b) | (b == 1.))
    iy = (z >= c) & ((z < d) | (d == 1.))
    return cube[r, s][ix][:, iy].sum((0, 1))


def read_box(row):
    return {int(w): (lo, hi) for w, lo, hi in [(row.wire1, row.lo1, row.hi1),
                                                (row.wire2, row.lo2, row.hi2)] if pd.notna(w)}


def evaluate_prior(data, z, kernels, decisions, info):
    wires, scores, keep, _ = reduce_candidates(data)
    cube = joint([data[i] for i in keep], z, kernels)
    local = {int(index)+1: i for i, index in enumerate(keep)}
    leaves, summary, per_wire = [], [], []
    for label, expected, cells in best_trees(cube, z, per_wire):
        mean, worst = 0., 0.
        for leaf, box in enumerate(cells):
            pay = integrate(cube, z, box)
            # Zero-mass cells and exact ties admit a secondary robust choice.
            active = {wires.index(w): x for w, x in box.items() if w in wires}
            options = np.flatnonzero(pay >= pay.max()-1e-13)
            regret, i = min((inspect_cell(scores, j, active)[0], j) for j in options)
            fields = {}
            for k, (w, (lo, hi)) in enumerate(box.items(), 1):
                fields.update({f"wire{k}": w, f"lo{k}": lo, f"hi{k}": hi})
            mean += pay[i]
            worst = max(worst, regret)
            leaves.append(dict(**info, method=label, leaf=leaf, rank=keep[i]+1,
                               contribution=pay[i], worst=regret, **fields))
        assert abs(mean-expected) < 1e-10
        held = decisions.loc[decisions.method == label]
        robust_mean = sum(integrate(cube, z, read_box(row))[local[row.rank]] for row in held.itertuples())
        robust_worst = held.worst.max()
        assert robust_mean <= mean+1e-10
        # For an exact reading, the histogram rule extends each observed value
        # to its nearest-value bin. A continuous rule may use narrower intervals.
        assert worst >= robust_worst-1e-8
        summary.append(dict(**info, method=label, mean=mean, robust_mean=robust_mean,
                            worst=worst, robust_worst=robust_worst))
    return summary, leaves, [dict(**info, **item) for item in per_wire]


def main():
    snapshot = OUT.parents[1]/"backends/medium/medium_snapshot_a.json"
    raw = np.sort(list(json.loads(snapshot.read_text())["readout_error"].values()))
    z = (raw-raw.min())/(raw.max()-raw.min())
    kernels = moments(z)
    locked = pd.read_csv(OUT/"e19_leaves.csv", float_precision="round_trip").groupby(["seed", "family"])
    rows, leaves, per_wire = [], [], []
    for seed, family, data, _ in catalogue():
        values, plans, resolutions = evaluate_prior(data, z, kernels, locked.get_group((seed, family)),
                                       dict(seed=seed, family=family))
        rows.extend(values)
        per_wire.extend(resolutions)
        leaves.extend(plans)
        if family.endswith("toffoli_n3"):
            print(seed, "programs", len(rows)//6, flush=True)
    for name, table in [("permutations", rows), ("leaves", leaves), ("resolution", per_wire)]:
        pd.DataFrame(table).to_csv(OUT/f"e20_{name}.csv", index=False,
                                   float_format="%.17g", lineterminator="\n")
    print(pd.DataFrame(rows).groupby("method")[["mean", "robust_mean", "worst", "robust_worst"]]
          .mean().round(8).to_string())


if __name__ == "__main__":
    main()
