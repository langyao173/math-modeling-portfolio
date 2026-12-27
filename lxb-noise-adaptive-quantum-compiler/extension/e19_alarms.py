"""Choose two readout alarms before selecting one route from a frozen pool."""
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

OUT = Path(__file__).resolve().parents[1]/"results/extension"
GRID = 2**34


def reduce_candidates(data):
    def expand(ids):
        sensors = sorted(set().union(*(set(data[i][0]) for i in ids)))
        dim = len(sensors)
        block = np.empty((len(ids),)+(2,)*dim)
        for dst, i in enumerate(ids):
            w, z, *_ = data[i]
            block[dst] = z.reshape(tuple(2 if s in w else 1 for s in sensors))
        return sensors, block

    wires, scores = expand(list(range(len(data))))
    tab = scores.reshape(len(scores), -1)
    losses = (tab.max(0)-tab).max(1)
    keep = []
    # Pairwise dominance at the vertices extends to the entire box.
    for i, row in enumerate(tab):
        dominated = np.all(tab >= row, axis=1)
        if np.any(dominated & ((np.arange(len(tab)) < i) | np.any(tab > row, axis=1))):
            continue
        keep.append(i)
    wires, scores = expand(keep)
    return wires, scores, np.array(keep), losses


def envelope(z):
    # Keep only inequalities not dominated at every endpoint.
    idx = np.unique(z.argmax(1))
    keep = np.ones(z.shape[1], dtype=bool)
    for j in idx:
        keep &= (z > z[:, j:j+1]).any(axis=0)
    a = z[:, idx]
    rest = np.unique(z[:, keep], axis=1)
    # Additional dominators can be found in decreasing sum order.
    rest = rest[:, np.argsort(-rest.sum(axis=0))]
    for row in rest.T:
        if not np.any((a >= row[:,None]).all(axis=0)):
            a = np.column_stack((a, row))
    return a.T


def constraints(scores, axes):
    m = len(axes)
    vals = np.moveaxis(scores, [j+1 for j in axes], list(range(1, m+1)))
    n = len(vals)
    vals = np.ascontiguousarray(vals).reshape(n, 2**m, -1)
    out = []
    for ref in vals:
        diff = (vals-ref).transpose(1, 0, 2).reshape(2**m, -1)
        out.append(envelope(diff))
    return out


def faces(scores):
    """Upper envelopes of the regret for one or two observed coordinates."""
    n, m = len(scores), scores.ndim-1
    groups = {}
    for j in range(m):
        groups[j, j] = [v[:, [0, 1, 0, 1]] for v in constraints(scores, (j,))]
    for j, k in combinations(range(m), 2):
        group = constraints(scores, (j, k))
        groups[j, k] = group
        groups[k, j] = [v[:, [0, 2, 1, 3]] for v in group]
    bounds = np.empty((m, m, n+1), dtype=np.int64)
    pieces = []
    pos = 0
    for j, k in product(range(m), repeat=2):
        bounds[j, k, 0] = pos
        for i, block in enumerate(groups[j, k]):
            pieces.append(block)
            pos += len(block)
            bounds[j, k, i+1] = pos
    return np.ascontiguousarray(np.vstack(pieces)), bounds


@njit
def safe(lines, ptr, i, risk, reverse, width):
    """Safe second-coordinate interval for choice i on the first-coordinate strip."""
    lo, hi = 0., 1.
    for k in range(ptr[i], ptr[i+1]):
        a, b, c, d = lines[k]
        if reverse:
            a, b, c, d = c, d, a, b
        # A bilinear inequality only needs the two ends of the strip.
        for u, v in ((a, b), (a+(c-a)*width, b+(d-b)*width)):
            if u > risk:
                if v > risk:
                    return 2., -1.
                lo = max(lo, (u-risk)/(u-v))
            elif v > risk:
                hi = min(hi, (risk-u)/(v-u))
    return lo, hi


@njit
def split(lines, ptr, risk, reverse, width):
    """Cover the second coordinate with one prefix and one suffix."""
    right, left, first, last = -1., 2., -1, -1
    for i in range(len(ptr)-1):
        lo, hi = safe(lines, ptr, i, risk, reverse, width)
        if lo == 0. and hi > right:
            right, first = hi, i
        if hi == 1. and lo < left:
            left, last = lo, i
    return right >= left, (right+left)/2, first, last


@njit
def strip(lines, ptr, risk, reverse):
    """Longest end strip admitting one further threshold on a different wire."""
    if not split(lines, ptr, risk, reverse, 0.)[0]:
        return -1
    if split(lines, ptr, risk, reverse, 1.)[0]:
        return GRID
    lo, hi = 0, GRID
    while hi-lo > 1:
        mid = (lo+hi)//2
        if split(lines, ptr, risk, reverse, mid/GRID)[0]:
            lo = mid
        else:
            hi = mid
    return lo


@njit
def cover(lines, ptr, risk, reverse, count):
    """Greedy reconstruction of a one-dimensional interval cover."""
    end = 0.
    cuts = np.zeros(count)
    choices = np.full(count, -1, dtype=np.int64)
    for s in range(count):
        far = -1.
        for i in range(len(ptr)-1):
            lo, hi = safe(lines, ptr, i, risk, False, 0.)
            if reverse:
                lo, hi = 1-hi, 1-lo
            if lo <= end and hi > far:
                far, choices[s] = hi, i
        if far < 0.:
            return -1., cuts, choices
        cuts[s] = far
        end = far
        if end >= 1.:
            break
    return end, cuts, choices


@njit
def one_wire(lines, bounds, bins):
    lo, hi = -1, GRID
    chosen = 0
    while hi-lo > 1:
        mid = (lo+hi)//2
        for r in range(len(bounds)):
            if cover(lines, bounds[r, r], mid/GRID, False, bins)[0] >= 1.:
                hi, chosen = mid, r
                break
        else:
            lo = mid
    _, cuts, ids = cover(lines, bounds[chosen, chosen], hi/GRID, False, bins)
    return hi/GRID, chosen, cuts, ids


@njit
def widths(lines, bounds, risk, r, q):
    if r == q:
        a = cover(lines, bounds[r, r], risk, False, 2)[0]
        b = cover(lines, bounds[r, r], risk, True, 2)[0]
        return int(np.floor(GRID*a)), int(np.floor(GRID*b))
    return strip(lines, bounds[r, q], risk, False), strip(lines, bounds[r, q], risk, True)


@njit
def possible(lines, bounds, risk, adaptive):
    for r in range(len(bounds)):
        lmax, hmax, lwire, hwire = -1, -1, -1, -1
        for q in range(len(bounds)):
            left, right = widths(lines, bounds, risk, r, q)
            if left+right >= GRID:
                return r, q, q, (left+GRID-right)//2
            if adaptive:
                if left > lmax:
                    lmax, lwire = left, q
                if right > hmax:
                    hmax, hwire = right, q
                if lmax+hmax >= GRID:
                    return r, lwire, hwire, (lmax+GRID-hmax)//2
    return -1, -1, -1, -1


@njit
def two_alarms(lines, bounds, adaptive):
    """For fixed locations the second threshold may still depend on the first bit."""
    lo, hi = -1, GRID
    while hi-lo > 1:
        mid = (lo+hi)//2
        if possible(lines, bounds, mid/GRID, adaptive)[0] >= 0:
            hi = mid
        else:
            lo = mid
    return hi/GRID, possible(lines, bounds, hi/GRID, adaptive)


def one_list(lines, bounds, bins):
    value, r, ends, ids = one_wire(lines, bounds, bins)
    cells = []
    left = 0.
    for right, i in zip(ends, ids):
        if left == 1.:
            break
        cells.append((i, {r: (left, right)}))
        left = right
    assert left == 1.
    return value, cells


def tree(lines, bounds, adaptive):
    risk, (r, a, b, cut) = two_alarms(lines, bounds, adaptive)
    cells = []
    for reverse, q in enumerate((a, b)):
        width = 1-cut/GRID if reverse else cut/GRID
        if width == 0.:
            continue
        if q == r:
            far, ends, choices = cover(lines, bounds[r, r], risk, reverse, 2)
            assert far >= width
            start = 0.
            for i, end in zip(choices, ends):
                stop = min(end, width)
                if stop > start:
                    limits = (1-stop, 1-start) if reverse else (start, stop)
                    cells.append((i, {r: limits}))
                if stop == width:
                    break
                start = stop
        else:
            ok, t, i, j = split(lines, bounds[r, q], risk, reverse, width)
            assert ok
            branch = (1-width, 1.) if reverse else (0., width)
            if t > 0.:
                cells.append((i, {r: branch, q: (0., t)}))
            if t < 1.:
                cells.append((j, {r: branch, q: (t, 1.)}))
    return risk, cells


def inspect_cell(scores, i, box):
    """Price an entire leaf independently of the compressed envelopes."""
    z = scores.copy()
    for axis, (lo, hi) in box.items():
        v = np.moveaxis(z, axis+1, 0)
        start, change = v[0].copy(), v[1]-v[0]
        v[0], v[1] = start+lo*change, start+hi*change
    diff = z-z[i]
    choice, *bits = np.unravel_index(np.argmax(diff), z.shape)
    return np.max(diff), choice, bits


def catalogue():
    meta = pd.read_csv(OUT/"e18_roster.csv")
    for first in range(1345, 1369, 4):
        with np.load(OUT/f"e18_{first}.npz") as block:
            part = meta[meta.seed.between(first, first+3)]
            for (seed, name), rows in part.groupby(["seed", "family"], sort=False):
                key = f"{seed}_{name}"
                data = list(zip(block[key+"_wires"], block[key+"_corners"]))
                assert len(rows) == len(data)
                yield int(seed), name, data, rows.nominal.to_numpy()


def report(wires, scores, keep, risk, cells, method, key, policies, leaves):
    start = len(leaves)
    volume = 0.
    for leaf, (i, box) in enumerate(cells):
        loss, other, bits = inspect_cell(scores, i, box)
        volume += np.prod([b-a for a, b in box.values()])
        fields = {}
        for j, (q, (a, b)) in enumerate(box.items(), 1):
            fields.update({f"wire{j}": int(wires[q]), f"lo{j}": a, f"hi{j}": b})
        witness = sum(int(bit) << int(w) for bit, w in zip(bits, wires))
        leaves.append(dict(**key, method=method, leaf=leaf, rank=keep[i]+1,
                           challenger=keep[other]+1, corner=witness, worst=loss, **fields))
    worst = max(t["worst"] for t in leaves[start:])
    assert abs(volume-1) < 1e-12 and abs(worst-risk) < 1e-8, (key, method, worst, risk)
    policies.append(dict(**key, method=method, bound=risk, worst=worst, leaves=len(cells)))
    return worst


def resolution(lines, bounds, sensors, key):
    """Check whether higher precision helps on each individual active wire."""
    count = bounds.shape[-1]-1
    for r, wire in enumerate(sensors):
        single = bounds[r:r+1, r:r+1].copy()
        binary, _, _, _ = one_wire(lines, single, 2)
        precise, _, _, _ = one_wire(lines, single, count)
        interior = 0
        ptr = single[0, 0]
        for i in range(count):
            ends = lines[ptr[i]:ptr[i+1], :2]
            slope = ends[:, 1]-ends[:, 0]
            # Directional derivatives of the maximum of affine functions.
            first = slope[ends[:, 0] == ends[:, 0].max()].max()
            last = slope[ends[:, 1] == ends[:, 1].max()].min()
            interior += int(first < -1e-12 and last > 1e-12)
        assert precise <= binary+1e-8
        assert interior or binary <= precise+1e-8
        yield dict(**key, wire=wire, actions=count, interior=interior,
                   binary=binary, precise=precise)


def main():
    policies, leaves, summary, per_wire = [], [], [], []
    for seed, family, data, nominal in catalogue():
        wires, scores, keep, raw = reduce_candidates(data)
        lines, bounds = faces(scores)
        key = dict(seed=seed, family=family)
        per_wire.extend(resolution(lines, bounds, wires, key))
        choice = int(np.argmin(raw[keep]))
        values = {}
        for method, (risk, cells) in [
            ("none", (raw[keep[choice]], [(choice, {})])),
            ("one", one_list(lines, bounds, 2)),
            ("repeat", one_list(lines, bounds, 4)),
            ("precise", one_list(lines, bounds, len(scores))),
            ("fixed", tree(lines, bounds, False)),
            ("adaptive", tree(lines, bounds, True)),
        ]:
            values[method] = report(wires, scores, keep, risk, cells, method, key, policies, leaves)
        assert np.all(np.diff([values[s] for s in ("none", "one", "repeat", "precise")]) <= 1e-8)
        assert np.all(np.diff([values[s] for s in ("repeat", "fixed", "adaptive")]) <= 1e-8)
        summary.append(dict(**key, size=len(data), retained=len(keep), wires=len(wires),
                            proxy=raw[0], stale=raw[nominal.argmax()], **values))
        if family.endswith("toffoli_n3"):
            print(seed, "programs", len(summary), flush=True)
    for name, rows in [("alarms", summary), ("policies", policies), ("leaves", leaves),
                       ("resolution", per_wire)]:
        pd.DataFrame(rows).to_csv(OUT/f"e19_{name}.csv", index=False,
                                  float_format="%.17g", lineterminator="\n")
    print(pd.DataFrame(summary).mean(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
