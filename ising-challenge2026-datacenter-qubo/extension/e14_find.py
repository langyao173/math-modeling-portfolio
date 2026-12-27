"""Generate candidate prices and job counts for E14 or E16. The proof uses e14_revisions.py.

The search may return a different candidate with another LP implementation.
It writes JSON to stdout and never replaces the checked-in witness.
"""
from argparse import ArgumentParser
import json
import sys

import numpy as np
from scipy.optimize import linprog

from e14_revisions import INF, ORIGIN, SCALE, job_data, network, restricted, step64

THRESHOLD = 35381856
Q = 1_000_000


def oracle(case, terms):
    cap, _, _, _, stages = case
    total = np.zeros(1, np.int64)
    parents = []
    for anchor, parts, lines, ids, coords, idx, proj in stages:
        opt = np.full(len(proj), INF, dtype=np.int64)
        back = np.full(len(proj), -1, dtype=np.int64)
        for left, right, slot in parts:
            opt[slot], back[slot] = step64(total, len(slot), cap-anchor, left, right, ORIGIN, lines)
        extra = terms[np.array(ids, dtype=int), coords].sum(axis=1)
        best = np.full(idx.max()+1, INF, dtype=np.int64)
        np.minimum.at(best, idx, extra)
        assert np.all(opt < INF) and np.all(best < INF)
        total = opt+best[proj]
        parents.append((back, ids, idx, proj, coords, extra))
    x = np.empty(len(terms), dtype=np.int64)
    pos = 0
    for back, ids, idx, proj, coords, extra in reversed(parents):
        avail = np.flatnonzero(idx == proj[pos])
        x[ids] = coords[avail[extra[avail].argmin()]]
        pos = int(back[pos])
        assert pos >= 0
    value = int(total[0])
    return value, x, value-int(terms[np.arange(len(terms)), x].sum())


def prices(cases, sizes, samples, linear):
    """Cutting planes for a bound on edits. First share a price within each group."""
    m = max(sizes)+1
    slot = np.repeat(np.arange(len(sizes)), sizes)
    idx = np.concatenate([np.arange(n) for n in sizes])
    dim = len(sizes) if linear else sum(sizes)
    cuts, seen = [], set()

    def add(j, x, cost):
        if (j, tuple(x)) in seen:
            return False
        seen.add((j, tuple(x)))
        row = np.zeros(dim+4)
        row[:dim] = (2*j-1)*(x if linear else (x[slot] > idx))
        row[dim+j] = (cases[j][3]-cost)/SCALE
        row[dim+2+j] = 1
        cuts.append(row)
        if linear:
            samples[j][tuple(x)] = cost
        return True

    for j, table in enumerate(samples):
        for x, c in list(table.items()):
            add(j, np.asarray(x), c)
    best = -np.inf
    options = dict(dual_feasibility_tolerance=1e-8, primal_feasibility_tolerance=1e-8) if linear else {}
    for k in range(342 if linear else 220):
        lp = linprog(np.r_[np.zeros(dim+2), -1., -1.], A_ub=np.array(cuts), b_ub=np.zeros(len(cuts)),
                     bounds=[(-1., 1.)]*dim+[(1., 1e5)]*2+[(None, None)]*2, method="highs",
                     options=options)
        assert lp.success, lp.message
        point = [round(Q*z) for z in lp.x[:dim+2]]
        value = added = 0
        for j, case in enumerate(cases):
            u = point[dim+j]
            coeff = [(1-2*j)*v*SCALE//u for v in point[:dim]]
            if linear:
                terms = np.array(coeff)[:, None]*np.arange(m)
            else:
                table = np.zeros((len(sizes), m), np.int64)
                table[slot, idx+1] = coeff
                terms = table.cumsum(axis=1)
            z, x, cost = oracle(case, terms)
            value += u*(z-case[3])
            added += add(j, x, cost)
        if value > best:
            best, saved = value, point
        if k % 50 == 0:
            print(dim, k, best/(Q*SCALE), file=sys.stderr, flush=True)
        if not added or -lp.fun-best/(Q*SCALE) < 1e-5:
            break
    return saved


def find_pair(cases, sizes, samples, phi):
    """Alternate searches towards the other schedule and towards the dual prices."""
    z = np.arange(max(sizes)+1)
    # E10 bounds the rounding loss by less than four tenths of a microdollar.
    bounds = [case[3]-400_000_000 for case in cases]

    def feasible(j):
        return np.array([x for x, cost in samples[j].items() if cost <= bounds[j]])

    def nearest(j, x):
        other = feasible(1-j)
        d = np.abs(other-x).sum(axis=1)
        i = d.argmin()
        return int(d[i]), other[i]

    for j in range(2):
        for x in list(samples[1-j])[::6]:
            distance = abs(np.array(x)[:, None]-z)
            a, b = 0, 10**11
            while True:
                _, y, c = oracle(cases[j], b*distance)
                samples[j][tuple(y)] = c
                if c > bounds[j] or b >= 10**14:
                    break
                a, b = b, b*2
            for _ in range(4):
                w = (a+b)//2
                _, y, c = oracle(cases[j], w*distance)
                samples[j][tuple(y)] = c
                if c > bounds[j]:
                    b = w
                else:
                    a = w
    best = sum(sizes)+1
    for x in feasible(0):
        d, y = nearest(0, x)
        if d < best:
            best, witness = d, [x, y]

    candidates = []
    for j in range(2):
        x = feasible(j)
        score = ((x[:, :, None] == z[None, None, :])*phi).sum((1, 2))*(1-2*j)
        ids = np.argpartition(score, min(60, len(score)-1))[:60]
        candidates.append(list(x[ids])+[witness[j]])

    rng = np.random.default_rng(9203)
    for k in range(960):
        j = k % 2
        pool = candidates[1-j]
        target = pool[-1] if k % 4 == 0 else pool[rng.integers(len(pool))]
        mix, noise = rng.uniform(.20, 1), rng.choice([0, .02, .05, .15, .3])
        term = mix*abs(target[:, None]-z)+(1-mix)*(1-2*j)*phi+rng.normal(0, noise, phi.shape)
        a, b = 0, .025
        trial = None
        for _ in range(10):
            rate = (a+b)/2
            _, y, cost = oracle(cases[j], np.rint(rate*SCALE*term).astype(np.int64))
            samples[j][tuple(y)] = cost
            if cost <= bounds[j]:
                a, trial = rate, y
            else:
                b = rate
        if trial is None:
            continue
        d, other = nearest(j, trial)
        if d <= best+2:
            candidates[j].extend([trial, trial])
        if d < best:
            best, witness = d, ([trial, other] if j == 0 else [other, trial])
            print(k, best, file=sys.stderr, flush=True)
    return witness


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--second-cap", type=int, help="Generate only prices for a second cap in ticks")
    args = parser.parse_args()
    _, groups, _, hours = job_data()
    sizes = [int(g["size"]) for g in groups]
    space = network(groups, hours)
    caps = [THRESHOLD-1, THRESHOLD if args.second_cap is None else args.second_cap]
    cases = [restricted(cap, space) for cap in caps]
    samples = []
    for case in cases:
        _, x, cost = oracle(case, np.zeros((len(groups), max(sizes)+1), np.int64))
        samples.append({tuple(x): cost})
    prices(cases, sizes, samples, True)
    dual = prices(cases, sizes, samples, False)
    if args.second_cap is not None:
        print(json.dumps(dict(caps=caps, denominator=Q, multipliers=dual[-2:], prices=dual[:-2])))
        sys.exit()
    table = np.zeros((len(groups), max(sizes)+1))
    table[np.repeat(np.arange(len(groups)), sizes), np.concatenate([np.arange(n) for n in sizes])+1] = (
        np.asarray(dual[:-2])/Q)
    left, right = find_pair(cases, sizes, samples, table.cumsum(axis=1))
    print(json.dumps(dict(threshold=THRESHOLD, denominator=Q, multipliers=dual[-2:],
                          prices=dual[:-2], before=left.tolist(), after=right.tolist()), indent=2))
