"""Minimum job revisions for a one-tick capacity change at 35.381856 kW.

Compare all schedules within a cent of the optimum at their respective limits.
The E10 integer tariff minorant is used only to rule out pairs. Upper witnesses
are evaluated on the original rational tariff. See transfers.md for the proof.
"""
from collections import defaultdict
from csv import DictWriter
from fractions import Fraction as F
from itertools import product
import json
from math import floor

import numpy as np

from e10_capacity_menu import INF, SCALE, layers, solve, step64, transfers
from e11_quote import CENT, OUT, job_data, recover

ORIGIN = np.zeros((1, 2), dtype=np.int64)


def reverse_step(values, size, limit, left, right, blocks, lines):
    """The transposed update has the same tariff since (-y)-(-x) = x-y."""
    x, y = right[::-1].copy(), left[::-1].copy()
    x[:, 0] *= -1
    y[:, 0] *= -1
    return step64(values, size, limit, x, y, blocks[:, ::-1].copy(), lines)[0]


def viable(cap, limit, stages):
    prefix = [np.zeros(1, dtype=np.int64)]
    for anchor, size, _, _, data in stages:
        prefix.append(step64(prefix[-1], size, cap-anchor, *data)[0])
    suffix = [np.zeros(1, dtype=np.int64)]
    for h in range(len(stages)-1, -1, -1):
        anchor, _, _, _, data = stages[h]
        suffix.append(reverse_step(suffix[-1], len(prefix[h]), cap-anchor, *data))
    suffix.reverse()
    assert prefix[-1][0] == suffix[0][0] and int(prefix[-1][0]) <= limit
    for f, b in zip(prefix, suffix):
        idx = np.flatnonzero((f != INF) & (b != INF))
        yield idx[f[idx]+b[idx] <= limit]


def assignments(groups, arcs, stage):
    """Retain every group decomposition of each flow at its first endpoint."""
    _, size, step, edges, _ = stage
    pairs = [tuple(sorted((g["origin"], g["destination"]))) for g in groups]
    ids = [j for j, e in enumerate(pairs) if e in edges]
    coords = np.array(list(product(*(range(groups[j]["size"]+1) for j in ids))), dtype=np.int64)
    index = np.zeros(len(coords), dtype=np.int64)
    for e in edges:
        rank = {flow: i for i, (flow, _) in enumerate(arcs[e])}
        weights = [groups[j]["power_ticks"]*(1 if groups[j]["origin"] == e[0] else -1)
                   if pairs[j] == e else 0 for j in ids]
        index += step[e]*np.array([rank[v] for v in coords @ weights])
    # Through edges occupy the low digits of E8's mixed-radix state index.
    stride = min((step[e] for e in edges), default=size)
    return ids, coords, index, stride


def compact(allowed, size):
    index = np.full(size, -1, dtype=np.int64)
    index[allowed] = np.arange(len(allowed))
    return index


def small_stage(stage, before, after, net, old_size):
    anchor, size, _, _, (left, right, blocks, lines) = stage
    a, b = compact(before, old_size), compact(after, size)
    parts = []
    for src, dst in blocks:
        ix, iy = a[src+left[:, 1]], b[dst+right[:, 1]]
        if (ix >= 0).any() and (iy >= 0).any():
            old = np.column_stack((left[:, 0], ix))[ix >= 0]
            new = np.column_stack((right[:, 0], iy))[iy >= 0]
            local = np.column_stack((new[:, 0], np.arange(len(new), dtype=np.int64)))
            parts.append((old, local, new[:, 1]))
    ids, coords, index, stride = net
    flows, project = np.unique((after//stride)*stride, return_inverse=True)
    key = compact(flows, size)[index]
    keep = key >= 0
    assert len(set(key[keep])) == len(flows)
    return anchor, parts, lines, ids, coords[keep], key[keep], project


def network(groups, hours):
    integer = [{k: int(v) for k, v in r.items()} for r in groups]
    arcs, pairs = transfers(integer)
    stages, error = layers(hours, arcs)
    nets = [assignments(integer, arcs, s) for s in stages]
    assert sorted(j for ids, *_ in nets for j in ids) == list(range(len(groups)))
    # E10's internal 64-bit bound plus at most one dollar per alternative.
    high = sum(g["size"] for g in integer)*SCALE
    for _, _, _, _, (left, right, _, lines) in stages:
        span = int(max(abs(left[:, 0])) + max(abs(right[:, 0])))
        high += max(abs(int(m))*span+abs(int(c)) for _, _, m, c in lines)
    assert high+2*SCALE < INF  # E16 can also price two group violations.
    return stages, hours, arcs, pairs, error, nets


def restricted(cap, space):
    stages, hours, arcs, pairs, error, nets = space
    low, upper, _, _ = solve(cap, stages, hours, arcs, pairs, error)
    limit = floor((upper+CENT)*SCALE)
    active = list(viable(cap, limit, stages))
    narrow = [small_stage(s, active[i], active[i+1], nets[i], stages[i-1][1] if i else 1)
              for i, s in enumerate(stages)]
    return cap, low, upper, limit, narrow


def prepare(groups, hours, threshold):
    space = network(groups, hours)
    for cap in (threshold-1, threshold):
        yield restricted(cap, space)


def passes(cap, stages, terms):
    """Minima before and after each state, including any separable group charges."""
    prefix = [np.array([0], np.int64)]
    additions = []
    for anchor, parts, lines, ids, coords, indices, project in stages:
        extra = terms[np.asarray(ids, int), coords].sum(axis=1)
        best = np.full(indices.max()+1, INF, dtype=np.int64)
        np.minimum.at(best, indices, extra)
        v = np.full(len(project), INF, dtype=np.int64)
        for left, right, slot in parts:
            v[slot] = step64(prefix[-1], len(slot), cap-anchor, left, right, ORIGIN, lines)[0]
        assert max(v) < INF
        prefix.append(v+best[project])
        additions.append((best[project], extra, best))
    suffix = [np.array([0], np.int64)]
    for h in range(len(stages)-1, -1, -1):
        anchor, parts, lines, *_ = stages[h]
        out = np.full(len(prefix[h]), INF, np.int64)
        following = suffix[-1]+additions[h][0]
        for left, right, slot in parts:
            local = np.column_stack((left[:, 0], np.arange(len(left), dtype=np.int64)))
            out[left[:, 1]] = reverse_step(following[slot], len(left), cap-anchor, local, right, ORIGIN, lines)
        assert max(out) < INF
        suffix.append(out)
    suffix.reverse()
    assert prefix[-1][0] == suffix[0][0]
    return prefix, suffix, additions


def increments(sizes, prices, multiplier, sign):
    """The price of moving from k-1 to k jobs has magnitude at most one edit."""
    result = np.zeros((len(sizes), 1+max(sizes)), dtype=np.int64)
    assert sum(sizes) == len(prices)
    it = iter(prices)
    for i, size in enumerate(sizes):
        for k in range(1, size+1):
            result[i,k] = sign*next(it)*SCALE//multiplier
    return result.cumsum(axis=1)


def edges(case, multiplier, dual, gap):
    cap, _, _, _, stages = case
    prefix, suffix, additions = dual
    allowance = gap//multiplier
    optimum = int(prefix[-1][0])
    keep = [f+b <= optimum+allowance for f, b in zip(prefix, suffix)]
    for h, (anchor, parts, lines, ids, coords, idx, project) in enumerate(stages):
        add, extra, best = additions[h]
        eligible = defaultdict(list)
        for k, x in enumerate(coords):
            if extra[k] <= best[idx[k]]+allowance:
                eligible[int(idx[k])].append(tuple(map(int, x)))
        ref = [eligible[int(k)] if good else [] for k, good in zip(project, keep[h+1])]
        adj = defaultdict(list)
        for left, right, slot in parts:
            source = left[keep[h][left[:, 1]]]
            dest = slot[keep[h+1][slot]]
            if not len(source) or not len(dest):
                continue
            delta = source[:, 0, None]-right[keep[h+1][slot], 0]
            room = optimum+allowance-prefix[h][source[:, 1], None]-add[dest]-suffix[h+1][dest]
            for lo, hi, m, c in lines:
                cost = delta*m+c
                ii, jj = np.nonzero((delta >= lo) & (delta <= min(hi, cap-anchor)) & (cost <= room))
                for i, j in zip(ii, jj):
                    a, b, w = int(source[i, 1]), int(dest[j]), int(cost[i, j])
                    change = int(w+suffix[h+1][b]-suffix[h][a])*multiplier
                    adj[a].append((b, w, change))
        yield ref, adj


def nondominated(labels):
    # Sort by the first tariff. For each edit count keep the lowest second tariff so far.
    second = {}
    for a, b, count, used in sorted(labels):
        if any(k <= count and v <= b for k, v in second.items()):
            continue
        second[count] = b
        yield a, b, count, used


def exclude(cases, multipliers, duals, unit, target, original_suffix, allowed=None):
    lower = sum(u*(int(dual[0][-1][0])-case[3])
                for u, dual, case in zip(multipliers, duals, cases))
    gap = target*unit-lower
    assert gap >= 0
    sides = [edges(case, u, dual, gap) for case, u, dual in zip(cases, multipliers, duals)]
    # Values are the two partial lower tariffs, edits and total reduced cost.
    live = {(0, 0): [(0, 0, 0, 0)]}
    report = []
    for h, ((xr, xadj), (yr, yadj)) in enumerate(zip(*sides, strict=True)):
        room_a = cases[0][3]-original_suffix[0][h+1]
        room_b = cases[1][3]-original_suffix[1][h+1]
        # In a conditional proof only the left schedule is restricted.
        if allowed:
            ids = cases[0][4][h][3]
            for group, values in allowed.items():
                if group in ids:
                    i = ids.index(group)
                    xr = [[x for x in choices if x[i] in values] for choices in xr]
        pending = defaultdict(list)
        distances = {}
        for (i, j), labels in live.items():
            least = min(q[3] for q in labels)
            for a, w, e in xadj[i]:
                if not xr[a]:
                    continue
                for b, u, f in yadj[j]:
                    if e+f+least > gap:
                        continue
                    if (a, b) not in distances:
                        distances[a, b] = min(sum(abs(k-l) for k, l in zip(x, y))
                                              for x in xr[a] for y in yr[b])
                    d = distances[a, b]
                    extra = e+f+d*unit
                    assert extra >= 0
                    if extra+least > gap:
                        continue
                    ma, mb, rem = room_a[a]-w, room_b[b]-u, gap-extra
                    for va, vb, count, used in labels:
                        if used <= rem and count+d <= target and va <= ma and vb <= mb:
                            pending[a, b].append((va+w, vb+u, count+d, used+extra))
        live = {key: list(nondominated(raw)) for key, raw in pending.items()}
        report.append(dict(max_edits=target, hour=h, pairs=len(live), labels=sum(map(len, live.values())),
                           bound_numerator=lower, bound_denominator=unit))
        print(h, len(live), report[-1]["labels"], flush=True)
        if not live:
            return report
    raise AssertionError("The relaxation still admits a pair")


def save(name, table):
    with (OUT/f"e14_{name}.csv").open("w", encoding="utf8", newline="") as f:
        out = DictWriter(f, fieldnames=table[0], lineterminator="\n")
        out.writeheader()
        out.writerows(table)


def main():
    witness = json.loads((OUT/"e14_witness.json").read_text(encoding="utf8"))
    q, prices, multipliers = (witness[k] for k in ("denominator", "prices", "multipliers"))
    assert 0 < q <= min(multipliers) and max(map(abs, prices)) <= q
    assert all(type(k) is int for k in [q, *prices, *multipliers]) and len(multipliers) == 2
    base, groups, jobs, hours = job_data()
    sizes = [int(g["size"]) for g in groups]
    cases = list(prepare(groups, hours, witness["threshold"]))
    zero = np.zeros((len(groups), max(sizes)+1), dtype=np.int64)
    duals, plain, actions, results = [], [], [], []
    for j, (cap, low, upper, limit, stages) in enumerate(cases):
        x = witness[("before", "after")[j]]
        assert len(x) == len(groups) and all(type(k) is int for k in x)
        changes, load, risk = recover({f"g{i}": k for i, k in enumerate(x)}, groups, jobs, hours)
        assert max(load) <= cap and low <= risk <= low+CENT
        actions.append({**base, **changes})
        results.append(dict(cap=cap, peak=max(load), lower=str(low), upper=str(upper),
                            risk=str(risk), excess_bound_usd=float(risk-low)))
        pre, suffix, _ = passes(cap, stages, zero)
        assert int(pre[-1][0]) == low*SCALE
        plain.append(suffix)
        terms = increments(sizes, prices, multipliers[j], 1-2*j)
        duals.append(passes(cap, stages, terms))
    assignment = [dict(job=key, before=actions[0][key], after=actions[1][key]) for key in base]
    edits = sum(r["before"] != r["after"] for r in assignment)
    proof = exclude(cases, multipliers, duals, q*SCALE, edits-1, plain)
    save("search", proof)
    save("schedules", results)
    save("jobs", assignment)
    print("Minimum number of changes", edits)


if __name__ == "__main__":
    main()
