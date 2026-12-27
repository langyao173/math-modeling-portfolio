"""Solve the submitted dispatch snapshots by integer upper bounds on conflict cliques."""
from itertools import combinations
from fractions import Fraction
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension"
sys.path.insert(0, str(ROOT / "src"))
from qpool.qubo import PackingInstance
from qpool.competition import reduce_packing

SCALE = 7500       # 600 seconds / 0.08
DEN = 1_000_000    # integer ticks per utility unit after scaling


def resources(labels):
    groups = {}
    for j, d in enumerate(labels):
        for tag in [("vehicle", d["vehicle"])] + [("request", r) for r in d["requests"]]:
            groups.setdefault(tag, []).append(j)
    return sorted(set(tuple(row) for row in groups.values()))


def cover(rows, y, cost):
    # Make the dual feasible in integer arithmetic, regardless of LP tolerances.
    certificate = []
    slack = -cost*DEN
    for row, multiplier in zip(rows, y):
        ticks = int(np.ceil(DEN*max(0., multiplier)))
        if ticks:
            certificate.append([list(row), ticks])
            slack[list(row)] += ticks
    for j in np.flatnonzero(slack < 0):
        certificate.append([[int(j)], int(-slack[j])])
        slack[j] = 0
    return certificate, sum(a for _, a in certificate), slack


def packing(x, cost, graph):
    banned, selected = set(), []
    for j in np.lexsort((np.arange(len(cost)), -cost, -x)).tolist():
        if cost[j] > 0 and j not in banned:
            selected.append(j)
            banned.update(graph[j])
    return sorted(selected)


def optimise(cost, graph, rows):
    rows = rows.copy()
    row_count = len(rows)
    lower, selected = -1, []
    steps = 0
    while True:
        a, b = zip(*((i, j) for i, row in enumerate(rows) for j in row))
        matrix = csc_matrix((np.ones(len(a)), (a, b)), shape=(len(rows), len(cost)))
        lp = linprog(-cost, A_ub=matrix, b_ub=np.ones(len(rows)), bounds=(0, None), method="highs")
        if not lp.success:
            raise ValueError(lp.message)
        trial = packing(lp.x, cost, graph)
        value = int(cost[trial].sum())
        if value > lower:
            selected, lower = trial, value
        proof, upper, slack = cover(rows, -lp.ineqlin.marginals, cost)
        gap = upper//DEN - lower
        assert gap >= 0
        if not steps:
            original = gap
            eligible = int((slack <= upper - (lower+1)*DEN).sum())
        if not gap:
            break
        # Only vertices of fractional support are needed to separate violated cliques.
        active = np.flatnonzero((lp.x > 1e-8) & (lp.x < 1-1e-8)).tolist()
        violated = [tuple(sorted(c)) for c in nx.find_cliques(graph.subgraph(active))
                    if lp.x[c].sum() > 1+1e-7]
        if not violated:
            break
        rows.extend(sorted(violated))
        steps += 1
    info = dict(initial_gap=original, initial_eligible=eligible, cuts=len(rows)-row_count, rounds=steps,
                score=lower, upper_ticks=upper, gap=gap)
    return info, dict(selection=selected, cover=proof)


def solve(snapshot):
    w = np.array(snapshot["weights"])
    cost = np.rint(w*SCALE).astype(np.int64)
    np.testing.assert_allclose(w*SCALE, cost, atol=1e-8, rtol=0)
    count = np.array([len(d["requests"]) for d in snapshot["labels"]], dtype=np.int64)
    drive = count*SCALE-cost
    assert drive.min() >= 0
    graph = nx.Graph()
    graph.add_nodes_from(range(len(cost)))
    graph.add_edges_from(snapshot["edges"])
    rows = resources(snapshot["labels"])
    assert all(graph.has_edge(a, b) for row in rows for a, b in combinations(row, 2))
    old = reduce_packing(PackingInstance(w, list(graph.edges), snapshot["labels"]))
    info, proof = optimise(cost, graph, rows)
    info.update(candidates=len(w), old_core=len(old.kept))
    return info, proof, envelope(count, drive, graph, rows)


def envelope(count, drive, graph, rows):
    """Find the whole upper envelope of price times requests minus extra drive time."""
    solutions = {}
    bounds = []

    def oracle(price):
        a, b = price.numerator, price.denominator
        info, proof = optimise(a*count-b*drive, graph, rows)
        if info["gap"]:
            raise ValueError(f"Unclosed gap at {price}: {info['gap']}")
        take = proof["selection"]
        point = int(count[take].sum()), int(drive[take].sum())
        solutions[point] = take
        return point, dict(a=a, b=b, cover=proof["cover"])

    # Endpoints first maximise zero-drive requests and total requests, respectively.
    low, _ = oracle(Fraction(1, int(count.sum())+1))
    high, right = oracle(Fraction(int(drive.sum())+1))
    assert low[1] == 0

    def explore(u, v):
        if u == v:
            return
        price = Fraction(v[1]-u[1], v[0]-u[0])
        candidate, bound = oracle(price)
        if price*(candidate[0]-u[0]) == candidate[1]-u[1]:
            bounds.append(bound)
        else:
            assert u[0] < candidate[0] < v[0]
            explore(u, candidate)
            explore(candidate, v)

    explore(low, high)
    # Discard collinear intermediate optima and keep one supporting line per breakpoint.
    bounds = list({Fraction(b["a"], b["b"]): b for b in bounds}.values())
    vertices = []
    for r, t in sorted(solutions):
        if len(vertices) >= 2:
            (i, s), (j, u) = vertices[-2:]
            if (t-u)*(j-i) == (u-s)*(r-j):
                vertices.pop()
        vertices.append((r, t))
    assert len(vertices) == len(bounds)+1
    return dict(points=[dict(requests=r, seconds=t, selection=solutions[r, t]) for r,t in vertices],
                breaks=bounds, right=right)


def main():
    records, proofs, curves = [], [], []
    for path in sorted((ROOT / "results/stage2/contest_replay").glob("*/snapshots.json")):
        name = path.parent.name.removesuffix("_myopic_mip")
        for i, snap in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            info, proof, curve = solve(snap)
            records.append(dict(run=name, period=i, **info))
            proofs.append(dict(run=name, period=i, **proof))
            curves.append(dict(run=name, period=i, **curve))
        print(name, len(records), flush=True)
    result = pd.DataFrame(records)
    assert len(records) == 435
    result.to_csv(OUT / "e5_bounds.csv", index=False, lineterminator="\n")
    lines = [json.dumps(p, separators=(",", ":")) + "\n" for p in proofs]
    (OUT / "e5_covers.jsonl").write_text("".join(lines), encoding="utf-8", newline="\n")
    lines = [json.dumps(p, separators=(",", ":")) + "\n" for p in curves]
    (OUT / "e5_envelopes.jsonl").write_text("".join(lines), encoding="utf-8", newline="\n")
    print(result[["candidates", "old_core", "initial_eligible", "cuts", "rounds", "gap"]].sum())
    print(result[["old_core", "initial_gap", "gap"]].gt(0).sum())
    print(result[result.gap > 0].head().to_string(index=False))


if __name__ == "__main__":
    main()
