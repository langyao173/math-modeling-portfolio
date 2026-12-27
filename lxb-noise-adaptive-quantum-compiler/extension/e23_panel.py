"""Allow route substitution after one false reply on a fixed panel of thresholds."""
from collections import defaultdict
from functools import cache
from itertools import combinations, combinations_with_replacement, product
import json

import numpy as np
import pandas as pd

from e19_alarms import OUT, catalogue, reduce_candidates
from e20_permutations import read_box
from e22_one_truth import TOL


def panels():
    cuts = defaultdict(set)
    clean = pd.read_csv(OUT/"e19_leaves.csv", float_precision="round_trip")
    for row in clean[clean.method.isin(["one", "adaptive"])].itertuples():
        keys = cuts[row.seed, row.family]
        for w, limits in read_box(row).items():
            keys.update((w, x) for x in limits if 0. < x < 1.)
    noisy = pd.read_csv(OUT/"e22_policies.csv", float_precision="round_trip")
    for row in noisy[noisy.method == "adaptive"].itertuples():
        cuts[row.seed, row.family].update([(row.first, row.cut), (row.below_wire, row.below_cut),
                                          (row.above_wire, row.above_cut)])
    return {k: sorted(v) for k, v in cuts.items()}


def cells(tests, wires, scores):
    """All truthful answer patterns, with the worst regret per route on each cell."""
    edges = defaultdict(lambda: [0., 1.])
    for wire, x in tests:
        edges[wire].append(x)
    for a in edges.values():
        a.sort()
    axes = [list(zip(a, a[1:])) for a in edges.values()]
    answers, losses = [], []
    for intervals in product(*axes):
        box = dict(zip(edges, intervals))
        answers.append([box[w][0] < x for w, x in tests])
        z = scores.copy()
        for w, (lo, hi) in box.items():
            v = np.moveaxis(z, 1+wires.index(w), 0)
            start, delta = v[0].copy(), v[1]-v[0]
            v[0], v[1] = start+lo*delta, start+hi*delta
        values = z.reshape(len(z), -1)
        losses.append((values.max(0)-values).max(1))
    return np.array(answers, dtype=bool), np.array(losses)


def optimise(answers, losses, ranks, target):
    """Sets of cells are bit masks. Clean and spent refer to the error allowance."""
    n, m = answers.shape
    full = (1 << n)-1
    tests = [sum(int(b) << i for i, b in enumerate(col)) for col in answers.T]

    @cache
    def leaf(s):
        if not s:
            return 0., int(ranks[0])
        worst = losses[[i for i in range(n) if s >> i & 1]].max(0)
        i = worst.argmin()
        return float(worst[i]), int(ranks[i])

    @cache
    def adaptive(clean, spent, k):
        best, tree = leaf(clean | spent)
        if k:
            for j, mask in enumerate(tests):
                lo, a = adaptive(clean & mask, (clean & ~mask) | (spent & mask), k-1)
                if lo >= best:
                    continue
                hi, b = adaptive(clean & ~mask, (clean & mask) | (spent & ~mask), k-1)
                if max(lo, hi) < best:
                    best, tree = max(lo, hi), [j, a, b]
        return best, tree

    def fixed(counts, limit):
        # With one false reply, a reported string is one bit from a true
        # string or equal to it. Include strings outside the truthful panel.
        ids = [j for j, k in enumerate(counts) for _ in range(k)]
        groups = defaultdict(int)
        for i, row in enumerate(answers):
            word = sum(int(row[j]) << bit for bit, j in enumerate(ids))
            groups[word] |= 1 << i
        replies = groups.copy()
        for word, states in groups.items():
            for j in range(len(ids)):
                replies[word ^ (1 << j)] |= states
        risk = 0.
        for s in replies.values():
            risk = max(risk, leaf(s)[0])
            if risk >= limit:
                break
        return risk

    risks, trees = zip(*(adaptive(full, 0, k) for k in range(6)))
    # More than three copies of any prewritten comparison convey no new
    # information for a minimax guarantee with a single possible error.
    schedules = defaultdict(list)
    for counts in product(range(4), repeat=m):
        if sum(counts) <= 9:
            schedules[sum(counts)].append(counts)
    fixed_risks = []
    best, choice = leaf(full)[0], (0,)*m
    minimum = None
    for k in range(10):
        for counts in schedules[k]:
            v = fixed(counts, best)
            if v < best:
                best, choice = v, counts
        fixed_risks.append(best)
        if minimum is None and best <= target+TOL:
            minimum, first = k, choice
        if k >= 5 and minimum is not None:
            break
    assert minimum is not None
    frontier = {f"adaptive_{k}": value for k, value in enumerate(risks)}
    frontier.update({f"fixed_{k}": value for k, value in enumerate(fixed_risks[:6])})
    frontier["adaptive_target"] = next(k for k, v in enumerate(risks) if v <= target+TOL)
    frontier["fixed_target"] = minimum
    return frontier, list(trees), first


def evaluate(answers, losses, ranks, trees):
    """Follow each released tree for every cell and possible position of the flip."""
    values = []
    index = {i: j for j, i in enumerate(ranks)}
    for k, tree in enumerate(trees):
        worst = 0.
        for i, row in enumerate(answers):
            for flip in range(-1, k):
                node, step = tree, 0
                while isinstance(node, list):
                    j, a, b = node
                    node = a if row[j] != (step == flip) else b
                    step += 1
                assert step <= k
                worst = max(worst, losses[i, index[node]])
        values.append(worst)
    return values


def certify(answers, losses, ranks, target):
    """Construct matching lower and upper bounds for every integer error allowance."""
    safe = losses <= target+TOL
    n, m = answers.shape
    code = ["".join("0" if bit else "1" for bit in row) for row in answers]
    usable = {x: ranks[row].tolist() for x, row in zip(code, safe)}

    def sufficient(ids):
        groups = defaultdict(list)
        for i, x in enumerate(code):
            groups[tuple(x[j] for j in ids)].append(i)
        return all(safe[g].all(0).any() for g in groups.values())

    core = next(ids for size in range(4) for ids in combinations(range(m), size) if sufficient(ids))
    base = [int(j in core) for j in range(m)]
    cuts = len(core)
    # For incompatible cells, a fixed questionnaire must put at least 2e+1
    # copies on their differing cuts. Keep a pair of witnesses for each mask.
    incompatible = safe.astype(int) @ safe.T == 0
    edges = {}
    for i, j in zip(*np.triu(incompatible).nonzero()):
        mask = frozenset(np.flatnonzero(answers[i] != answers[j]))
        edges[mask] = [code[i], code[j]]
    masks = [a for a in edges if not any(b < a for b in edges)]
    packing = next((p for p in combinations(masks, cuts)
                    if all(a.isdisjoint(b) for a, b in combinations(p, 2))), None)
    if packing is not None:
        extra = [2*k for k in base]
    else:
        # Five inequalities with load at most two per cut imply ceil(5(2e+1)/2).
        assert cuts == 3
        packing = next(p for p in combinations_with_replacement(masks, 5)
                       if all(sum(j in a for a in p) <= 2 for j in range(m)))
        for allocation in combinations_with_replacement(range(m), 5):
            extra = [allocation.count(j) for j in range(m)]
            if not all(extra[j] for j in core):
                continue
            # If two possible clean words differ on the core, they can differ
            # on only one positive-weight test. Drop it and decode the others.
            active = {j for j, b in enumerate(extra) if b}
            if all(sufficient(active-{j}) for j in core if extra[j] == 1):
                break
        else:
            raise AssertionError("No matching five-copy construction")

    if cuts == 0:
        witness = []
    elif cuts == 1:
        witness = edges[packing[0]]
    else:
        # Neither endpoint can share a route with the middle cell, and no
        # available comparison distinguishes the middle from both endpoints.
        for i in range(n):
            ids = np.flatnonzero(incompatible[i])
            diff = (answers[ids] != answers[i]).astype(int)
            a, b = np.nonzero(diff @ diff.T == 0)
            if len(a):
                witness = [code[ids[a[0]]], code[i], code[ids[b[0]]]]
                break
        else:
            raise AssertionError("No middle cell found")
    return dict(usable=usable, adaptive_lower=witness, fixed_lower=[edges[a] for a in packing],
                base=base, extra=extra)


def main():
    panel = panels()
    clean = pd.read_csv(OUT/"e19_alarms.csv").set_index(["seed", "family"])
    noisy = pd.read_csv(OUT/"e22_limits.csv").set_index(["seed", "family"])
    rows, policies, proofs = [], [], []
    for seed, family, data, _ in catalogue():
        tests = panel[seed, family]
        target = clean.loc[(seed, family), "adaptive"]
        wires, scores, keep, _ = reduce_candidates(data)
        answers, losses = cells(tests, wires, scores)
        result, trees, fixed = optimise(answers, losses, keep+1, target)
        values = evaluate(answers, losses, keep+1, trees)
        assert all(abs(v-result[f"adaptive_{k}"]) < 1e-12 for k, v in enumerate(values))
        assert all(v <= result[f"fixed_{k}"]+1e-12 for k, v in enumerate(values))
        assert abs(values[2]-noisy.loc[(seed, family), "adaptive"]) < TOL
        proof = certify(answers, losses, keep+1, target)
        depth = min(2, sum(proof["base"]))
        assert result["adaptive_target"] == [0, 3, 5][depth]
        assert result["fixed_target"] == sum(proof["base"])+sum(proof["extra"])
        proofs.append(dict(seed=seed, family=family, **proof))
        rows.append(dict(seed=seed, family=family, cuts=len(tests), cells=len(answers), target=target,
                         **result, fixed_clean=sum(proof["base"]), per_error=sum(proof["extra"])))
        policies.append(dict(seed=seed, family=family, tests=tests, adaptive=trees, fixed=fixed))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"e23_panel.csv", index=False, float_format="%.17g", lineterminator="\n")
    for name, body in (("trees", policies), ("proofs", proofs)):
        (OUT/f"e23_{name}.json").write_text(json.dumps(body, separators=(",", ":"))+"\n", encoding="utf8")
    print(table.mean(numeric_only=True).to_string())
    print(pd.crosstab(table.adaptive_target, table.fixed_target))


if __name__ == "__main__":
    main()
