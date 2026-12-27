"""Short, exact lower bounds for the four procurement paths. Standard library only."""
from bisect import bisect_left
from csv import DictReader, DictWriter
from fractions import Fraction
from itertools import permutations

from fair_prices import OUT, groups, frontier, money, ticks

# Record indices after deleting redundant constraints from an infeasible chain.
CORES = {
    (1, "cash"): [719, 721, 726, 727, 733, 735, 740, 741, 745],
    (2, "cash"): [564, 565, 568, 570, 573, 575, 581],
    (1, "rate"): [6, 12, 15, 16, 17, 22],
    (2, "rate"): [56, 67, 74, 78, 80, 81, 82, 83],
}


def minimal(candidates):
    """Discard an allocation if a componentwise smaller one already suffices."""
    keep = []
    for x in sorted(set(candidates)):
        if not any(all(b <= a for a, b in zip(x, y)) for y in keep):
            keep.append(x)
    return keep


def thresholds(rank):
    # Equality and each possible first strict improvement of the sorted vector.
    yield rank
    for j, a in enumerate(rank):
        if a+1 < rank[-1]:
            yield rank[:j]+(a+1,)*(7-j)


def certify(d, policy, records):
    options = groups(d)
    reference = frontier(options)
    levels = [[v for _, v in g] for g in options]
    prices = [dict((v, c) for c, v in g) for g in options]

    def price(x):
        return sum(g[a] for g, a in zip(prices, x))

    with (OUT/"pledges.csv").open(encoding="utf8", newline="") as f:
        rows = [r for r in DictReader(f) if int(r["count"]) == d and r["rule"] == policy]
    previous = (0,)*7
    bound = 0
    for k, ((cap, target), row) in enumerate(zip(reference, rows, strict=True)):
        x = tuple(int(row[f"sector_{j}"]) for j in range(7))
        assert int(row["record"]) == k and ticks(row["benchmark"]) == cap
        assert all(a <= b for a, b in zip(previous, x)) and sorted(x) >= sorted(target)
        cost = price(x)
        assert cost == ticks(row["price"]) and (cap or cost == 0)
        if cap:
            bound = max(bound, cost-cap if policy == "cash" else Fraction(cost, cap))
        previous = x

    def smaller(k):
        b = reference[k][0]
        if policy == "cash":
            return b+bound-1
        return (b*bound.numerator-1)//bound.denominator

    def requirements(k):
        rank = tuple(sorted(reference[k][1]))
        candidates = set()
        for lower in thresholds(rank):
            for perm in set(permutations(lower)):
                idx = [bisect_left(g, t) for g, t in zip(levels, perm)]
                if any(i == len(g) for i, g in zip(idx, levels)):
                    continue
                x = tuple(g[i] for i, g in zip(idx, levels))
                if price(x) <= smaller(k):
                    candidates.add(x)
        return minimal(candidates)

    need = {k: requirements(k) for k in records}

    def trace(sequence):
        live = [(0,)*7]
        for k in sequence:
            unions = [tuple(map(max, x, y)) for x in live for y in need[k]]
            live = minimal(x for x in unions if price(x) <= smaller(k))
            yield live

    paths = list(trace(records))
    assert not paths[-1]
    # Every proper subsequence is feasible at the strict threshold.
    for drop in records:
        assert list(trace([k for k in records if k != drop]))[-1]
    print(d, policy, money(bound) if policy == "cash" else str(bound), [len(a) for a in paths])
    for k, live in zip(records, paths):
        yield dict(count=d, rule=policy, record=k, benchmark=money(reference[k][0]),
                   strict_limit=money(smaller(k)), alternatives=len(need[k]), surviving=len(live),
                   minimal_vectors=" | ".join(" ".join(map(str, x)) for x in live))


if __name__ == "__main__":
    records = [row for (d, p), seq in CORES.items() for row in certify(d, p, seq)]
    with (OUT/"obstructions.csv").open("w", encoding="utf8", newline="") as f:
        out = DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)
