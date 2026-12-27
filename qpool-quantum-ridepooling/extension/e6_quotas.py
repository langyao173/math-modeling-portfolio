"""Minimum added driving at every request count, including unsupported counts."""
from itertools import combinations
import csv
import json
from pathlib import Path
from fractions import Fraction

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension"


def subsets(snapshot):
    """Keep one least-time witness for each subset covered by the vehicles so far."""
    labels = snapshot["labels"]
    requests = sorted({r for trip in labels for r in trip["requests"]})
    bits = {r: 1 << i for i, r in enumerate(requests)}
    masks = [sum(bits[r] for r in trip["requests"]) for trip in labels]
    vehicles = [l["vehicle"] for l in labels]
    assert {tuple(sorted(edge)) for edge in snapshot["edges"]} == {
        (i, j) for i, j in combinations(range(len(labels)), 2)
        if vehicles[i] == vehicles[j] or masks[i] & masks[j]}
    trips = {}
    for j, (w, m) in enumerate(zip(snapshot["weights"], masks, strict=True)):
        assert m.bit_count() == len(labels[j]["requests"]) and m
        drive = (m.bit_count()-w)*7500
        assert abs(drive-round(drive)) < 1e-8 and round(drive) % 60 == 0 and round(drive) >= 0
        trips.setdefault(vehicles[j], []).append((j, m, round(drive)))

    # A skipped vehicle copies the old state. Reads always use the previous layer.
    states = {0: (0, ())}
    for vehicle in sorted(trips, key=lambda v: len(trips[v])):
        new = states.copy()
        for j, m, seconds in trips[vehicle]:
            for used, (cost, path) in states.items():
                if m & used:
                    continue
                q, total = m | used, cost+seconds
                if q not in new or total < new[q][0]:
                    new[q] = total, path+(j,)
        states = new
    return requests, states


def solve(snapshot):
    _, states = subsets(snapshot)
    best = {}
    for mask, result in states.items():
        k = mask.bit_count()
        if k not in best or result < best[k]:
            best[k] = result
    return best


def combine(first, second):
    """Independent periods. The final entry records how many come from the last one."""
    out = {}
    for r, (a, _) in first.items():
        for k, (b, _) in second.items():
            if r+k not in out or a+b < out[r+k][0]:
                out[r+k] = a+b, k
    return out


def envelope(costs):
    """Keep collinear ties on the lower hull, using only integer cross products."""
    hull = []
    for k in sorted(costs):
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (costs[b][0]-costs[a][0])*(k-b) <= (costs[k][0]-costs[b][0])*(b-a):
                break
            hull.pop()
        hull.append(k)
    return hull


def analyse(costs):
    hull = envelope(costs)
    assert costs[0][0] == 0 and hull[0] == 0
    bounds = []
    for a, b in zip(hull, hull[1:]):
        slope = Fraction(costs[b][0]-costs[a][0], b-a)
        bounds.extend((costs[a][0]+slope*(k-a), a, b, slope) for k in range(a, b))
    last = hull[-1]
    bounds.append((Fraction(costs[last][0]), last, last, Fraction(0)))
    for k, (bound, lo, hi, slope) in enumerate(bounds):
        if k not in costs:
            continue
        best = min((v[0], -j) for j, v in costs.items() if j >= k)
        # Cheapest policy with a nonnegative common price, allowing arbitrary ties.
        quoted = min((costs[j][0], -j) for j in hull if j >= k)
        t = costs[k][0]
        assert bound <= best[0] <= min(t, quoted[0])
        yield dict(quota=k, exact=t, floor=best[0], served=-best[1],
                   quoted=quoted[0], quoted_count=-quoted[1], supported=int(t == bound),
                   gap=str(t-bound), left=lo, right=hi, slope=str(slope))


def save(stem, rows):
    with (OUT / f"e6_{stem}.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    single, groups = [], []
    all_costs = {0: (0, None)}
    for path in sorted((ROOT / "results/stage2/contest_replay").glob("*/snapshots.json")):
        name = path.parent.name.removesuffix("_myopic_mip")
        group = {0: (0, None)}
        for i, snap in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            costs = solve(snap)
            for row in analyse(costs):
                path_ids = costs[row["quota"]][1]
                single.append(dict(run=name, period=i, **row, selection=" ".join(map(str, path_ids))))
            group = combine(group, costs)
        groups.extend(dict(run=name, **row) for row in analyse(group))
        all_costs = combine(all_costs, group)
    groups.extend(dict(run="all", **row) for row in analyse(all_costs))
    save("quotas", single)
    save("pooled", groups)
    for rows in [single, [s for s in groups if s["run"] == "all"]]:
        print(len(rows), "counts,", sum(r["supported"] == 0 for r in rows), "unsupported,",
              sum(r["floor"] < r["quoted"] for r in rows), "less driving under a direct quota")


if __name__ == "__main__":
    main()
