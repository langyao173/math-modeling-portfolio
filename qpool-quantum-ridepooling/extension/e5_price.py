"""Price ride-pooling commitments from exact certificates. Only the Python standard library."""
from bisect import bisect_right
import csv
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension"
DEN = 1_000_000


def saved(name):
    path = OUT / f"e5_{name}.jsonl"
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    result = {(row["run"], row["period"]): row for row in rows}
    assert len(result) == len(rows) == 435
    return result


def certify(s, curve, original):
    counts = [len(row["requests"]) for row in s["labels"]]
    drive = []
    for r, w in zip(counts, s["weights"], strict=True):
        t = 7500*(r-w)
        assert abs(t-round(t)) < 1e-8 and round(t) >= 0
        drive.append(round(t))
    edges = {tuple(sorted(pair)) for pair in s["edges"]}

    def feasible(selection):
        assert len(set(selection)) == len(selection)
        assert all(0 <= j < len(counts) for j in selection)
        assert all(pair not in edges for pair in combinations(sorted(selection), 2))
        return sum(counts[j] for j in selection), sum(drive[j] for j in selection)

    def certify_bound(cover, a, b, r, t):
        covered = [0]*len(counts)
        total = 0
        for clique, ticks in cover:
            assert type(ticks) is int and ticks >= 0
            assert all(pair in edges for pair in combinations(sorted(clique), 2))
            for j in clique:
                assert 0 <= j < len(counts)
                covered[j] += ticks
            total += ticks
        assert all(z >= DEN*(a*n-b*d) for z, n, d in zip(covered, counts, drive))
        assert total//DEN == a*r-b*t

    points = [feasible(p["selection"]) for p in curve["points"]]
    assert points == [(p["requests"], p["seconds"]) for p in curve["points"]]
    assert points[0][1] == 0
    prices = []
    for (r, t), (n, d), bound in zip(points[:-1], points[1:], curve["breaks"], strict=True):
        a, b = bound["a"], bound["b"]
        assert n > r and d > t and a > 0 and b > 0
        assert a*(n-r) == b*(d-t)
        prices.append(Fraction(a, b))
        certify_bound(bound["cover"], a, b, r, t)
    assert all(a < b for a,b in zip(prices, prices[1:]))
    right = curve["right"]
    assert right["a"] == sum(drive)+1 and right["b"] == 1
    certify_bound(right["cover"], right["a"], 1, *points[-1])
    r, t = feasible(original["selection"])
    certify_bound(original["cover"], 7500, 1, r, t)
    assert 7500*r-t == max(7500*n-d for n,d in points)
    return prices, points


def read_prices():
    curves, original = saved("envelopes"), saved("covers")
    assert curves.keys() == original.keys()
    inputs = ROOT / "results/stage2/contest_replay"
    data = {}
    for path in sorted(inputs.glob("*/snapshots.json")):
        run = path.parent.name.removesuffix("_myopic_mip")
        for period, snapshot in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            key = run, period
            data[key] = certify(snapshot, curves[key], original[key])
    assert data.keys() == curves.keys()
    return data


def quote(data, minutes):
    if minutes < 0:
        raise ValueError("Use a nonnegative time allowance.")
    requests = drive = changed = 0
    for prices, points in data.values():
        r, t = points[bisect_right(prices, minutes*60)]
        requests += r
        drive += t
        changed += int((r, t) != points[-1])
    return requests, drive, changed


def tables(data):
    with (OUT / "e5_frontier.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["run", "period", "from_seconds_numerator", "denominator", "requests", "extra_seconds"])
        for (run, period), (prices, points) in data.items():
            for price, (r, t) in zip([Fraction(0), *prices], points, strict=True):
                out.writerow([run, period, price.numerator, price.denominator, r, t])
    with (OUT / "e5_prices.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["minutes_per_request", "requests", "extra_seconds", "periods_below_maximum"])
        for minutes in [*range(41), 125]:
            out.writerow([minutes, *quote(data, minutes)])


if __name__ == "__main__":
    records = read_prices()
    if len(sys.argv) == 1:
        tables(records)
    for minutes in (map(Fraction, sys.argv[1:]) if len(sys.argv) > 1 else [10, 15, 20, 30, 32, 125]):
        n, t, m = quote(records, minutes)
        print(f"{minutes} min/request: {n} requests, {t} extra seconds, {m} periods below maximum")
