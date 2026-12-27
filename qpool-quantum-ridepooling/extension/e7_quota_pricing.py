"""Build pooled service quotas using price ties and at most one off-price snapshot."""
import argparse
import csv
from fractions import Fraction
from itertools import combinations
import json
from math import ceil
import sys

from e5_price import ROOT, OUT, read_prices


def feasible_options():
    cases = {}
    for path in sorted((ROOT / "results/stage2/contest_replay").glob("*/snapshots.json")):
        run = path.parent.name.removesuffix("_myopic_mip")
        for i, s in enumerate(json.loads(path.read_text(encoding="utf8"))):
            sizes = [len(item["requests"]) for item in s["labels"]]
            seconds = [round((k-w)*7500) for k, w in zip(sizes, s["weights"], strict=True)]
            assert all(t % 60 == 0 for t in seconds)
            cases[run, i] = sizes, seconds, {tuple(sorted(edge)) for edge in s["edges"]}
    options = {key: {} for key in cases}
    with (OUT / "e6_quotas.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["run"], int(row["period"])
            r, t = int(row["quota"]), int(row["exact"])
            ids = sorted(map(int, row["selection"].split()))
            sizes, seconds, edges = cases[key]
            assert len(set(ids)) == len(ids) and all(0 <= j < len(sizes) for j in ids)
            assert edges.isdisjoint(combinations(ids, 2))
            assert sum(sizes[j] for j in ids) == r and sum(seconds[j] for j in ids) == t
            options[key][r] = t, row["selection"]
    return options


# First maximum-overlap pair in reanalysis/results/dispatch_pairs.csv.
PAIR = {("f16_e300_s11", 10), ("f48_e300_s11", 16)}


def interval(p, curves, options, fixed_pair=False):
    """At price p, vary tied choices freely. Retain only states under a minute of excess."""
    defaults, flexible = {}, {}
    lower = upper = offset = 0
    for key, (_, points) in curves.items():
        base = min(t-p*r for r, t in points)
        tied = [r for r, t in points if t-p*r == base]
        # E5 breaks a zero-price tie by taking the largest free count. Skipping all is also optimal.
        left = 0 if p == 0 else min(tied)
        lower += left
        upper += max(tied)
        offset += base
        defaults[key] = left
        costs = {r: t-p*r-base for r, (t, _) in options[key].items()}
        assert min(costs.values()) == 0 and costs[left] == 0
        near = [(r, d) for r, d in costs.items() if d < 60 and (not d or not fixed_pair or key in PAIR)]
        if len(near) > 1:
            flexible[key] = near

    # The deviation from the low endpoint can be negative within a single period.
    states = {0: (0, ())}
    for key, choices in flexible.items():
        new = states.copy()
        for r, d in choices:
            if r == defaults[key]:
                continue
            for used, (excess, path) in states.items():
                if excess and d:  # at most one positive reduced cost
                    continue
                n = used+r-defaults[key]
                if n not in new or excess+d < new[n][0]:
                    new[n] = excess+d, path+((key, r, d),)
        states = new
    for q in range(lower, upper+1):
        gap, path = states[q-lower]
        bound = offset+p*q
        seconds = ceil(bound/60)*60
        assert gap+bound == seconds
        special = [(a, b, r) for (a, b), r, d in path if d]
        assert len(special) <= 1
        yield dict(quota=q, price=str(p), lower_seconds=str(bound), seconds=seconds,
                   exception_run=special[0][0] if special else "",
                   exception_period=special[0][1] if special else "",
                   exception_count=special[0][2] if special else ""), defaults, path


def main(target, fixed_pair):
    curves, options = read_prices(), feasible_options()
    prices = sorted({p for cuts, _ in curves.values() for p in cuts} | {Fraction(0)})
    results = {}
    for price in prices:
        for row, defaults, path in interval(price, curves, options, fixed_pair):
            q = row["quota"]
            if target == q:
                counts = dict(defaults)
                counts.update({key: k for key, k, _ in path})
                assert sum(counts.values()) == q
                assert sum(options[key][k][0] for key, k in counts.items()) == row["seconds"]
                out = csv.writer(sys.stdout, lineterminator="\n")
                out.writerow(["run", "period", "requests", "seconds", "selection"])
                for key, k in counts.items():
                    out.writerow([*key, k, *options[key][k]])
                return
            results.setdefault(q, row)
    if target is not None:
        raise ValueError(f"Quota must be between 0 and {max(results)}")
    assert sorted(results) == list(range(1+sum(points[-1][0] for _, points in curves.values())))
    with (OUT / "e6_pooled.csv").open(encoding="utf8", newline="") as f:
        direct = {int(r["quota"]): int(r["exact"]) for r in csv.DictReader(f) if r["run"] == "all"}
    assert direct == {k: v["seconds"] for k, v in results.items()}
    filename = "e7_fixed_pair.csv" if fixed_pair else "e7_quotas.csv"
    with (OUT / filename).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results.values())
    print(len(results), "quotas,", sum(bool(r["exception_run"]) for r in results.values()),
          "require one exception")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("quota", nargs="?", type=int, help="Print route selections for this quota as CSV")
    cli.add_argument("--fixed-pair", action="store_true",
                     help="Allow an off-price count only in one of the two selected periods")
    args = cli.parse_args()
    main(args.quota, args.fixed_pair)
