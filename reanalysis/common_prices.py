"""Compare the best cost bound with the fewest local departures from one price."""
from csv import DictReader, DictWriter
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "fintechathon2026-credit-score-stability/results/extension/e9_development.csv"


def breakpoints(curves):
    # Include every tie, even those above the lower envelope. All closed
    # support intervals have their finite endpoints in this set.
    prices = {Fraction(0)}
    for curve in curves:
        for (e, u), (f, v) in combinations(curve, 2):
            p = Fraction(u-v, f-e)
            if p >= 0:
                prices.add(p)
    return sorted(prices)


def compare(model, rows):
    def points(label):
        return [(int(r["exceptions"]), int(r["ungated_changes"]))
                for r in rows if r["fold"] == label]

    curves = [points(str(i)) for i in range(3)]
    allocations = {}
    for plan in product(*curves):
        key = tuple(map(sum, zip(*plan)))
        allocations.setdefault(key, []).append(plan)
    joint = []
    for e, u in sorted(allocations):
        if not joint or u < joint[-1][1]:
            joint.append((e, u))
    assert joint == points("joint")

    costs = {p: [min(u+p*e for e, u in c) for c in curves] for p in breakpoints(curves)}
    for count, edits in joint:
        choices = []
        for p, values in costs.items():
            bound = sum(values)-p*count
            for plan in allocations[count, edits]:
                overrides = tuple(i for i, (e, u) in enumerate(plan) if u+p*e > values[i])
                choices.append((len(overrides), -bound, p, plan, overrides))
        fewest, negative, price, plan, overrides = min(choices)
        best, at_best, dual_price = min((b, n, p) for n, b, p, _, _ in choices)
        assert -best <= edits and (fewest == 0) == (-best == edits)
        row = dict(model=model, exceptions=count, edits=edits,
                   optimal_allocations=len(allocations[count, edits]),
                   minimum_overrides=fewest, price=price, bound=-negative,
                   override_folds=" ".join(map(str, overrides)), dual_price=dual_price,
                   dual_bound=-best, overrides_at_dual=at_best)
        for i, (e, u) in enumerate(plan):
            row[f"exceptions_{i}"], row[f"edits_{i}"] = e, u
        for limit in range(1, 4):
            allowed = [-b for n, b, *_ in choices if n <= limit]
            row[f"bound_at_most_{limit}"] = max(allowed, default="")
        yield row


def dispatch_data():
    folder = HERE.parent / "qpool-quantum-ridepooling/results/extension"
    menus = {}
    with (folder/"e6_quotas.csv").open(encoding="utf8", newline="") as f:
        for r in DictReader(f):
            minutes, rest = divmod(int(r["exact"]), 60)
            assert not rest
            menus.setdefault(r["run"]+"/"+r["period"], []).append((int(r["quota"]), minutes))
    prices = {}
    with (folder/"e7_quotas.csv").open(encoding="utf8", newline="") as f:
        for r in DictReader(f):
            if r["exception_run"]:
                prices.setdefault(Fraction(r["price"])/60, []).append(r)

    return menus, prices


def dispatch(menus, prices):
    for price, targets in prices.items():
        a, b = price.numerator, price.denominator
        offset = 0
        # Key: total requests, scaled excess, departures. Store the number
        # of count vectors and the union of periods that can depart.
        states = {(0, 0, 0): (1, 0)}
        for i, curve in enumerate(menus.values()):
            base = min(b*t-a*k for k, t in curve)
            offset += base
            options = [(k, b*t-a*k-base) for k, t in curve if b*t-a*k-base < b]
            nxt = {}
            for k, d in options:
                for (q, gap, n), (count, mask) in states.items():
                    if gap+d >= b:
                        continue
                    key = q+k, gap+d, n+int(d > 0)
                    ways, union = nxt.get(key, (0, 0))
                    nxt[key] = ways+count, union | mask | ((1 << i) if d else 0)
            states = nxt
        for r in targets:
            q = int(r["quota"])
            cost = Fraction(r["seconds"])/60
            lower = Fraction(offset+a*q, b)
            gap = b*(cost-lower)
            assert lower == Fraction(r["lower_seconds"])/60 and 0 < gap < b
            match = {n: data for (k, g, n), data in states.items() if k == q and g == gap}
            assert min(match) == 1 and max(match) <= gap
            for n, (count, mask) in sorted(match.items()):
                periods = [period for i, period in enumerate(menus) if mask & (1 << i)]
                yield dict(quota=q, price_minutes=price, lower_minutes=lower, minutes=cost,
                           scaled_excess=gap, overrides=n, count_vectors=count,
                           possible_periods=len(periods), periods=" ".join(periods))


def more_locations(menus, rows):
    """Find all extra single-override locations if the price is also a decision."""
    targets = {r["quota"]: r for r in rows if r["overrides"] == 1}
    # Minus the request count plays the role of the exception count.
    curves = [[(-k, t) for k, t in c] for c in menus.values()]
    found = {q: {} for q in targets}
    for p in breakpoints(curves):
        a, b = p.numerator, p.denominator
        base = {i: min(b*t-a*k for k, t in c) for i, c in menus.items()}
        tied = {i: [k for k, t in c if b*t-a*k == base[i]] for i, c in menus.items()}
        left = sum(min(v) for v in tied.values())
        right = sum(max(v) for v in tied.values())
        offset = sum(base.values())
        gap = {q: b*r["minutes"]-a*q-offset for q, r in targets.items()}
        flexible = {i: v for i, v in tied.items() if len(v) > 1}
        for i, curve in menus.items():
            lo, hi = left-min(tied[i]), right-max(tied[i])
            limit = hi + max(k for k, _ in curve)
            if not any(lo <= q <= limit for q in gap):
                continue
            # Bit j denotes a total of lo+j among all other periods.
            bits = 1
            for j, values in flexible.items():
                if i != j:
                    expanded = 0
                    for k in values:
                        expanded |= bits << (k-min(values))
                    bits = expanded
            for k, t in curve:
                d = b*t-a*k-base[i]
                if not d:
                    continue
                for q in gap:
                    if d == gap[q] and q >= lo+k and bits >> (q-k-lo) & 1:
                        found[q].setdefault(i, (p, k))

    extra = []
    all_locations = []
    for q, options in found.items():
        original = set(targets[q]["periods"].split())
        assert original <= options.keys()
        for period in sorted(options.keys()-original):
            price, k = options[period]
            extra.append(dict(quota=q, period=period, price_minutes=price, requests=k))
        all_locations.append(dict(quota=q, overrides=1, periods=" ".join(options)))
    return extra, all_locations


def covers(rows):
    """Which fixed pairs contain a permissible override for every unsupported quota?"""
    eligible = {}
    targets = set()
    for row in rows:
        targets.add(row["quota"])
        if row["overrides"] == 1:
            for period in row["periods"].split():
                eligible.setdefault(period, set()).add(row["quota"])
    largest = max(map(len, eligible.values()))
    assert largest < len(targets)
    for i, j in combinations(sorted(eligible), 2):
        a, b = eligible[i], eligible[j]
        if a | b == targets:
            yield dict(first=i, second=j, first_quotas=len(a), second_quotas=len(b),
                       either=len(a & b), total=len(targets), best_single=largest)


def main():
    with SOURCE.open(encoding="utf8", newline="") as f:
        rows = list(DictReader(f))
    result = []
    for model in sorted({r["model"] for r in rows}):
        data = [r for r in rows if r["model"] == model]
        study = list(compare(model, data))
        for record, original in zip(study, (r for r in data if r["fold"] == "joint"), strict=True):
            assert (record["minimum_overrides"] > 0) == (original["status"] == "unsupported")
        result.extend(study)
        print(model, len(study), "points,",
              sum(r["minimum_overrides"] < r["overrides_at_dual"] for r in study),
              "with strictly fewer overrides away from the best bound")
    menus, prices = dispatch_data()
    dispatch_rows = sorted(dispatch(menus, prices), key=lambda r: r["quota"])
    print(len(dispatch_rows), "dispatch outcomes across",
          len({r["quota"] for r in dispatch_rows}), "quotas")
    pairs = sorted(covers(dispatch_rows), key=lambda r: -r["either"])
    print(len(pairs), "pairs. Largest overlap:", pairs[0])
    extra, expanded = more_locations(menus, dispatch_rows)
    additional_pairs = sorted(covers(expanded), key=lambda r: -r["either"])
    print(len(extra), "additional locations across quotas,", len(additional_pairs),
          "pairs with flexible prices. Best single period:", additional_pairs[0]["best_single"])
    for name, table in [("common_prices", result), ("dispatch_overrides", dispatch_rows),
                        ("dispatch_pairs", pairs), ("dispatch_alternatives", extra),
                        ("dispatch_pairs_any_price", additional_pairs)]:
        with (HERE/"results"/(name+".csv")).open("w", encoding="utf8", newline="") as f:
            out = DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(table)


if __name__ == "__main__":
    main()
