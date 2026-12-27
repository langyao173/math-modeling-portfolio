"""Request-level menus and local paths for the frozen dispatch experiment."""
from collections import defaultdict
from fractions import Fraction
import csv
import json
from math import ceil, floor

from e6_quotas import ROOT, OUT, subsets, envelope


class Period:
    """One minimum driving time for each feasible set of request occurrences."""

    def __init__(self, snapshot):
        self.requests, states = subsets(snapshot)
        self.route = {m: option for m, (_, option) in states.items()}
        self.cost = {m: t//60 for m, (t, _) in states.items()}
        self.masks = defaultdict(list)
        for m in states:
            self.masks[m.bit_count()].append(m)
        self.n = max(self.masks)
        assert len(self.masks) == self.n+1
        self.best = [min(map(self.cost.get, self.masks[k])) for k in range(self.n+1)]
        self.cheapest = [[m for m in self.masks[k] if self.cost[m] == t]
                         for k, t in enumerate(self.best)]
        hull = envelope({k: (t,) for k, t in enumerate(self.best)})
        self.edges = []
        self.lower = [Fraction(0)]
        for l, h in zip(hull, hull[1:]):
            p = Fraction(self.best[h]-self.best[l], h-l)
            self.edges.append((p, l, h))
            self.lower.extend(self.best[l]+p*k for k in range(1, h-l+1))

    def nested(self):
        """Minimise maximum excess over the local lower hull under inclusion."""
        values = {0: (0, 0, 0)}
        for k in range(1, self.n+1):
            for m in self.masks[k]:
                gap = self.cost[m]-self.lower[k]
                options = []
                bits = m
                while bits:
                    bit = bits & -bits
                    bits -= bit
                    if m-bit in values:
                        largest, total, _ = values[m-bit]
                        options.append((max(largest, gap), total+gap, m-bit))
                if options:
                    values[m] = min(options)
        _, m = min((values[m], m) for m in self.masks[self.n] if m in values)
        result = [m]
        while m:
            m = values[m][2]
            result.append(m)
        return result[::-1]

    def checkpoints(self, allowed, single=False, save=False):
        """Visit hull vertices in order. Save withdrawals to break efficiency ties."""
        state = {0: (0, 0, [0])}
        edges = self.edges
        if single:
            # On the one-minute frontier, a price tie may be crossed without
            # using the cheapest mask at every collinear contact.
            edges = []
            for p, lo, hi in self.edges:
                if edges and edges[-1][0] == p:
                    lo = edges.pop()[1]
                edges.append((p, lo, hi))

        for p, lo, hi in edges:
            stage = {lo: state}
            for j in range(lo+1, hi+1):
                stage[j] = {}
                for m in self.masks[j]:
                    risk = self.cost[m]-self.lower[j]
                    fee = self.cost[m]-ceil(self.lower[j])
                    if fee > int(single) or (risk and (j == hi or not allowed)):
                        continue
                    for i in range(max(lo, j-(2 if single else 3)), j):
                        for old, (total, tie, path) in stage[i].items():
                            drops = (old & ~m).bit_count()+j-i-1
                            if drops > (1 if single else 2):
                                continue
                            if single:
                                # Temporarily add the next unit offer or withdraw
                                # an earlier one. The builder checks availability.
                                charge = fee
                                if j-i == 2:
                                    mid = min(self.cost[old]+ceil(p), self.cost[m]-floor(p))
                                    charge += mid-ceil(self.lower[i+1])
                                obj = total+drops+charge, tie+(drops if save else charge)
                            else:
                                if any(self.cost[old]+(k-i)*ceil(p) > ceil(self.lower[k])
                                       for k in range(i+1, j)):
                                    continue
                                obj = total+drops, tie+int(risk > 0)
                            candidate = *obj, path+[m]
                            if m not in stage[j] or candidate < stage[j][m]:
                                stage[j][m] = candidate
            state = stage[hi]
            assert state, (p, lo, hi)
        return min(state.values())[-1]


def menus():
    periods = {}
    for path in sorted((ROOT/"results/stage2/contest_replay").glob("*/snapshots.json")):
        run = path.parent.name.removesuffix("_myopic_mip")
        for i, s in enumerate(json.loads(path.read_text(encoding="utf8"))):
            periods[f"{run}/{i}"] = Period(s)
    with (OUT/"e6_quotas.csv").open(encoding="utf8") as f:
        old = {(r["run"]+"/"+r["period"], int(r["quota"])): int(r["exact"]) for r in csv.DictReader(f)}
    assert old == {(i, k): 60*t for i, case in periods.items() for k, t in enumerate(case.best)}
    return periods


def reference():
    with (OUT/"e6_pooled.csv").open(encoding="utf8") as f:
        times = {int(r["quota"]): int(r["exact"]) for r in csv.DictReader(f) if r["run"] == "all"}
    assert all(t % 60 == 0 for t in times.values())
    return [times[k]//60 for k in range(len(times))]


def write(name, rows):
    with (OUT/(name+".csv")).open("w", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def obstructions(periods):
    # Every withdrawal-free global path visits each local cardinality.
    key = "f16_e300_s11/15"
    case = periods[key]
    live = {0}
    rows = []
    for k in range(1, case.n+1):
        cheap = [m for m in case.masks[k] if case.cost[m] <= case.best[k]+10]
        live = {m for m in cheap if any(m & s == s for s in live)}
        rows.append(dict(period=key, count=k, minutes=case.best[k], candidates=len(cheap),
                         surviving=len(live), masks=" ".join(map(str, sorted(live)))))
    assert not live
    write("e8_obstruction", rows)
    # At exact pooled cost every selected local mask has gap strictly below one minute.
    # A period going from zero to at least three in one step forces two withdrawals.
    first = periods["f32_e300_s11/0"]
    assert first.best[:4] == [0, 6, 11, 15] and first.lower[1:3] == [5, 10]
    print("Local survivors at ten minutes", [r["surviving"] for r in rows])


if __name__ == "__main__":
    data = menus()
    print(len(data), "periods,", sum(len(p.cost) for p in data.values()), "feasible request sets")
    obstructions(data)
