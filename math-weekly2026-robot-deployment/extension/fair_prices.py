"""Lexicographically maximise the seven sorted promises under a normal-value cap."""
from csv import DictReader, writer
from decimal import Decimal
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results/extension"
UNIT = 10**12  # Exact for the decimals in menu.csv. 1 monetary unit is 10,000 CNY.


def ticks(s):
    amount = Decimal(s)*UNIT
    assert amount == int(amount)
    return int(amount)


def groups(d):
    rows = [[] for _ in range(7)]
    with (OUT/"menu.csv").open(encoding="utf-8", newline="") as file:
        for row in DictReader(file):
            if int(row["count"]) == d:
                rows[int(row["sector"])].append((ticks(row["normal"]), int(row["last_pct"])))
    return [[(r[0][0]-value, hi) for value, hi in r] for r in rows]


def frontier(choices, floors=(0,)*7):
    # A common continuation preserves the order of two sorted guarantee vectors.
    # It also preserves their price difference. Keep only strict record highs.
    states = [(0, ())]
    for offers, minimum in zip(choices, floors, strict=True):
        possible = [(cost+extra, vector+(level,)) for cost, vector in states
                    for extra, level in offers if level >= minimum]
        possible.sort(key=lambda t: (t[0], tuple(-x for x in sorted(t[1])), t[1]))
        states = []
        best = ()
        for cost, vector in possible:
            rank = tuple(sorted(vector))
            if rank > best:
                states.append((cost, vector))
                best = rank
    return states


def money(amount):
    return format(Decimal(amount)/UNIT, "f")


def run():
    with (OUT/"fair_prices.csv").open("w", encoding="utf-8", newline="") as file:
        out = writer(file, lineterminator="\n")
        out.writerow(["count", "min_cost", "lowest", *[f"sector_{i}" for i in range(7)]])
        for d in (1, 2):
            choices = groups(d)
            states = frontier(choices)
            for cost, vector in states:
                out.writerow([d, money(cost), min(vector), *vector])
            print(d, len(states), "prices", sum(any(x>y for x,y in zip(a,b))
                  for (_,a),(_,b) in zip(states, states[1:])), "transitions with a reduction")
            if d == 2:
                first = max(x for x in states if x[0] <= 150*UNIT)
                preserved = frontier(choices, first[1])
                for cap, options in [(150, states), (153, states), (153, preserved)]:
                    cost, vector = max(x for x in options if x[0] <= cap*UNIT)
                    print("cap", cap, money(cost), vector)
                print("minimum price to preserve earlier promises and guarantee 30%",
                      money(next(c for c, v in preserved if min(v)>=30)))


if __name__ == "__main__":
    run()
