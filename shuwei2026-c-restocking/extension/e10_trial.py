"""Read a pilot's decision probabilities without optimising again. Only Python required."""
import argparse
import csv
from math import isclose
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "extension"
PAIRS = ("00", "01", "02", "11", "12", "22")


def policy(budget, hard=False):
    """Mix adjacent optimal plans. Under an individual cap, use the largest feasible step."""
    if not 0 <= budget <= 27:
        raise ValueError("The budget must be in [0, 27].")
    name = "e9_hard.csv" if hard else "e9_choices.csv"
    weights = {}
    with (OUT / name).open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            weights.setdefault(float(row["budget"]), {})[row["plan"]] = float(row["probability"])
    low = max(b for b in weights if b <= budget)
    high = low if hard else min(b for b in weights if b >= budget)
    t = 0 if low == high else (budget-low)/(high-low)
    x = {key: (1-t)*weights[low].get(key, 0) + t*weights[high].get(key, 0)
         for key in sorted(weights[low].keys() | weights[high].keys())}
    assert isclose(sum(x.values()), 1, abs_tol=1e-9) and min(x.values()) >= -1e-10
    direct = {k: v for k, v in x.items() if not k.isdigit()}
    pilot = {k: v for k, v in x.items() if k.isdigit()}
    start = sum(pilot.values())
    # Only one pair is observed. Its own marginal continuation probability suffices.
    more = {s: sum(v for k, v in pilot.items() if k[i] == "1")/start
            for i, s in enumerate(PAIRS)} if start else {}
    return direct, start, more


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("budget", type=float, help="Simulation calls, 0 to 27")
    cli.add_argument("--hard", action="store_true", help="Cap each individual deployment")
    args = cli.parse_args()
    direct, start, more = policy(args.budget, args.hard)
    for name, chance in direct.items():
        print(f"Use {name} without trials: {chance:.9f}")
    print(f"Run the first two rounds: {start:.9f}")
    if more:
        print("0 FROZEN, 1 RO-bma-static, 2 RO-feat-static")
        for pair, prob in more.items():
            print(f"Run round three given pair {pair}: {prob:.9f}")
        print("Choose the highest mean across all pilot rounds, breaking ties by the smaller index.")
