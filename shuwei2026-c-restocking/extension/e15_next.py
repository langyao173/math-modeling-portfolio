"""Look up the next comparison from a chronological list of best-first rank strings."""
import argparse
import csv
from fractions import Fraction as F
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]/"results/extension/comparisons"
RULES = ["FROZEN", "RO-bma-static", "RO-feat-static", "RO-feat-learn", "EDD-median"]


def card():
    study = json.loads((HERE/"exact.json").read_text())
    weights = list(map(F, study["weights"]))

    def descend(prefix, trees):
        spent = 3*sum(map(len, prefix))
        assert spent <= 24
        if isinstance(trees[0], int):
            assert all(isinstance(t, int) and t in (0, 1, 2) for t in trees)
            probability = [sum((w for w, i in zip(weights, trees) if i == j), F(0)) for j in range(3)]
            assert sum(probability) == 1
            yield prefix, spent, "", probability
        else:
            assert all(t.keys() == trees[0].keys() for t in trees)
            yield prefix, spent, next(iter(trees[0])), []
            for rank in trees[0]:
                yield from descend(prefix+(rank,), [t[rank] for t in trees])

    return {h: (n, m, w) for h, n, m, w in descend((), study["trees"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="0 FROZEN, 1 RO-bma-static, "
                                     "2 RO-feat-static, 3 RO-feat-learn, 4 EDD-median")
    parser.add_argument("ranking", nargs="*", help="Example: 03 30 0413")
    parser.add_argument("--export", action="store_true", help="Write all reachable histories as CSV")
    args = parser.parse_args()
    lookup = card()
    if args.export:
        with (HERE/"card.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["history", "calls", "next", "p0", "p1", "p2"])
            for h, (spent, menu, prob) in lookup.items():
                writer.writerow(["start"+"".join(" "+rank for rank in h), spent,
                                 "compare "+menu if menu else "deploy",
                                 *([f"{float(w):.12f}" for w in prob] if prob else [""]*3)])
        print(len(lookup), "reachable histories")
        return
    h = tuple(args.ranking)
    if h not in lookup:
        parser.error("No such history. Enter one best-first order per requested menu, keeping leading zeros.")
    spent, menu, prob = lookup[h]
    print(f"Used {spent} of 24 calls.")
    if menu:
        print("Use a fresh common seed. Average the same three cases per rule.")
        print("Compare", ", ".join(f"{k} {RULES[int(k)]}" for k in menu))
    else:
        for j, weight in enumerate(prob):
            if weight:
                print(f"Deploy {RULES[j]} with probability {float(weight):.12f}.")


if __name__ == "__main__":
    main()
