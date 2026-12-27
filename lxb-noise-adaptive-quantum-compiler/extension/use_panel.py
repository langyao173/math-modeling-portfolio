"""Ask adaptive questions or decode a prewritten questionnaire. Requires only Python."""
import argparse
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]/"results/extension"


def fixed_counts(proof, errors):
    return [n+errors*b for n, b in zip(proof["base"], proof["extra"])]


def decode(proof, errors, ones):
    sizes = fixed_counts(proof, errors)
    if len(ones) != len(sizes) or any(not 0 <= k <= n for k, n in zip(ones, sizes)):
        raise ValueError("One count per comparison is required, within its repetition limit.")
    possible = []
    for word, routes in proof["usable"].items():
        flips = sum(n-k if bit == "1" else k for bit, k, n in zip(word, ones, sizes))
        if flips <= errors:
            possible.append(set(routes))
    if not possible:
        raise ValueError("Replies cannot come from a fixed input within the error allowance.")
    return min(set.intersection(*possible))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("family")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--questions", type=int, choices=range(6), help="Adaptive budget, at most one false reply")
    mode.add_argument("--fixed-errors", type=int, help="Prewritten questions, specified maximum errors")
    args = parser.parse_args()

    def load(name):
        rows = json.loads((OUT/f"e23_{name}.json").read_text(encoding="utf8"))
        for item in rows:
            if item["seed"] == args.seed and item["family"] == args.family:
                return item
        parser.error("Unknown program or map. See e23_panel.csv.")

    policy = load("trees")
    tests = policy["tests"]
    print("Keep the readings fixed. Use 0 for below the cut, 1 for at or above it.")
    print("Normalised error t = (readout error in percent - 0.44) / 5.56.")

    def label(j):
        wire, t = tests[j]
        return f"Wire {wire}, cut t = {t!r} (about {0.44+5.56*t:.7f}%)"

    if args.questions is not None:
        rank = policy["adaptive"][args.questions]
        while isinstance(rank, list):
            j, low, high = rank
            bit = input(label(j)+" [0/1] ").strip()
            if bit not in ("0", "1"):
                parser.error("Expected a binary reply.")
            rank = low if bit == "0" else high
    else:
        e = args.fixed_errors
        if e < 0:
            parser.error("The error allowance must be nonnegative.")
        proof = load("proofs")
        counts = fixed_counts(proof, e)
        for j, n in enumerate(counts):
            if n:
                print(f"{j+1}. {label(j)}, ask {n} time(s)")
        try:
            ones = [int(input(f"Test {j+1}, number of 1 replies (0 to {n}): ")) if n else 0
                    for j, n in enumerate(counts)]
            rank = decode(proof, e, ones)
        except ValueError as exc:
            parser.error(str(exc))
    print("Proxy rank", rank)


if __name__ == "__main__":
    main()
