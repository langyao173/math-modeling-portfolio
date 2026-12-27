"""Protect two-level threshold decisions against incorrect binary replies."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from itertools import combinations, permutations, product
import json
from pathlib import Path
from typing import NamedTuple


HERE = Path(__file__).resolve().parent
DATA = HERE/"results"
CIRCUITS = HERE.parent/"lxb-noise-adaptive-quantum-compiler/results/extension"


class Question(NamedTuple):
    axis: int
    cut: Fraction
    below: object
    above: object


def cases():
    study = json.loads((DATA/"chip_menu.json").read_text(encoding="utf-8"))
    for name, item in study["menus"].items():
        cuts = [Fraction(1, 10), *map(Fraction, item["cutoffs"]), Fraction(4, 5)]
        cells = [(i, {0: (a, b)}) for i, a, b in zip(item["rows"], cuts, cuts[1:])]
        yield "chip", name, "thermal", cells
    cells = defaultdict(list)
    with (CIRCUITS/"e19_leaves.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] not in ("none", "one", "adaptive"):
                continue
            box = {int(row[f"wire{i}"]): (Fraction(row[f"lo{i}"]), Fraction(row[f"hi{i}"]))
                   for i in (1, 2) if row[f"wire{i}"]}
            cells[row["seed"], row["family"], row["method"]].append((int(row["rank"]), box))
    with (CIRCUITS/"e19_alarms.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            seed, family = row["seed"], row["family"]
            # Resolve numerical ties in favour of the shallower rule.
            method = next(s for s in ("none", "one", "adaptive")
                          if float(row[s]) <= float(row["adaptive"])+1e-8)
            yield seed, family, method, cells[seed, family, method]


def lattice(cells):
    """One representative in each half-open cell. The upper extreme closes the last cell."""
    cuts = defaultdict(set)
    for _, box in cells:
        for axis, limits in box.items():
            cuts[axis].update(limits)
    axes = sorted(cuts)
    edges = [sorted(cuts[a]) for a in axes]
    points = {}
    for x in product(*(row[:-1] for row in edges)):
        p = dict(zip(axes, x))
        value, = [v for v, box in cells if all(a <= p[j] < b for j, (a, b) in box.items())]
        points[x] = value
    essential = []
    for j, edge in enumerate(edges):
        for l, r in zip(edge[:-2], edge[1:-1]):
            if any(points[x] != points[x[:j]+(r,)+x[j+1:]] for x in points if x[j] == l):
                essential.append((j, r))
    return axes, points, essential


def clean_tree(axes, points, tests, depth):
    if len(set(points.values())) == 1:
        return next(iter(points.values()))
    if depth == 0:
        return None
    for j, cut in tests:
        left = {x: v for x, v in points.items() if x[j] < cut}
        right = {x: v for x, v in points.items() if x[j] >= cut}
        if not left or not right:
            continue
        a = clean_tree(axes, left, tests, depth-1)
        b = clean_tree(axes, right, tests, depth-1)
        if a is not None and b is not None:
            return Question(axes[j], cut, a, b)
    return None


def obstruction(points):
    if len(set(points.values())) >= 3:
        return "three outputs"
    for x, y, z in permutations(points, 3):
        labels = points[x], points[y], points[z]
        if labels[0] == labels[2] != labels[1] and all(
                min(a, c) <= b <= max(a, c) for a, b, c in zip(x, y, z)):
            return "middle changes"
    raise AssertionError("Missing lower-bound triple")


def ask(tree, errors, answer):
    """Repeat a comparison until one side exceeds the remaining error allowance."""
    while isinstance(tree, Question):
        yes = no = 0
        while max(yes, no) <= errors:
            if answer(tree.axis, tree.cut):
                yes += 1
            else:
                no += 1
        errors -= min(yes, no)
        tree = tree.below if yes > no else tree.above
    return tree


def exercise(tree, axes, points, errors, limit):
    """Try every error pattern up to two changes, allowing an early stop."""
    longest = 0
    for x, value in points.items():
        state = dict(zip(axes, x))
        for flips in (p for n in range(errors+1) for p in combinations(range(limit), n)):
            used = 0

            def answer(axis, cut):
                nonlocal used
                used += 1
                return (state[axis] < cut) != (used-1 in flips)

            assert ask(tree, errors, answer) == value
            longest = max(longest, used)
    assert longest == limit


def analyse():
    rows = []
    for source, name, policy, cells in cases():
        axes, points, tests = lattice(cells)
        depth = min(len(tests), 2)
        tree = clean_tree(axes, points, tests, depth)
        assert tree is not None
        reason = ["constant", "two outputs", None][depth]
        if depth == 2:
            reason = obstruction(points)
        for errors in range(3):
            adaptive = (depth+1)*errors+depth if depth else 0
            exercise(tree, axes, points, errors, adaptive)
            rows.append(dict(source=source, name=name, method=policy, distinct=len(set(points.values())),
                             thresholds=len(tests), proof=reason, errors=errors, adaptive=adaptive,
                             fixed=(2*errors+1)*len(tests)))
    with (DATA/"reliable_answers.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--errors", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--chip", metavar="MENU")
    mode.add_argument("--wire", nargs=2, metavar=("SEED", "FAMILY"))
    args = parser.parse_args()
    if args.errors < 0:
        parser.error("The number of errors must be nonnegative.")
    if not (args.chip or args.wire):
        analyse()
        return
    target = ("chip", args.chip) if args.chip else tuple(args.wire)
    for source, name, _, cells in cases():
        if (source, name) == target:
            axes, points, tests = lattice(cells)
            tree = clean_tree(axes, points, tests, min(len(tests), 2))
            break
    else:
        parser.error("Unknown menu or program. See results/reliable_answers.csv.")

    def answer(axis, cut):
        if args.chip:
            prompt = f"Is the thermal weight report below {float(100*cut):.10f}%?"
        else:
            prompt = f"Is the error of wire {axis} below {0.44+5.56*float(cut):.10f}%?"
        while True:
            reply = input(prompt+" [y/n] ").strip().lower()
            if reply in ("y", "n"):
                return reply == "y"

    print("Hold all readings fixed. Displayed percentages are rounded.")
    result = ask(tree, args.errors, answer)
    print("Archive row" if args.chip else "Proxy rank", result)


if __name__ == "__main__":
    main()
