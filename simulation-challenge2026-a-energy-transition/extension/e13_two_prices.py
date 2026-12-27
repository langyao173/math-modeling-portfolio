"""Find a fixed priority vector under two different scarcity pricing mechanisms."""
from itertools import product
import numpy as np
import pandas as pd

from e9_scenario_cuts import OUT, SETTINGS, AXES, FIELDS, TOL, evaluator
from e12_price_rule import compare

CONDITIONS = ["price"] + AXES


def local_menu():
    # Local grid around the E11 and E12 decisions. All numbers are dyadic.
    return [(v/32, 2., 1., f/32, c/8, g/16) for v, f, c, g in
            product(range(32, 41), range(36, 45), range(10, 15), range(14, 21))]


def record(action, case, change):
    return dict(zip(SETTINGS + CONDITIONS + FIELDS, (*action, *case, *change)))


def search(actions, cases, calculate, warm):
    # The largest change already seen bounds the worst case from below.
    # All actions are challenged at every new cut until they become infeasible.
    bounds = {}
    active = set(actions)
    witness, used, rounds = {}, set(), []
    for case in warm:
        assert case in cases

    def cut(case):
        if case in used:
            return
        used.add(case)
        for a in sorted(active):
            delta = calculate(a, case)
            if (delta[:3] > TOL).any():
                active.remove(a)
                witness[a] = record(a, case, delta)
            elif a not in bounds or bounds[a] < delta[-1]:
                bounds[a] = delta[-1]
                witness[a] = record(a, case, delta)
        print("cut", len(used), case, "remaining", len(active), flush=True)

    for case in warm:
        cut(case)
    while active:
        a = min(active, key=lambda p: (bounds[p], p))
        bound = bounds[a]
        # Stop a failed candidate at its first counterexample. A feasible
        # candidate must visit every condition before it can be accepted.
        tested = []
        for case in cases:
            delta = calculate(a, case)
            tested.append(delta)
            if (delta[:3] > TOL).any():
                cut(case)
                assert a not in active
                break
        feasible = a in active
        upper = max(x[-1] for x in tested) if feasible else np.nan
        rounds.append(dict(zip(SETTINGS, a), lower=bound, feasible=feasible, tested=len(tested), upper=upper))
        if feasible and upper == bound:
            assert len(witness) == len(actions)
            for w in witness.values():
                assert (np.array([w[f] for f in FIELDS[:3]]) > TOL).any() or w[FIELDS[-1]] >= upper
            return a, [witness[p] for p in actions], rounds, [record(a, s, y) for s, y in zip(cases, tested)]
        if feasible:
            cut(cases[np.argmax([y[-1] for y in tested])])
            assert bounds[a] > bound
    raise ValueError("No feasible priority vector in menu")


def main():
    lags = pd.read_csv(OUT/"e7_choices.csv").query("scenario=='policy'").set_index("cell")
    modes = {p: evaluator(lags.representative, mechanisms={"market_price_rule":p}) for p in ["step","smooth"]}

    def calculate(a, case):
        price, *axes = case
        return modes[price][0](a, tuple(axes))

    # Three binding cases in E12 followed by the most delayed regime's corners.
    warm = [("smooth",5,13/16,13/16), ("smooth",5,0.,3/16), ("step",5,1.,13/16)]
    warm += list(product(modes,[5],[0.,1.],[0.,1.]))
    grid = [k/16 for k in range(17)]
    cases = list(product(modes,range(5,-1,-1),grid,grid))
    assert len(set(cases)) == 3468
    best, proof, rounds, panel = search(local_menu(), cases, calculate, warm)
    count = sum(len(cache) for _,cache in modes.values())
    print("best", best, "runs", count, "worst", rounds[-1]["upper"], flush=True)
    for tag, rows in [("witnesses",proof),("bounds",rounds),("panel",panel)]:
        pd.DataFrame(rows).to_csv(OUT/f"e13_{tag}.csv", index=False, float_format="%.15g", lineterminator="\n")
    df = pd.DataFrame(panel)
    print(compare(df.query("price=='step'"), df.query("price=='smooth'"))[0].to_string(index=False),flush=True)
    # This half-mesh shift is evaluated only after the action is fixed.
    mids = [(k+.5)/16 for k in range(16)]
    shifted = []
    for cell in range(6):
        for s in product(modes,[cell],mids,mids):
            shifted.append(record(best, s, calculate(best, s)))
        print("midpoints", cell, len(shifted), flush=True)
    table = pd.DataFrame(shifted)
    table.to_csv(OUT/"e13_midpoints.csv", index=False, float_format="%.15g", lineterminator="\n")
    print(table.groupby(["price","cell"])[FIELDS].max().to_string())


if __name__ == "__main__":
    main()
