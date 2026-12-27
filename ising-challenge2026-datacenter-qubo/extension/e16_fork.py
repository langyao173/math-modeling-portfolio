"""A lower bound for a common starting schedule under two possible power changes."""
import json

import numpy as np

from e11_quote import CENT, OUT, job_data, recover
from e14_revisions import SCALE, exclude, increments, network, passes, restricted
from e15_ramps import SHORT, changes, load, write


def rule_out(cases, sizes, price, permitted, name):
    """Disallow a branch at the first cap. Price each violation at one dollar."""
    q, prices, u = (price[k] for k in ("denominator", "prices", "multipliers"))
    assert all(type(t) is int for t in [q, *prices, *u]) and len(u) == 2
    assert min(u) >= q > 0 and max(map(abs, prices)) <= q
    duals, suffix = [], []
    for j, (cap, _, _, _, stages) in enumerate(cases):
        terms = increments(sizes, prices, u[j], 1-2*j)
        suffix.append(passes(cap, stages, np.zeros_like(terms))[1])
        if j == 0:
            # A forbidden path may reduce the priced minimum. Its presence
            # cannot raise the lower bound for any permitted schedule.
            for group, allowed in permitted.items():
                for k in range(sizes[group]+1):
                    if k not in allowed:
                        terms[group, k] += SCALE
        duals.append(passes(cap, stages, terms))
    proof = exclude(cases, u, duals, q*SCALE, 99, suffix, permitted)
    return [dict(branch=name, first=cases[0][0], second=cases[1][0], **r) for r in proof]


def main():
    _, groups, jobs, hours = job_data()
    sizes = [int(g["size"]) for g in groups]
    assert (sizes[67], sizes[76]) == (2, 1)
    original = json.loads((OUT/"e14_witness.json").read_text(encoding="utf8"))
    next_price = json.loads((OUT/"e16_prices.json").read_text(encoding="utf8"))
    t = original["threshold"]
    assert next_price["caps"] == [t-1, t+SHORT]
    space = network(groups, hours)
    first, small, large = [restricted(cap, space) for cap in (t-1, t, t+SHORT)]

    # Each pair has a solution with 99 or fewer changes when solved separately.
    # Move two jobs in group 67 and one in group 69 to change the starting plan.
    a = list(original["before"])
    other = a.copy()
    other[67] += 2
    other[69] -= 1
    b = original["after"]
    c = dict(load("e15_ramps"))[t+SHORT]
    plans = [a, other, b, c]
    panel = []
    for name, x, case in zip(("A", "A2", "B", "C"), plans, (first, first, small, large)):
        _, power, risk = recover({f"g{i}": v for i, v in enumerate(x)}, groups, jobs, hours)
        assert max(power) <= case[0] and case[1] <= risk <= case[1]+CENT
        panel.append(dict(plan=name, cap=case[0], peak=max(power), risk=str(risk),
                          excess_usd=float(risk-case[1]), count67=x[67], count76=x[76],
                          edits_to_B=changes(x, b), edits_to_C=changes(x, c),
                          counts=" ".join(map(str, x))))
    assert changes(a, b) == changes(other, c) == 99 and changes(b, c) <= 99
    write("e16_pairs", panel)
    proof = []
    for pair, price, conditions, label in [
        ((first, small), original, {67: (1, 2)}, "B_positive_67"),
        ((first, small), original, {67: (0,), 76: (0,)}, "B_zero_67_zero_76"),
        ((first, large), next_price, {67: (0,), 76: (1,)}, "C_zero_67_one_76"),
    ]:
        print(label, flush=True)
        proof.extend(rule_out(pair, sizes, price, conditions, label))
    write("e16_exclusions", proof)


if __name__ == "__main__":
    main()
