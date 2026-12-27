"""Rank experiments, opportunity costs and transfer to omitted duration mappings."""
import json

import numpy as np
import pandas as pd

from e7_stop_on_agreement import OUT, cases
from e11_comparisons import Histories, NAMES, RULES, minimax

HERE = OUT/"comparisons"
DUEL = {"03": {"03": 0, "30": 1}, "30": {"03": 1, "30": 2}}
STATIC = dict(deploy=range(3))
OPENING = dict(opening=((0, 1, 2),)*2)


def write(rows, name):
    pd.DataFrame(rows).to_csv(HERE/(name+".csv"), index=False, float_format="%.14g", lineterminator="\n")


def evaluate(H, p, r, draw):
    points = [H.performance(tree, p, r) for _, tree in draw]
    return [sum(w*score for (w, _), score in zip(draw, entries)) for entries in zip(*points)]


def main():
    HERE.mkdir(exist_ok=True)
    conditions, utilities = zip(*cases())
    H = Histories()
    p, r = H.outcomes(np.stack(utilities))
    print(len(H.histories), "histories", len(H.schedule_names), "fixed schedules")
    summary, details, transfer, openings, policies = [], [], [], [], {}

    def record(rule, cap, result):
        risk, cost, chances = evaluate(H, p, r, result["draw"])
        assert abs(risk.max()-result["value"]) < 1e-9 and cost.max() < 3*cap+1e-10
        summary.append(dict(rule=rule, cap=3*cap, regret=risk.max(), mean=risk.mean(),
                            lower=result.get("lower"), mean_calls=cost.mean(), max_mean_calls=cost.max(),
                            support=len(result["draw"])))
        for i, condition in enumerate(conditions):
            details.append(dict(rule=rule, cap=3*cap, **condition, regret=risk[i], calls=cost[i],
                                weight=result.get("prior", [None]*len(p.T))[i],
                                **dict(zip(NAMES, chances[i]))))
        policies[f"{rule}_{3*cap}"] = result

    for cap in (0, 2, 3, 4, 5, 6, 7, 8):
        result = minimax(H, p, r, cap)
        record("adaptive", cap, result)
        restricted = minimax(H, p, r, cap, **STATIC)
        record("static_final", cap, restricted)
        record("fixed", cap, minimax(H, p, r, cap, fixed=True))
        record("pairs", cap, minimax(H, p, r, cap, sizes=[2]))
        record("static_tests", cap, minimax(H, p, r, cap, probes=range(3)))
        print(3*cap, result["value"], flush=True)
    for cap in (6, 8):
        record("two_initial_triples", cap, minimax(H, p, r, cap, **OPENING))
    record("two_duels", 4, dict(draw=[(1., DUEL)], value=H.performance(DUEL, p, r)[0].max()))
    for j in RULES:
        keep = [k for k in RULES if k != j]
        for role in ("probes", "deploy"):
            record(f"exclude_{role}_{j}", 8, minimax(H, p, r, 8, **{role: keep}))

    # Compare all forced first decisions with the least-favourable prior.
    prior = np.array(policies["static_final_24"]["prior"])
    for m in H.menus:
        bound, _ = H.choice(r, prior, 8, opening=(m,))
        openings.append(dict(first="".join(map(str, m)), risk=bound))
    for j, value in enumerate(prior@r[0]):
        openings.append(dict(first=f"deploy_{j}", risk=value))

    for g in range(5):
        train = [i for i in range(10) if i % 5 != g]
        for key, spec in [("static_final", STATIC), ("fixed", dict(fixed=True)),
                          ("pairs", dict(sizes=[2])), ("static_tests", dict(probes=range(3)))]:
            fit = minimax(H, p, r, 8, train=train, **spec)
            for i in (g, g+5):
                transfer.append(dict(rule=key, **conditions[i], fitted=fit["value"],
                                     omitted=fit["regret"][i]))
    write(summary, "summary")
    write(details, "conditions")
    write(transfer, "omitted")
    write(openings, "first")
    (HERE/"policies.json").write_text(json.dumps(policies, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
