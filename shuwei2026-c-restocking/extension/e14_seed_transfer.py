"""Rotate held-out seed IDs together across all duration maps and environment pools."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from e7_stop_on_agreement import cases
from e11_comparisons import Histories, minimax
from e12_decisions import HERE, OUT, DUEL, STATIC, evaluate, write


def old_menu(u):
    # The earlier hard cap permits either a direct deployment or two trials
    # of all three static rules with a pooled-utility decision.
    n = u.shape[1]
    a, b = np.triu_indices(n, 1)
    mean = u.mean(1)
    trial = []
    for pool in u:
        observed = pool[a]+pool[b]
        chosen = observed[:, :3].argmax(1)
        trial.append((pool.sum(0)[chosen]-observed[np.arange(len(a)), chosen]).mean()/(n-2))
    return mean.max(1, keepdims=True)-np.column_stack([mean, trial])


def legacy(training, held):
    r = old_menu(training)
    n, m = r.shape
    fit = linprog(np.r_[np.zeros(m), 1.], A_ub=np.c_[r, -np.ones(n)], b_ub=np.zeros(n),
                  A_eq=[np.r_[np.ones(m), 0.]], b_eq=[1.],
                  bounds=[(0, None)]*m+[(None, None)], method="highs-ds")
    assert fit.success
    return old_menu(held)@fit.x[:-1], np.full(n, 18*fit.x[-2])


def main():
    HERE.mkdir(exist_ok=True)
    conditions, data = zip(*cases())
    utilities = np.stack(data)
    seeds = []
    for split in ("validation", "test"):
        df = pd.read_csv(OUT/f"e1_trials_{split}.csv.gz")
        seeds.extend(tuple(sorted(g.seed.unique())) for _, g in df.groupby(["alpha", "beta"]))
    assert len(set(seeds)) == 1 and len(seeds[0]) == 300
    fold = np.random.default_rng(20261227).permutation(300) % 5
    write(dict(seed=seeds[0], fold=fold), "seed_folds")
    H = Histories()
    rows = []
    for f in range(5):
        train, test = utilities[:, fold != f], utilities[:, fold == f]
        p, r = H.outcomes(train)
        pt, rt = H.outcomes(test)
        scored = {"old_menu": legacy(train, test),
                  "two_duels": H.performance(DUEL, pt, rt)[:2]}
        for name, spec in [("adaptive", STATIC), ("fixed", dict(fixed=True)),
                           ("static_tests", dict(probes=range(3))), ("pairs", dict(sizes=[2]))]:
            policy = minimax(H, p, r, 8, **spec)
            scored[name] = evaluate(H, pt, rt, policy["draw"])[:2]
        for name, (regret, cost) in scored.items():
            rows.extend(dict(fold=f, **condition, rule=name, regret=regret[i], calls=cost[i])
                        for i, condition in enumerate(conditions))
        print("Held seed block", f, flush=True)
    write(rows, "seed_results")
    grouped = pd.DataFrame(rows).groupby(["rule", "split", "alpha", "beta"])[["regret", "calls"]].mean()
    write(grouped.reset_index(), "seed_means")
    print(grouped.groupby(level="rule").regret.agg(["mean", "max"]).to_string())


if __name__ == "__main__":
    main()
