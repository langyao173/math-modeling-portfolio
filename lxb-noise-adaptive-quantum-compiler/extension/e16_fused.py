"""Matched timings of complex and real noisy-circuit scoring on new error maps."""
from itertools import permutations
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from e15_clock import OUT, benchmarks, shuffled, make_roster, costs, training, allocate, network_plan, EPS
from pauli_score import fused_score

ARMS = ("original", "conditional", "fused2", "fused8")


def run(roster, backend, rule, prices, prior):
    start = perf_counter()
    if rule == "conditional":
        gaps = {n: round(pool[0][0]-pool[1][0], 12) for n, (pool, _) in roster.items()}
        counts = allocate(prices, prior, gaps, rule)
    else:
        counts = [8 if rule == "fused8" else 2]*len(roster)
    decisions = {}
    for k, (name, (pool, output)) in zip(counts, roster.items(), strict=True):
        calls = 0 if k == 1 else k
        assert len(pool) >= k
        channels = {}
        if rule.startswith("fused"):
            scores = [fused_score(x, backend, output, channels) for _, x in pool[:calls]]
        else:
            scores = [network_plan(x, backend, output).evaluate(channels) for _, x in pool[:calls]]
        pick = int(np.argmax(scores)) if calls else 0
        decisions[name] = k, pick, scores
    return perf_counter()-start, decisions


def main(suites):
    circuits = benchmarks(suites)
    prices, prior = costs(pd.read_csv(OUT/"e15_calibration.csv")), training()
    order = list(permutations(ARMS))
    np.random.default_rng(1321).shuffle(order)
    timings, selections, library = [], [], []
    for seed, sequence in enumerate(order, 1321):
        backend = shuffled(seed)
        start = perf_counter()
        roster = make_roster(circuits, backend)
        preparation = perf_counter()-start
        results = {}
        for position, method in enumerate(sequence):
            elapsed, results[method] = run(roster, backend, method, prices, prior)
            timings.append(dict(seed=seed, order=position, method=method, generation_s=preparation, seconds=elapsed))
        for name, (pool, output) in roster.items():
            channels = {}
            full = np.array([network_plan(x, backend, output).evaluate(channels) for _, x in pool])
            for rank, ((proxy, _), score) in enumerate(zip(pool, full)):
                library.append(dict(seed=seed, family=name, rank=rank+1, proxy=proxy, exact=score))
            for method, decisions in results.items():
                k, pick, scores = decisions[name]
                error = max((abs(a-b) for a, b in zip(scores, full)), default=0.)
                assert error <= EPS and abs(full[pick]-max(full[:k])) <= EPS
                loss = max(full)-full[pick]
                selections.append(dict(seed=seed, family=name, method=method, k=k, calls=len(scores),
                                       pick=pick+1, score=full[pick], maximum=max(full),
                                       loss=loss if loss > EPS else 0., miss=loss > EPS, error=error))
        print(seed, [(r["method"], round(r["seconds"], 3)) for r in timings[-4:]], flush=True)
    timing, detail = pd.DataFrame(timings), pd.DataFrame(selections)
    pair = timing.pivot(index="seed", columns="method", values="seconds")
    summary = detail.groupby("method").agg(calls=("calls","sum"), misses=("miss","sum"),
                                           mean_loss=("loss","mean"), worst=("loss","max"), error=("error","max"))
    summary["median_s"] = pair.median()
    summary["median_ratio"] = pair.div(pair.original, axis=0).median()
    summary["faster_maps"] = pair.lt(pair.original, axis=0).sum()
    print(summary.to_string())
    for name, data in [("timings", timing), ("decisions", detail), ("pools", pd.DataFrame(library)),
                       ("summary", summary.reset_index())]:
        data.to_csv(OUT/f"e16_{name}.csv", index=False, lineterminator="\n", float_format="%.16g")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
