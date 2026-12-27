"""Switch only the fusion of wire segments on and off on the E15 calibration maps."""
from itertools import permutations
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from e15_clock import OUT, benchmarks, shuffled, make_roster, network_plan, EPS
from pauli_score import fused_score


def evaluate(roster, backend, mode):
    scores = []
    start = perf_counter()
    for pool, output in roster.values():
        channels = {}
        for _, x in pool[:2]:
            if mode == "original":
                value = network_plan(x, backend, output).evaluate(channels)
            else:
                value = fused_score(x, backend, output, channels, fuse=mode=="fused")
            scores.append(value)
    return perf_counter()-start, np.array(scores)


def main(suites):
    circuits = benchmarks(suites)
    order = list(permutations(["original", "separate", "fused"]))*2
    np.random.default_rng(1285).shuffle(order)
    rows = []
    for seed, sequence in enumerate(order, 1285):
        backend = shuffled(seed)
        roster = make_roster(circuits, backend)
        results = {m: evaluate(roster, backend, m) for m in sequence}
        for i, (mode, (elapsed, scores)) in enumerate(results.items()):
            err = max(abs(scores-results["original"][1]))
            assert len(scores) == 22 and err <= EPS
            rows.append(dict(seed=seed, method=mode, order=i, seconds=elapsed, max_error=err))
        print(seed, [round(t, 3) for t, _ in results.values()], flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"e17_ablation.csv", index=False, lineterminator="\n", float_format="%.16g")
    times = frame.pivot(index="seed", columns="method", values="seconds")
    print(times.median().to_dict(), "fraction", (times.fused/times.separate).median(),
          "faster", sum(times.fused < times.separate), "error", frame.max_error.max())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
