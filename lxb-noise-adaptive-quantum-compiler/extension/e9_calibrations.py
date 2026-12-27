"""Perturb calibration maps on the same 11 QASMBench circuits, keeping each error histogram."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from e4_selection_headroom import C, ROOT, OUT, CompetitionBackend, make_compiler, candidate_pool
from channel_network import network_success
from noise_adaptive_hackathon.benchmarks.io import load_benchmark


def shuffled(seed):
    path = ROOT / "backends/medium/medium_snapshot_a.json"
    snapshot = json.loads(path.read_text())
    rng = np.random.default_rng(seed)
    for key in ("two_qubit_error","readout_error"):
        items = snapshot[key]
        snapshot[key] = dict(zip(items,rng.permutation(list(items.values())).tolist()))
    return CompetitionBackend.parse_obj(snapshot)


def benchmarks(suites):
    bench = suites / "S2_qasmbench/benchmarks/track_a/public"
    circuits = [load_benchmark(b) for b in sorted(bench.iterdir())]
    assert len(circuits) == 11
    return circuits


def main(suites, stage="training"):
    circuits = benchmarks(suites)
    rows = []
    name, seeds = {"training":("e9_calibrations",range(1201,1213)),
                   "test":("e10_future_maps",range(1213,1237)),
                   "cost":("e11_cost_maps",range(1237,1261)),
                   "factor":("e12_paired",range(1237,1261)),
                   "frontier":("e13_frontier",range(1261,1285))}[stage]
    for seed in seeds:
        backend = shuffled(seed)
        for b in circuits:
            if stage == "factor" and b.expected_output_rule.rule_type == "bitstring":
                continue
            pool = candidate_pool(make_compiler(), b.circuit, backend, seed=7)
            for j,c in enumerate(pool):
                x = c.circuit
                factor = stage in ("factor","frontier")
                p, peak, flops = network_success(x,backend,b.expected_output_rule,profile=True,simplify=factor)
                original = {}
                if factor:
                    base, _, work = network_success(x,backend,b.expected_output_rule,profile=True)
                    assert abs(base-p) < 1e-10
                    original = dict(original_flops=work,absolute_error=abs(base-p))
                rows.append(dict(benchmark=f"{b.name}_map{seed}",family=b.name,seed=seed,candidate=j,
                                 log_rel_proxy=C._candidate_score(x,backend), two_qubit=C.count_two_qubit_gates(x),
                                 exact=p, peak_elements=peak, estimated_flops=flops,**original))
        print(seed,len(rows),flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv",index=False,lineterminator="\n")


if __name__ == "__main__":
    if sys.argv[2:] not in ([], ["test"], ["cost"], ["factor"], ["frontier"]):
        raise SystemExit("Usage: python extension/e9_calibrations.py SUITES [test|cost|factor|frontier]")
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv)>2 else "training")
