"""Compile all E4 inputs again and score each candidate by local channel contraction."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from e4_selection_headroom import C, ROOT, OUT, CompetitionBackend, make_compiler, candidate_pool, exact_success
from channel_network import network_success
from noise_adaptive_hackathon.benchmarks.io import load_benchmark


def main(suites):
    old = pd.read_csv(OUT / "e4_candidate_pool.csv.gz")
    rows, checks = [], []
    for (suite, name), g in old.groupby(["suite", "benchmark"]):
        root = ROOT if suite == "public" else suites / suite
        b = load_benchmark(root / "benchmarks/track_a/public" / name)
        size = b.metadata["backend_size_class"]
        path = ROOT / "backends" / size / (b.metadata["backend_snapshot_id"] + ".json")
        backend = CompetitionBackend.parse_obj(json.loads(path.read_text()))
        pool = candidate_pool(make_compiler(), b.circuit, backend, seed=7)
        scores = [C._candidate_score(c.circuit, backend) for c in pool]
        same = len(g) == len(pool) and np.allclose(g.log_rel_proxy, scores, rtol=0, atol=1e-10)
        # Compare the two evaluators on one narrow circuit per input when affordable.
        narrow = min(range(len(pool)), key=lambda i: len(pool[i].circuit.all_qubits()))
        for j, c in enumerate(pool):
            x = c.circuit
            count = len(x.all_qubits())
            success, peak, work = network_success(x, backend, b.expected_output_rule, profile=True)
            if not -1e-10 <= success <= 1+1e-10:
                raise ValueError((b.name, j, success))
            if j == narrow and count <= 9:
                dense = exact_success(x, backend, b.expected_output_rule)
                checks.append(dict(suite=suite, benchmark=name, candidate=j, qubits=count,
                                   dense=dense, tensor=success, difference=abs(dense-success)))
                np.testing.assert_allclose(dense, success, rtol=0, atol=1e-10)
            rows.append(dict(suite=suite, benchmark=name, backend=size, family=b.family, candidate=j,
                             old_complete=g.exact.notna().all(), same_proxy_sequence=same,
                             log_rel_proxy=scores[j], two_qubit=C.count_two_qubit_gates(x), exact=success,
                             qubits=count, peak_elements=peak, estimated_flops=work))
        print(suite, name, len(pool), "scored", flush=True)
    for label, records in [("networks", rows), ("overlap", checks)]:
        pd.DataFrame(records).to_csv(OUT / f"e8_{label}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
