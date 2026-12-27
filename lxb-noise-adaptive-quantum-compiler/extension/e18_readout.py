"""Compile success tables at the endpoints of every active readout channel."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from e15_clock import OUT, EPS, benchmarks, shuffled, make_roster, network_plan
from pauli_score import fused_score


def interpolate(wires, table, errors, lo, hi):
    value = table
    for wire in wires:
        t = (errors[wire]-lo)/(hi-lo)
        value = (1-t)*value[0]+t*value[1]
    return value


def main(suites, out):
    programs = benchmarks(suites)
    rows = []
    out.mkdir(exist_ok=True)
    for first in range(1345, 1369, 4):
        block = {}
        for seed in range(first, first+4):
            backend = shuffled(seed)
            lo, hi = min(backend.readout_error.values()), max(backend.readout_error.values())
            nominal = np.array([backend.readout(w) for w in range(backend.num_qubits)])
            roster = make_roster(programs, backend)
            for family, (pool, rule) in roster.items():
                prefix = f"{seed}_{family}"
                channels, reference = {}, {}
                wires, tables = [], []
                for rank, (proxy, circuit) in enumerate(pool, 1):
                    active, table, raw_peak, peak = fused_score(circuit, backend, rule, channels, readout_bounds=(lo, hi))
                    value = interpolate(active, table, nominal, lo, hi)
                    direct = fused_score(circuit, backend, rule, channels, bounded=True)
                    assert abs(value-direct) <= EPS
                    # A separate complex contraction checks the first and last routes.
                    check = None
                    if rank in (1, len(pool)):
                        check = abs(value-network_plan(circuit, backend, rule).evaluate(reference))
                        assert check <= EPS
                    assert len(set(active)) == len(active) and np.all((0 <= table) & (table <= 1))
                    wires.append(active)
                    tables.append(table)
                    rows.append(dict(seed=seed, family=family, rank=rank, proxy=proxy,
                                     low=lo, high=hi, nominal=value, active=len(active),
                                     initial_peak=raw_peak, peak=peak,
                                     interpolation_error=abs(value-direct), network_error=check))
                block[prefix+"_wires"] = np.array(wires, dtype=np.int16)
                block[prefix+"_corners"] = np.stack(tables)
            print(seed, len(rows), flush=True)
        np.savez_compressed(out/f"e18_{first}.npz", **block)
    pd.DataFrame(rows).to_csv(out/"e18_roster.csv", index=False, lineterminator="\n",
                              float_format="%.17g")


if __name__ == "__main__":
    main(Path(sys.argv[1]), OUT)
