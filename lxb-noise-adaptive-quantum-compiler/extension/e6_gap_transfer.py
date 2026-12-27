"""Fresh Track A pools for the frozen proxy-gap rule. Run from this project."""
import json
import sys

import pandas as pd

from e4_selection_headroom import C, ROOT, OUT, CompetitionBackend, make_compiler, candidate_pool, exact_success
from channel_network import network_success
from noise_adaptive_hackathon.benchmarks.io import load_benchmark
from noise_adaptive_hackathon.benchmarks.track_a import generate_track_a_benchmark, TRACK_A_FAMILIES

SEEDS = (303, 404, 505, 606)
WIDTHS = (6, 7)
BACKENDS = ("small", "medium")


def circuits(stage):
    seen = {}
    for folder in sorted((ROOT / "benchmarks/track_a/public").iterdir()):
        b = load_benchmark(folder)
        seen[b.circuit.freeze()] = b.name
    roster, fresh = [], []
    for width in WIDTHS:
        for family in TRACK_A_FAMILIES:
            if stage == "e7":
                for seed in SEEDS:
                    old = generate_track_a_benchmark(family, width, seed)
                    seen[old.circuit.freeze()] = old.name
            for seed in SEEDS if stage == "e6" else (707, 808, 909, 1010):
                b = generate_track_a_benchmark(family, width, seed)
                frozen = b.circuit.freeze()
                roster.append(dict(benchmark=b.name, width=width, family=family, seed=seed,
                                   duplicate_of=seen.get(frozen, "")))
                if frozen not in seen:
                    seen[frozen] = b.name
                    fresh.append(b)
    pd.DataFrame(roster).to_csv(OUT / f"{stage}_generation.csv", index=False, lineterminator="\n")
    return fresh


def run(size, stage, fresh, rotate):
    path = ROOT / "backends" / size / f"{size}_snapshot_a.json"
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    label = size + ("_rotated" if rotate else "")
    if rotate:
        for field in ("two_qubit_error", "readout_error"):
            errors = snapshot[field]
            values = list(errors.values())
            snapshot[field] = dict(zip(errors, values[1:] + values[:1]))
    backend = CompetitionBackend.parse_obj(snapshot)
    rows = []
    for b in fresh:
        pool = candidate_pool(make_compiler(), b.circuit, backend, seed=7)
        for j, candidate in enumerate(pool):
            x = candidate.circuit
            # Contract the circuit locally for the relabelled loop with a 13-wire routing detour.
            evaluate = network_success if label == "medium_rotated" else exact_success
            score = evaluate(x, backend, b.expected_output_rule)
            if score is None:
                raise ValueError(f"{b.name} candidate {j} cannot be scored exactly")
            rows.append(dict(suite=label, benchmark=b.name, family=b.family, candidate=j, exact=score,
                             log_rel_proxy=C._candidate_score(x, backend), two_qubit=C.count_two_qubit_gates(x),
                             source=getattr(candidate, "name", getattr(candidate, "label", ""))))
        print(label, b.name, len(pool), "candidates", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"{stage}_{label}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["e7"]):
        raise SystemExit("Usage: python extension/e6_gap_transfer.py [e7]")
    stage = "e7" if sys.argv[1:] else "e6"
    fresh = circuits(stage)
    for rotate in ([False, True] if stage == "e7" else [False]):
        for size in BACKENDS:
            run(size, stage, fresh, rotate)
