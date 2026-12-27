"""Audit information available to the archived controller in the 593 selected windows."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import problem3_frequency_response_optimization as model

OUT = ROOT / "results/extension"
XCOLS = [f"x_{h:02d}" for h in range(61)]
K = 30


def replay(source):
    # Source is the reconstructed results directory. Only numerical decisions
    # and per-event losses are retained here, never the underlying traces.
    model.P2 = source / "problem2"
    events = pd.read_csv(source / "problem3/trajectories/core_event_trajectories_h60.csv")
    events["window_start"] = pd.to_datetime(events.window_start)
    events["start_timestamp"] = pd.to_datetime(events.start_timestamp)
    assert len(events) == events.event_id.nunique() == 593
    offsets = model.trigger_offsets(events).set_index("event_id")
    original = pd.read_csv(ROOT / "results/problem3/tables/event_controller_metrics.csv")
    saved = original[original.controller == "Forecast-triggered Scenario MPC"].set_index("event_id")
    reference = original[original.controller == "No control"].set_index("event_id")
    solver, params = model.ScenarioMPCSolver(K), model.StorageParams()
    rows = []
    for _, event in events.iterrows():
        x = event[XCOLS].to_numpy(float)
        key = event.event_id
        info = offsets.loc[key]
        start = int(info.forecast_control_start_offset) if info.forecast_matched else 0
        threshold = event.theta_x_995
        ref_count = int((np.abs(x) > threshold).sum())
        assert ref_count == reference.at[key, "violation_minutes"]
        x_scen, weights, chosen = model.select_scenarios(event, events, K)
        same_ids = ";".join(chosen) == saved.at[key, "scenario_ids"]
        future = events[events.event_id.isin(chosen)].window_start >= event.window_start

        def evaluate(scenarios, probs, offset):
            u, _, status = solver.solve(scenarios, probs, event.ar1_a, params,
                                        threshold, event.theta_r_995, control_start=offset)
            if status != "solved":
                raise RuntimeError((key, status))
            controlled, act, _, _ = model.apply_sequence(x, u, event.ar1_a, params)
            return int((np.abs(controlled) > threshold).sum()), np.abs(act).sum()

        recorded = saved.at[key, "violation_minutes"]
        replayed, energy = evaluate(x_scen, weights, start)
        # The historical code starts unmatched events at offset zero.
        # Suppress these actions entirely to separate matching from action.
        strict = replayed if info.forecast_matched else ref_count
        # Hold activation at window opening in both arms. In one arm, only
        # earlier, nonoverlapping windows from the same source may be used.
        eligible = events[(events.source_id == event.source_id) &
                          (events.window_start + pd.Timedelta(minutes=60) < event.window_start)]
        oracle, previous, labelled_past = np.nan, np.nan, np.nan
        if len(eligible) >= K:
            oracle, _ = evaluate(x_scen, weights, 0)
            # Same past library as below, but original target descriptors.
            labelled, p, _ = model.select_scenarios(event, eligible, K)
            labelled_past, _ = evaluate(labelled, p, 0)
            library = eligible.sort_values("window_start")
            order = np.argsort(np.abs(library["x_00"].values - x[0]), kind="stable")[:K]
            sample = library.iloc[order][XCOLS].to_numpy()
            previous, _ = evaluate(x[0] + sample - sample[:, :1], np.ones(K) / K, 0)
        rows.append(dict(event_id=key, source=event.source_id, matched=bool(info.forecast_matched),
                         start=start, baseline=ref_count, archive=recorded, replay=replayed,
                         no_alarm_no_action=strict, prior_windows=len(eligible), all_labelled=oracle,
                         prior_labelled=labelled_past, prior_initial=previous, same_scenarios=same_ids,
                         later_or_concurrent=int(future.sum()), energy=energy))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    out = replay(source)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "events.csv", index=False, float_format="%.12g", lineterminator="\n")
    print("reconstructed ordered neighbourhoods", out.same_scenarios.sum())
    print("different counts", (out.archive != out.replay).sum())
    print(out.groupby("matched")[["baseline", "archive", "replay", "no_alarm_no_action"]].sum())
    print(out.dropna().groupby("source")[["baseline", "all_labelled", "prior_labelled", "prior_initial"]].sum())
